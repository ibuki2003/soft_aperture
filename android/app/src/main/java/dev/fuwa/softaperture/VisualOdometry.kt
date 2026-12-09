package dev.fuwa.softaperture

import android.hardware.camera2.CameraCharacteristics
import android.util.Size
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video

/**
 * プレビュー解析ストリームから端末の平行移動を推定する。
 *
 * 連続フレーム間で、ジャイロ由来の回転を射影変換 H = K Rᵀ K⁻¹ で予測し、LK で追跡した特徴点の
 * 予測位置からのずれ (中央値) を平行移動による視差とみなす。合焦距離 Z を使い t = -Δpx · Z / f [mm] に換算する。
 * 変位は撮影開始時点の端末座標系 (x: 右, y: 上) [mm]。フレーム間の姿勢変化は小さいとして無視する。
 */
class VisualOdometry(info: CameraInfo, private val size: Size, private val gyro: MotionTracker) {
    /** 1 フレーム分の推定結果。 */
    class Step(
        val timestampNs: Long, val points: Int, val residualPx: DoubleArray, val rotationPx: Double,
        val depthMm: Double, val positionMm: DoubleArray,
    )

    @Volatile var onStep: ((Step) -> Unit)? = null

    private val fx: Double
    private val fy: Double
    private val k: Mat
    private val kInv: Mat
    /** 端末座標系 → カメラ座標系 (x: 右, y: 下, z: 前方)。 */
    private val m: DoubleArray = deviceToCamera(info.sensorOrientation)

    private var prev: Mat? = null
    private var prevTs = 0L
    private val pos = DoubleArray(2)
    private val lock = Any()

    init {
        val ch = info.characteristics
        val a = info.activeArray
        val s = size.width.toDouble() / a.width()
        val cal = ch.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
        val (f0x, f0y, c0x, c0y) = if (cal != null && cal[0] > 0) {
            listOf(cal[0].toDouble(), cal[1].toDouble(), cal[2].toDouble(), cal[3].toDouble())
        } else {
            val phys = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)!!
            val f = (info.focalLengthMm ?: 4f) / phys.width * a.width()
            listOf(f.toDouble(), f.toDouble(), a.width() / 2.0, a.height() / 2.0)
        }
        fx = f0x * s; fy = f0y * s
        k = Mat(3, 3, CvType.CV_64F).apply { put(0, 0, fx, 0.0, c0x * s, 0.0, fy, c0y * s, 0.0, 0.0, 1.0) }
        kInv = k.inv()
    }

    fun reset() = synchronized(lock) {
        prev?.release(); prev = null
        pos.fill(0.0)
    }

    fun positionMm(): FloatArray = synchronized(lock) { floatArrayOf(pos[0].toFloat(), pos[1].toFloat(), 0f) }

    /** gray は所有権ごと受け取る。depthMm が null (∞ や不明) のときは位置を更新しない。 */
    fun process(gray: Mat, ts: Long, depthMm: Double?) {
        val p = synchronized(lock) { prev.also { prev = gray } }
        val pTs = prevTs
        prevTs = ts
        if (p == null) return
        try {
            step(p, gray, pTs, ts, depthMm)
        } finally {
            p.release()
        }
    }

    private fun step(a: Mat, b: Mat, t1: Long, t2: Long, depthMm: Double?) {
        val h = homography(gyro.rotationBetween(t1, t2))

        val corners = MatOfPoint()
        Imgproc.goodFeaturesToTrack(a, corners, MAX_POINTS, 0.01, size.width / 60.0)
        if (corners.empty()) return
        val pts = MatOfPoint2f(*corners.toArray().map { org.opencv.core.Point(it.x, it.y) }.toTypedArray())
        val pred = MatOfPoint2f()
        Core.perspectiveTransform(pts, pred, h)
        val next = MatOfPoint2f(pred.clone())
        val status = MatOfByte()
        Video.calcOpticalFlowPyrLK(
            a, b, pts, next, status, MatOfFloat(), org.opencv.core.Size(21.0, 21.0), 3,
            TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 30, 0.01), Video.OPTFLOW_USE_INITIAL_FLOW, 1e-4,
        )
        val st = status.toArray(); val pr = pred.toArray(); val nx = next.toArray()
        val dx = ArrayList<Double>(); val dy = ArrayList<Double>()
        for (i in st.indices) if (st[i].toInt() == 1) { dx += nx[i].x - pr[i].x; dy += nx[i].y - pr[i].y }

        val center = MatOfPoint2f(org.opencv.core.Point(size.width / 2.0, size.height / 2.0))
        val moved = MatOfPoint2f()
        Core.perspectiveTransform(center, moved, h)
        val c = moved.toArray()[0]
        val rotPx = Math.hypot(c.x - size.width / 2.0, c.y - size.height / 2.0)

        if (dx.size < MIN_POINTS || depthMm == null) {
            emit(t2, dx.size, doubleArrayOf(Double.NaN, Double.NaN), rotPx, depthMm ?: Double.NaN); return
        }
        val res = doubleArrayOf(dx.median(), dy.median())
        // カメラ座標系での平行移動 → 端末座標系 (m は直交なので逆は転置)
        val tc = doubleArrayOf(-res[0] * depthMm / fx, -res[1] * depthMm / fy, 0.0)
        synchronized(lock) {
            for (i in 0..1) pos[i] += m[i] * tc[0] + m[3 + i] * tc[1] + m[6 + i] * tc[2]
        }
        emit(t2, dx.size, res, rotPx, depthMm)
    }

    private fun emit(ts: Long, n: Int, res: DoubleArray, rotPx: Double, z: Double) {
        val p = synchronized(lock) { pos.copyOf() }
        onStep?.invoke(Step(ts, n, res, rotPx, z, p))
    }

    /** 端末座標系の相対回転 (t1 系から見た t2 系) から、回転のみの場合の t1 → t2 画像射影変換を作る。 */
    private fun homography(rDev: DoubleArray): Mat {
        // R_cam = M R_dev Mᵀ, H = K R_camᵀ K⁻¹
        val rc = DoubleArray(9)
        for (i in 0..2) for (j in 0..2) {
            var s = 0.0
            for (p in 0..2) for (q in 0..2) s += m[3 * i + p] * rDev[3 * p + q] * m[3 * j + q]
            rc[3 * j + i] = s // 転置して格納
        }
        val r = Mat(3, 3, CvType.CV_64F).apply { put(0, 0, *rc) }
        val tmp = Mat(); val h = Mat()
        Core.gemm(k, r, 1.0, Mat(), 0.0, tmp)
        Core.gemm(tmp, kInv, 1.0, Mat(), 0.0, h)
        return h
    }

    private fun List<Double>.median(): Double = sorted().let { s ->
        if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2
    }

    companion object {
        private const val MAX_POINTS = 200
        private const val MIN_POINTS = 20

        /** 背面カメラの端末座標系 (x: 右, y: 上, z: 手前) → カメラ座標系 (row-major)。 */
        fun deviceToCamera(sensorOrientation: Int): DoubleArray = when (sensorOrientation) {
            0 -> doubleArrayOf(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)
            180 -> doubleArrayOf(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
            270 -> doubleArrayOf(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
            else -> doubleArrayOf(0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
        }
    }
}
