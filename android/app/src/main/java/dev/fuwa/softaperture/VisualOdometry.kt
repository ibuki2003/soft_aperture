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
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.abs

/**
 * プレビュー解析ストリームから端末の平行移動を推定する。
 *
 * キーフレームと現フレームを直接照合する。ジャイロ由来の回転を射影変換 H = K Rᵀ K⁻¹ で予測し、
 * 追跡した特徴点の予測位置からのずれ r を平行移動による視差とみなす。
 * 逆距離 ρ の点では r ≈ -ρ·g, g = (fx·tx, fy·ty) なので、g を点群から最小二乗で求めて t = g / f [mm] とする。
 *
 * 長さの基準は AF 領域の点で、ρ = 1/Z (Z は合焦距離) とする。それ以外の点は、推定した g と観測 r から
 * ρ を推定し、十分な視差が溜まったら推定に加える。
 * 変位は撮影開始時点の端末座標系 (x: 右, y: 上) [mm]。キーフレーム間の姿勢変化はジャイロで補正する。
 */
class VisualOdometry(info: CameraInfo, private val size: Size, private val gyro: MotionTracker) {
    /** 1 フレーム分の推定結果。 */
    class Step(
        val timestampNs: Long,
        /** 追跡できた点数 */
        val points: Int,
        /** うち AF 領域の点数 */
        val afPoints: Int,
        /** うち逆距離を推定済みの (AF 領域外の) 点数 */
        val depthPoints: Int,
        /** 平行移動の推定に使った点数。0 なら位置を更新していない */
        val inliers: Int,
        val rotationPx: Double,
        val depthMm: Double,
        /** このフレームでキーフレームを取り直したか */
        val keyframe: Boolean,
        val positionMm: DoubleArray,
    )

    @Volatile var onStep: ((Step) -> Unit)? = null

    private val fx: Double
    private val fy: Double
    private val k: Mat
    private val kInv: Mat
    /** 端末座標系 → カメラ座標系 (x: 右, y: 下, z: 前方)。 */
    private val m: DoubleArray = deviceToCamera(info.sensorOrientation)

    private class Track(var kfPt: Point, var cur: Point, var af: Boolean) {
        /** 逆距離推定の最小二乗の累積: ρ = num / den */
        var num = 0.0
        var den = 0.0
        /** これまでの |g| の最大値。視差が十分溜まったかの判定に使う */
        var maxG = 0.0
    }

    // 以下は解析スレッドでのみ触る
    private var afRect = Rect(0, 0, size.width, size.height)
    private var kf: Mat? = null
    private var kfTs = 0L
    private var kfPos = DoubleArray(2)
    /** 開始時点から見たキーフレームの姿勢 (端末座標系, v_start = R v_kf)。 */
    private var kfRot = identity()
    private var kfCount = 0
    private var kfAfCount = 0
    private var tracks = ArrayList<Track>()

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

    /**
     * 推定をやり直す。[focus] は AF 点 (センサ正規化座標)。解析画像はセンサの向きのままなので同じ座標で扱える。
     * 解析スレッドが止まっている間に呼ぶこと。
     */
    fun reset(focus: Pair<Float, Float>) {
        kf?.release(); kf = null
        tracks = ArrayList()
        kfRot = identity()
        kfPos = DoubleArray(2)
        val side = (minOf(size.width, size.height) * AF_REGION_RATIO).toInt()
        val cx = (focus.first * size.width).toInt(); val cy = (focus.second * size.height).toInt()
        afRect = Rect(
            (cx - side / 2).coerceIn(0, size.width - side), (cy - side / 2).coerceIn(0, size.height - side), side, side,
        )
        synchronized(lock) { pos.fill(0.0) }
    }

    fun positionMm(): FloatArray = synchronized(lock) { floatArrayOf(pos[0].toFloat(), pos[1].toFloat(), 0f) }

    /** gray は所有権ごと受け取る。depthMm が null (∞ や不明) のときは位置を更新しない。 */
    fun process(gray: Mat, ts: Long, depthMm: Double?) {
        val key = kf
        if (key == null) { newKeyframe(gray, ts); return }
        val h = homography(gyro.rotationBetween(kfTs, ts))
        val rotPx = centerShift(h)

        val pts = MatOfPoint2f(*tracks.map { it.kfPt }.toTypedArray())
        val pred = MatOfPoint2f()
        Core.perspectiveTransform(pts, pred, h)
        val next = MatOfPoint2f(*tracks.map { it.cur }.toTypedArray())
        val status = MatOfByte()
        Video.calcOpticalFlowPyrLK(
            key, gray, pts, next, status, MatOfFloat(), org.opencv.core.Size(21.0, 21.0), 3,
            TermCriteria(TermCriteria.COUNT + TermCriteria.EPS, 30, 0.01), Video.OPTFLOW_USE_INITIAL_FLOW, 1e-4,
        )
        val st = status.toArray(); val pr = pred.toArray(); val nx = next.toArray()
        val alive = ArrayList<Track>(); val res = ArrayList<DoubleArray>()
        for (i in tracks.indices) if (st[i].toInt() == 1 && inside(nx[i])) {
            tracks[i].cur = nx[i]
            alive += tracks[i]
            res += doubleArrayOf(nx[i].x - pr[i].x, nx[i].y - pr[i].y)
        }
        tracks = alive

        val z = depthMm
        val rho = DoubleArray(alive.size) { i ->
            val t = alive[i]
            when {
                t.af -> if (z != null) 1 / z else Double.NaN
                z != null && t.maxG >= MIN_PARALLAX_PX * z -> t.num / t.den
                else -> Double.NaN
            }
        }
        val g = if (z != null) estimate(alive, rho, res) else null
        val inliers = g?.second ?: 0

        if (g != null) {
            val gv = g.first
            // 逆距離の更新 (AF 点は Z で固定)
            for (i in alive.indices) if (!alive[i].af) {
                alive[i].num += -(res[i][0] * gv[0] + res[i][1] * gv[1])
                alive[i].den += gv[0] * gv[0] + gv[1] * gv[1]
                alive[i].maxG = maxOf(alive[i].maxG, Math.hypot(gv[0], gv[1]))
            }
            val tc = doubleArrayOf(gv[0] / fx, gv[1] / fy, 0.0)
            // カメラ座標 → キーフレーム時点の端末座標 (m は直交なので逆は転置) → 開始時点の端末座標
            val td = DoubleArray(3) { i -> (0..2).sumOf { j -> m[3 * j + i] * tc[j] } }
            synchronized(lock) {
                for (i in 0..1) pos[i] = kfPos[i] + (0..2).sumOf { j -> kfRot[3 * i + j] * td[j] }
            }
        }

        val afCount = alive.count { it.af }
        val renew = alive.size < kfCount / 2 || afCount < kfAfCount / 2 || ts - kfTs > MAX_KEYFRAME_AGE_NS
        val step = Step(
            ts, alive.size, afCount, rho.indices.count { !alive[it].af && !rho[it].isNaN() }, inliers,
            rotPx, z ?: Double.NaN, renew, synchronized(lock) { pos.copyOf() },
        )
        if (renew) newKeyframe(gray, ts) else gray.release()
        onStep?.invoke(step)
    }

    /**
     * r_i ≈ -ρ_i g を満たす g を求める。AF 点 (足りなければ逆距離推定済みの点) の中央値で初期値を取り、
     * 外れ値を除いて最小二乗する。点が足りなければ null。
     */
    private fun estimate(t: List<Track>, rho: DoubleArray, res: List<DoubleArray>): Pair<DoubleArray, Int>? {
        val usable = rho.indices.filter { !rho[it].isNaN() && rho[it] > 0 }
        val seeds = usable.filter { t[it].af }.takeIf { it.size >= MIN_AF_POINTS } ?: usable
        if (seeds.size < MIN_POINTS) return null
        val g0 = DoubleArray(2) { c -> seeds.map { -res[it][c] / rho[it] }.median() }
        val inl = usable.filter { i ->
            abs(res[i][0] + rho[i] * g0[0]) < INLIER_PX && abs(res[i][1] + rho[i] * g0[1]) < INLIER_PX
        }
        if (inl.size < MIN_POINTS) return null
        val den = inl.sumOf { rho[it] * rho[it] }
        return DoubleArray(2) { c -> -inl.sumOf { rho[it] * res[it][c] } / den } to inl.size
    }

    /** gray をキーフレームにする。生き残った点は逆距離を引き継ぎ、足りない分を検出で補う。 */
    private fun newKeyframe(gray: Mat, ts: Long) {
        if (kf != null) {
            kfRot = mul(kfRot, gyro.rotationBetween(kfTs, ts))
            kf!!.release()
        }
        kf = gray; kfTs = ts
        kfPos = synchronized(lock) { pos.copyOf() }
        for (t in tracks) { t.kfPt = t.cur; t.af = afRect.contains(t.cur) }

        val minDist = size.width / 60.0
        fun detect(region: Rect, max: Int) {
            if (max <= 0) return
            val mask = Mat.zeros(gray.size(), CvType.CV_8UC1)
            Imgproc.rectangle(mask, region, Scalar(255.0), -1)
            for (t in tracks) Imgproc.circle(mask, t.cur, minDist.toInt(), Scalar(0.0), -1)
            val corners = MatOfPoint()
            Imgproc.goodFeaturesToTrack(gray, corners, max, 0.01, minDist, mask)
            for (c in corners.toArray()) {
                val p = Point(c.x, c.y)
                tracks += Track(p, p, afRect.contains(p))
            }
            mask.release()
        }
        detect(afRect, MAX_AF_POINTS - tracks.count { it.af })
        detect(Rect(0, 0, size.width, size.height), MAX_POINTS - tracks.size)
        kfCount = tracks.size
        kfAfCount = tracks.count { it.af }
    }

    private fun inside(p: Point) = p.x >= 0 && p.y >= 0 && p.x < size.width && p.y < size.height

    private fun centerShift(h: Mat): Double {
        val c = Point(size.width / 2.0, size.height / 2.0)
        val moved = MatOfPoint2f()
        Core.perspectiveTransform(MatOfPoint2f(c), moved, h)
        val p = moved.toArray()[0]
        return Math.hypot(p.x - c.x, p.y - c.y)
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
        private const val MAX_AF_POINTS = 80
        private const val MIN_POINTS = 10
        private const val MIN_AF_POINTS = 10
        /** AF 領域の一辺 (解析画像の短辺に対する比)。 */
        private const val AF_REGION_RATIO = 0.25
        /** 合焦面換算でこの視差 [px] 分の動きを経たら、その点の逆距離を使う。 */
        private const val MIN_PARALLAX_PX = 3.0
        /** モデルからのずれがこれ未満 [px] の点を推定に使う。 */
        private const val INLIER_PX = 1.0
        /** キーフレームの寿命。ジャイロのリングバッファに収まる長さにする。 */
        private const val MAX_KEYFRAME_AGE_NS = 3_000_000_000L

        private fun identity() = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        private fun mul(a: DoubleArray, b: DoubleArray) =
            DoubleArray(9) { (0..2).sumOf { p -> a[3 * (it / 3) + p] * b[3 * p + it % 3] } }

        /** 背面カメラの端末座標系 (x: 右, y: 上, z: 手前) → カメラ座標系 (row-major)。 */
        fun deviceToCamera(sensorOrientation: Int): DoubleArray = when (sensorOrientation) {
            0 -> doubleArrayOf(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)
            180 -> doubleArrayOf(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
            270 -> doubleArrayOf(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
            else -> doubleArrayOf(0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0)
        }
    }
}
