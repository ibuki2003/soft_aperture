package dev.fuwa.softaperture

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.TonemapCurve
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import android.view.Surface
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs

/** 開いたカメラの静的情報。 */
class CameraInfo(
    val id: String,
    val characteristics: CameraCharacteristics,
    /** 実際に使う保存形式 (RAW 非対応なら JPEG_TONEMAP に落ちる)。 */
    val format: CaptureFormat,
    /** JPEG_TONEMAP で使うトーンカーブ (x0, y0, x1, y1, ...)。トーンカーブを指定できない端末では null。 */
    val tonemapCurve: FloatArray?,
    val captureSize: Size,
    val previewSize: Size,
    /** 位置推定用の解析ストリーム (YUV_420_888) のサイズ。 */
    val analysisSize: Size,
    val focalLengthMm: Float?,
    val fNumber: Float?,
    val sensorOrientation: Int,
    val activeArray: Rect,
) {
    /** 物理開口径 = f / N [mm]。 */
    val physicalApertureMm: Float? get() = if (focalLengthMm != null && fNumber != null) focalLengthMm / fNumber else null
    val readerFormat: Int get() = if (format == CaptureFormat.JPEG_TONEMAP) ImageFormat.JPEG else ImageFormat.RAW_SENSOR
    /** LENS_FOCUS_DISTANCE の精度区分。 */
    val focusCalibrationName: String get() = when (characteristics.get(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION)) {
        CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_CALIBRATED -> "CALIBRATED"
        CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_APPROXIMATE -> "APPROXIMATE"
        else -> "UNCALIBRATED"
    }
}

/** プレビュー中に得られる最新のフォーカス状態。 */
data class FocusStatus(val distanceDiopter: Float?, val afState: Int?, val exposureNs: Long?, val iso: Int?)

/** 撮影フレーム 1 枚に付随する、トリガ時点の情報。 */
data class FrameTag(val index: Int, val triggerTimeNs: Long, val positionMm: FloatArray)

/** Image は受け取り側で close すること。終わったら [done] を呼ぶ。 */
fun interface FrameSink {
    fun onFrame(image: Image, result: TotalCaptureResult, tag: FrameTag, done: () -> Unit)
}

/**
 * Camera2 の背面カメラを開き、プレビューと単発撮影を扱う。
 * 撮影は RAW_SENSOR を優先し、非対応なら JPEG にする。
 */
class CameraController(private val ctx: Context) {
    interface Listener {
        fun onOpened(info: CameraInfo)
        fun onError(message: String)
    }

    private val manager = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val thread = HandlerThread("camera").apply { start() }
    private val handler = Handler(thread.looper)

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var analysisReader: ImageReader? = null
    private val analysisThread = HandlerThread("analysis").apply { start() }
    /** 解析フレームの受け手。解析スレッドで呼ばれ、Image を close する責任を持つ。 */
    @Volatile var analysisSink: ((Image) -> Unit)? = null
    private var previewSurface: Surface? = null
    var info: CameraInfo? = null
        private set

    /** タップ AF の領域。null なら連続 AF。 */
    private var afRegion: MeteringRectangle? = null
    /** 撮影中は AE/AWB/AF を固定する。 */
    private var locked = false
    /** 撮影中に露光を手動で固定するときの (露光時間 [ns], ISO)。null なら AE ロック。 */
    private var manualExposure: Pair<Long, Int>? = null

    @Volatile var sink: FrameSink? = null
    @Volatile var focusStatus = FocusStatus(null, null, null, null)
        private set
    private val previewCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, req: CaptureRequest, result: TotalCaptureResult) {
            focusStatus = FocusStatus(
                result.get(android.hardware.camera2.CaptureResult.LENS_FOCUS_DISTANCE),
                result.get(android.hardware.camera2.CaptureResult.CONTROL_AF_STATE),
                result.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME),
                result.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY),
            )
        }
    }
    private val inflight = AtomicInteger(0)
    val inflightCount: Int get() = inflight.get()

    // カメラスレッドでのみ触る
    private val pendingImages = HashMap<Long, Image>()
    private val pendingResults = HashMap<Long, Pair<TotalCaptureResult, FrameTag>>()

    fun selectCamera(requested: CaptureFormat): CameraInfo? {
        val id = manager.cameraIdList.firstOrNull {
            manager.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        } ?: return null
        val ch = manager.getCameraCharacteristics(id)
        val map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
        val caps = ch.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
        val rawSizes = map.getOutputSizes(ImageFormat.RAW_SENSOR)
        val useRaw = CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW in caps && !rawSizes.isNullOrEmpty()
        val format = if (requested != CaptureFormat.JPEG_TONEMAP && useRaw) requested else CaptureFormat.JPEG_TONEMAP
        val captureSize = (if (format != CaptureFormat.JPEG_TONEMAP) rawSizes!! else map.getOutputSizes(ImageFormat.JPEG))
            .maxBy { it.width.toLong() * it.height }
        val tonemapCurve = if (format == CaptureFormat.JPEG_TONEMAP &&
            CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING in caps &&
            CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE in (ch.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES) ?: IntArray(0))
        ) gammaCurve(minOf(ch.get(CameraCharacteristics.TONEMAP_MAX_CURVE_POINTS) ?: 0, CURVE_POINTS)) else null
        val active = ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)!!
        val aspect = active.width().toFloat() / active.height()
        val previewSize = map.getOutputSizes(SurfaceTexture::class.java)
            .filter { it.width <= 1920 && it.height <= 1440 }
            .sortedWith(compareBy<Size> { abs(it.width.toFloat() / it.height - aspect) }.thenByDescending { it.width * it.height })
            .first()
        val analysisSize = map.getOutputSizes(ImageFormat.YUV_420_888)
            .filter { it.width <= 640 }
            .sortedWith(compareBy<Size> { abs(it.width.toFloat() / it.height - aspect) }.thenByDescending { it.width * it.height })
            .first()
        return CameraInfo(
            id = id,
            characteristics = ch,
            format = format,
            tonemapCurve = tonemapCurve,
            captureSize = captureSize,
            previewSize = previewSize,
            analysisSize = analysisSize,
            focalLengthMm = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull(),
            fNumber = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)?.firstOrNull(),
            sensorOrientation = ch.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
            activeArray = active,
        ).also { info = it }
    }

    @SuppressLint("MissingPermission")
    fun open(texture: SurfaceTexture, format: CaptureFormat, listener: Listener) = handler.post {
        val info = info?.takeIf { it.format == format } ?: selectCamera(format) ?: return@post listener.onError("背面カメラがありません")
        texture.setDefaultBufferSize(info.previewSize.width, info.previewSize.height)
        val preview = Surface(texture).also { previewSurface = it }
        val r = ImageReader.newInstance(info.captureSize.width, info.captureSize.height, info.readerFormat, MAX_IMAGES)
        r.setOnImageAvailableListener({ rd -> rd.acquireNextImage()?.let { onImage(it) } }, handler)
        reader = r
        val ar = ImageReader.newInstance(info.analysisSize.width, info.analysisSize.height, ImageFormat.YUV_420_888, 3)
        ar.setOnImageAvailableListener({ rd ->
            val img = rd.acquireLatestImage() ?: return@setOnImageAvailableListener
            analysisSink?.invoke(img) ?: img.close()
        }, Handler(analysisThread.looper))
        analysisReader = ar

        manager.openCamera(info.id, object : CameraDevice.StateCallback() {
            override fun onOpened(dev: CameraDevice) {
                device = dev
                @Suppress("DEPRECATION")
                dev.createCaptureSession(listOf(preview, r.surface, ar.surface), object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        session = s
                        updateRepeating()
                        listener.onOpened(info)
                    }
                    override fun onConfigureFailed(s: CameraCaptureSession) = listener.onError("セッション構成に失敗")
                }, handler)
            }
            override fun onDisconnected(dev: CameraDevice) { dev.close(); device = null }
            override fun onError(dev: CameraDevice, error: Int) {
                dev.close(); device = null
                listener.onError("カメラエラー $error")
            }
        }, handler)
    }

    fun close() {
        handler.post {
            session?.close(); session = null
            device?.close(); device = null
            reader?.close(); reader = null
            analysisReader?.close(); analysisReader = null
            previewSurface?.release(); previewSurface = null
            pendingImages.values.forEach { it.close() }
            pendingImages.clear()
            repeat(pendingResults.size) { inflight.decrementAndGet() }
            pendingResults.clear()
            locked = false
        }
    }

    fun quit() { close(); thread.quitSafely(); analysisThread.quitSafely() }

    private fun applyCommon(b: CaptureRequest.Builder) {
        b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
        val region = afRegion
        if (region != null) {
            b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
            val ch = info!!.characteristics
            if ((ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0) > 0) b.set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(region))
            if ((ch.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0) > 0) b.set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(region))
        } else {
            b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        }
        b.set(CaptureRequest.CONTROL_AE_LOCK, locked)
        manualExposure?.let { (exp, iso) ->
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
            b.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exp, PREVIEW_FRAME_NS))
        }
        b.set(CaptureRequest.CONTROL_AWB_LOCK, locked)
        // OIS でレンズが動くと 1 枚ごとに主点がずれるので止める
        val ois = info!!.characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
        if (ois?.contains(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF) == true) {
            b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        }
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
    }

    private fun updateRepeating() {
        val s = session ?: return
        val b = s.device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
        b.addTarget(previewSurface!!)
        b.addTarget(analysisReader!!.surface)
        applyCommon(b)
        s.setRepeatingRequest(b.build(), previewCallback, handler)
    }

    private fun sendTrigger(trigger: Int) {
        val s = session ?: return
        val b = s.device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
        b.addTarget(previewSurface!!)
        b.addTarget(analysisReader!!.surface)
        applyCommon(b)
        b.set(CaptureRequest.CONTROL_AF_TRIGGER, trigger)
        s.capture(b.build(), null, handler)
    }

    /**
     * センサ正規化座標 (active array に対して [0,1]) の点に AF-S を掛ける。
     */
    fun focusAt(sx: Float, sy: Float) = handler.post {
        val a = info?.activeArray ?: return@post
        val half = (minOf(a.width(), a.height()) * 0.05f).toInt()
        val cx = (sx * a.width()).toInt(); val cy = (sy * a.height()).toInt()
        afRegion = MeteringRectangle(
            (cx - half).coerceIn(0, a.width() - 1), (cy - half).coerceIn(0, a.height() - 1),
            2 * half, 2 * half, MeteringRectangle.METERING_WEIGHT_MAX - 1,
        )
        sendTrigger(CaptureRequest.CONTROL_AF_TRIGGER_CANCEL)
        updateRepeating()
        sendTrigger(CaptureRequest.CONTROL_AF_TRIGGER_START)
    }

    /** タップ AF を解除して連続 AF に戻す。 */
    fun resetFocus() = handler.post {
        afRegion = null
        sendTrigger(CaptureRequest.CONTROL_AF_TRIGGER_CANCEL)
        updateRepeating()
    }

    /**
     * 撮影開始: AE/AWB をロックし、連続 AF ならその場でフォーカスもロックする。
     * AE の露光時間が [maxExposureNs] を超えていれば、露光時間を上限に縮めて同じ明るさになる ISO で手動固定する
     * (ISO はセンサの範囲で頭打ち)。
     */
    fun lockForCapture(maxExposureNs: Long?) = handler.post {
        locked = true
        manualExposure = null
        val ch = info!!.characteristics
        val manual = CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in
            (ch.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0))
        val exp = focusStatus.exposureNs; val iso = focusStatus.iso
        if (maxExposureNs != null && manual && exp != null && iso != null && exp > maxExposureNs) {
            val range = ch.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)!!
            manualExposure = maxExposureNs to (iso.toDouble() * exp / maxExposureNs).toInt().coerceIn(range.lower, range.upper)
        }
        updateRepeating()
        if (afRegion == null) sendTrigger(CaptureRequest.CONTROL_AF_TRIGGER_START)
    }

    fun unlock() = handler.post {
        locked = false
        manualExposure = null
        if (afRegion == null) sendTrigger(CaptureRequest.CONTROL_AF_TRIGGER_CANCEL)
        updateRepeating()
    }

    /** 1 枚撮影を要求する。処理中の枚数が上限なら false。 */
    fun capture(tag: FrameTag): Boolean {
        if (inflight.get() >= MAX_INFLIGHT || session == null) return false
        inflight.incrementAndGet()
        handler.post {
            val s = session
            if (s == null) { inflight.decrementAndGet(); return@post }
            val info = info!!
            val b = s.device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
            b.addTarget(reader!!.surface)
            applyCommon(b)
            if (info.format != CaptureFormat.JPEG_TONEMAP) {
                b.set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON)
            } else {
                b.set(CaptureRequest.JPEG_ORIENTATION, info.sensorOrientation)
                b.set(CaptureRequest.JPEG_QUALITY, 95.toByte())
                info.tonemapCurve?.let { c ->
                    b.set(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE)
                    b.set(CaptureRequest.TONEMAP_CURVE, TonemapCurve(c, c, c))
                }
                val ch = info.characteristics
                if (CaptureRequest.EDGE_MODE_OFF in (ch.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES) ?: IntArray(0)))
                    b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF)
                if (CaptureRequest.NOISE_REDUCTION_MODE_OFF in
                    (ch.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES) ?: IntArray(0)))
                    b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF)
            }
            s.capture(b.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(ss: CameraCaptureSession, req: CaptureRequest, result: TotalCaptureResult) {
                    val ts = result.get(android.hardware.camera2.CaptureResult.SENSOR_TIMESTAMP) ?: return
                    val img = pendingImages.remove(ts)
                    if (img != null) deliver(img, result, tag) else pendingResults[ts] = result to tag
                }
                override fun onCaptureFailed(ss: CameraCaptureSession, req: CaptureRequest, f: CaptureFailure) {
                    inflight.decrementAndGet()
                }
            }, handler)
        }
        return true
    }

    private fun onImage(img: Image) {
        val r = pendingResults.remove(img.timestamp)
        if (r != null) deliver(img, r.first, r.second) else pendingImages[img.timestamp] = img
    }

    private fun deliver(img: Image, result: TotalCaptureResult, tag: FrameTag) {
        val s = sink
        if (s == null) { img.close(); inflight.decrementAndGet(); return }
        s.onFrame(img, result, tag) { inflight.decrementAndGet() }
    }

    companion object {
        private const val MAX_IMAGES = 8
        private const val MAX_INFLIGHT = 5
        private const val PREVIEW_FRAME_NS = 33_333_333L
        private const val CURVE_POINTS = 65
        const val CURVE_GAMMA = 2.2

        /**
         * 出力 y = x^(1/γ) の折れ線。y を等間隔にとるので、PC 側は y から x への折れ線補間で厳密に線形へ戻せる。
         */
        fun gammaCurve(points: Int): FloatArray = FloatArray(points * 2) { k ->
            val y = (k / 2).toDouble() / (points - 1)
            (if (k % 2 == 0) Math.pow(y, CURVE_GAMMA) else y).toFloat()
        }
    }
}
