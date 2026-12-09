package dev.fuwa.softaperture

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.DngCreator
import android.hardware.camera2.TotalCaptureResult
import android.media.ExifInterface
import android.media.Image
import android.os.Build
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * 1 回の撮影セッションをディレクトリに記録する。
 *
 * - session.json: 設定・カメラ特性・フォーカス指定
 * - frames.csv: フレームごとのメタデータと推定位置
 * - imu.csv: IMU 生値 (sensor, timestamp_ns, v0..)
 * - vo.csv: 映像による位置推定の各ステップ
 * - NNNNN.dng / NNNNN.jpg: 画像
 */
class SessionRecorder(
    val dir: File,
    private val info: CameraInfo,
    settings: Settings,
    physicalApertureMm: Float,
    /** タップ AF 位置 (センサ正規化座標)。連続 AF なら null。 */
    focusPoint: Pair<Float, Float>?,
) : FrameSink, MotionTracker.RawSink {
    private val writer = Executors.newSingleThreadExecutor()
    private val imu: BufferedWriter
    private val frames: BufferedWriter
    private val vo: BufferedWriter
    @Volatile private var closed = false

    init {
        dir.mkdirs()
        val ch = info.characteristics
        val meta = JSONObject().apply {
            put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("start_wall_ms", System.currentTimeMillis())
            put("start_elapsed_ns", android.os.SystemClock.elapsedRealtimeNanos())
            put("camera_id", info.id)
            put("format", info.format.name)
            info.tonemapCurve?.let { c -> put("tonemap_curve", JSONArray(c.toList().chunked(2).map { JSONArray(it.map(Float::toDouble)) })) }
            put("capture_size", JSONArray(listOf(info.captureSize.width, info.captureSize.height)))
            put("sensor_orientation", info.sensorOrientation)
            put("timestamp_source", if (ch.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
                CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME) "REALTIME" else "UNKNOWN")
            put("focal_lengths_mm", JSONArray(ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.toList() ?: emptyList<Float>()))
            put("apertures", JSONArray(ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)?.toList() ?: emptyList<Float>()))
            ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.let { put("sensor_physical_size_mm", JSONArray(listOf(it.width, it.height))) }
            ch.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)?.let { put("pixel_array_size", JSONArray(listOf(it.width, it.height))) }
            info.activeArray.let { put("active_array", JSONArray(listOf(it.left, it.top, it.right, it.bottom))) }
            ch.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)?.let { put("lens_intrinsic_calibration", JSONArray(it.toList())) }
            ch.get(CameraCharacteristics.LENS_DISTORTION)?.let { put("lens_distortion", JSONArray(it.toList())) }
            ch.get(CameraCharacteristics.LENS_POSE_TRANSLATION)?.let { put("lens_pose_translation", JSONArray(it.toList())) }
            ch.get(CameraCharacteristics.LENS_POSE_ROTATION)?.let { put("lens_pose_rotation", JSONArray(it.toList())) }
            put("focus_distance_calibration", info.focusCalibrationName)
            put("physical_aperture_mm", physicalApertureMm.toDouble())
            put("settings", JSONObject().apply {
                put("required_aperture_mm", settings.requiredApertureMm.toDouble())
                put("physical_aperture_override_mm", settings.physicalApertureOverrideMm?.toDouble() ?: JSONObject.NULL)
                put("trigger_mode", settings.triggerMode.name)
                put("interval_ms", settings.intervalMs)
                put("spacing_percent", settings.spacingPercent.toDouble())
                put("auto_stop_coverage_percent", settings.autoStopCoveragePercent.toDouble())
                put("max_exposure_ms", settings.maxExposureMs.toDouble())
                put("limit_to_circle", settings.limitToCircle)
                put("boundary_margin_percent", settings.boundaryMarginPercent.toDouble())
            })
            put("focus", JSONObject().apply {
                put("mode", if (focusPoint == null) "continuous_locked" else "tap_af")
                focusPoint?.let { put("point_normalized", JSONArray(listOf(it.first.toDouble(), it.second.toDouble()))) }
            })
        }
        File(dir, "session.json").writeText(meta.toString(2))
        imu = File(dir, "imu.csv").bufferedWriter().apply { write("sensor,timestamp_ns,v0,v1,v2,v3,v4\n") }
        vo = File(dir, "vo.csv").bufferedWriter().apply {
            write("timestamp_ns,points,af_points,depth_points,inliers,rotation_px,depth_mm,keyframe,pos_x_mm,pos_y_mm\n")
        }
        frames = File(dir, "frames.csv").bufferedWriter().apply {
            write("index,file,sensor_timestamp_ns,trigger_elapsed_ns,exposure_ns,frame_duration_ns,iso," +
                "focus_distance_diopter,focal_length_mm,aperture,af_state,rolling_shutter_skew_ns,ois_mode,est_x_mm,est_y_mm,est_z_mm\n")
        }
    }

    /** 位置推定 1 ステップを vo.csv に追記する。 */
    fun onVoStep(st: VisualOdometry.Step) {
        val line = listOf(st.timestampNs, st.points, st.afPoints, st.depthPoints, st.inliers, st.rotationPx,
            st.depthMm, if (st.keyframe) 1 else 0, st.positionMm[0], st.positionMm[1]).joinToString(",") + "\n"
        synchronized(vo) { if (!closed) vo.write(line) }
    }

    override fun onSensor(sensorName: String, timestampNs: Long, values: FloatArray) {
        val line = buildString {
            append(sensorName).append(',').append(timestampNs)
            values.forEach { append(',').append(it) }
            append('\n')
        }
        synchronized(imu) { if (!closed) imu.write(line) }
    }

    override fun onFrame(image: Image, result: TotalCaptureResult, tag: FrameTag, done: () -> Unit) {
        writer.execute {
            try {
                val t0 = System.nanoTime()
                val name = "%05d.%s".format(tag.index, if (image.format == ImageFormat.RAW_SENSOR) "dng" else "jpg")
                FileOutputStream(File(dir, name)).buffered(1 shl 20).use { out ->
                    when (info.format) {
                        CaptureFormat.RAW -> DngCreator(info.characteristics, result).use { dng ->
                            dng.setOrientation(exifOrientation(info.sensorOrientation))
                            dng.writeImage(out, image)
                        }
                        CaptureFormat.RAW_BINNED ->
                            BinnedDng.write(out, image, info.characteristics, result, exifOrientation(info.sensorOrientation))
                        CaptureFormat.JPEG_TONEMAP -> {
                            val buf = image.planes[0].buffer
                            val bytes = ByteArray(buf.remaining()).also { buf.get(it) }
                            out.write(bytes)
                        }
                    }
                }
                Log.d(TAG, "frame ${tag.index} saved in ${(System.nanoTime() - t0) / 1_000_000} ms")
                val p = tag.positionMm
                frames.write(listOf(
                    tag.index, name, result.get(CaptureResult.SENSOR_TIMESTAMP), tag.triggerTimeNs,
                    result.get(CaptureResult.SENSOR_EXPOSURE_TIME), result.get(CaptureResult.SENSOR_FRAME_DURATION),
                    result.get(CaptureResult.SENSOR_SENSITIVITY), result.get(CaptureResult.LENS_FOCUS_DISTANCE),
                    result.get(CaptureResult.LENS_FOCAL_LENGTH), result.get(CaptureResult.LENS_APERTURE),
                    result.get(CaptureResult.CONTROL_AF_STATE),
                    result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW), result.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE), p[0], p[1], p[2],
                ).joinToString(",") + "\n")
            } catch (e: Exception) {
                Log.e(TAG, "frame ${tag.index} の保存に失敗", e)
            } finally {
                image.close()
                done()
            }
        }
    }

    /** 書き込み待ちを全て処理してからファイルを閉じる。 */
    fun close() {
        writer.shutdown()
        writer.awaitTermination(30, TimeUnit.SECONDS)
        frames.close()
        synchronized(imu) { synchronized(vo) { closed = true; imu.close(); vo.close() } }
    }

    private fun exifOrientation(deg: Int) = when (deg) {
        90 -> ExifInterface.ORIENTATION_ROTATE_90
        180 -> ExifInterface.ORIENTATION_ROTATE_180
        270 -> ExifInterface.ORIENTATION_ROTATE_270
        else -> ExifInterface.ORIENTATION_NORMAL
    }

    companion object { private const val TAG = "SessionRecorder" }
}
