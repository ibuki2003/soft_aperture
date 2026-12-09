package dev.fuwa.softaperture

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.hardware.camera2.CaptureResult
import android.media.Image
import org.opencv.android.OpenCVLoader
import org.opencv.core.CvType
import org.opencv.core.Mat
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.Gravity
import android.view.MotionEvent
import android.view.TextureView
import android.view.WindowInsets
import android.view.WindowManager
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.hypot

class MainActivity : Activity() {
    private enum class State { IDLE, CAPTURING, STOPPING }

    private lateinit var texture: TextureView
    private lateinit var guide: GuideView
    private lateinit var status: TextView
    private lateinit var startButton: Button
    private lateinit var settingsButton: Button

    private lateinit var camera: CameraController
    private lateinit var tracker: MotionTracker
    private var settings = Settings()

    private var state = State.IDLE
    private var recorder: SessionRecorder? = null
    private var coverage: CoverageMap? = null
    private var frameIndex = 0
    private var lastTriggerMs = 0L
    /** 撮影済みの位置 [mm]。 */
    private val triggered = ArrayList<FloatArray>()
    private var gyroCalibration: GyroCalibration? = null
    /** タップ AF 位置 (センサ正規化座標)。 */
    private var focusSensor: Pair<Float, Float>? = null
    private var vo: VisualOdometry? = null
    @Volatile private var lastVoStep: VisualOdometry.Step? = null

    private val ui = Handler(Looper.getMainLooper())
    private val tick = object : Runnable {
        override fun run() { onTick(); ui.postDelayed(this, 16) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        OpenCVLoader.initLocal()
        settings = Settings.load(this)
        gyroCalibration = GyroCalibration.load(this)
        camera = CameraController(this)
        tracker = MotionTracker(this)
        gyroCalibration?.let { tracker.gyroBias = it.bias }

        texture = TextureView(this)
        guide = GuideView(this)
        status = TextView(this).apply {
            setTextColor(Color.WHITE); setShadowLayer(4f, 0f, 0f, Color.BLACK); setPadding(24, 48, 24, 0)
        }
        settingsButton = Button(this).apply { text = "設定"; setOnClickListener { openSettings() } }
        startButton = Button(this).apply { text = "撮影開始"; setOnClickListener { toggleCapture() } }
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(0, 0, 0, 48)
            addView(settingsButton); addView(startButton)
        }
        window.attributes = window.attributes.apply {
            layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }
        val root = FrameLayout(this)
        // パンチホール・システムバーを避ける
        root.setOnApplyWindowInsetsListener { _, insets ->
            val safe = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            status.setPadding(24 + safe.left, 24 + safe.top, 24 + safe.right, 0)
            bar.setPadding(safe.left, 0, safe.right, 48 + safe.bottom)
            insets
        }
        setContentView(root.apply {
            setBackgroundColor(Color.BLACK)
            addView(texture, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(guide, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(status, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.TOP))
            addView(bar, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM))
        })

        guide.setOnTouchListener { _, e ->
            if (e.action == MotionEvent.ACTION_UP && state == State.IDLE) onTapFocus(e.x, e.y)
            true
        }
    }

    override fun onResume() {
        super.onResume()
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
            return
        }
        tracker.start()
        if (texture.isAvailable) openCamera(texture.surfaceTexture!!)
        else texture.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) = openCamera(st)
            override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) = updateTransform()
            override fun onSurfaceTextureDestroyed(st: SurfaceTexture) = true
            override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
        }
        ui.post(tick)
    }

    override fun onPause() {
        ui.removeCallbacks(tick)
        if (state != State.IDLE) finishCapture()
        camera.close()
        tracker.stop()
        super.onPause()
    }

    override fun onDestroy() {
        camera.quit(); tracker.quit()
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, results: IntArray) {
        if (results.firstOrNull() != PackageManager.PERMISSION_GRANTED) {
            Toast.makeText(this, "カメラ権限が必要です", Toast.LENGTH_LONG).show()
            finish()
        }
        // 許可された場合は直後の onResume で開く
    }

    private fun openCamera(st: SurfaceTexture) {
        camera.open(st, object : CameraController.Listener {
            override fun onOpened(info: CameraInfo) = runOnUiThread {
                if (vo == null) vo = VisualOdometry(info, info.analysisSize, tracker)
                updateTransform(); configureGuide()
            }
            override fun onError(message: String) = runOnUiThread {
                Toast.makeText(this@MainActivity, message, Toast.LENGTH_LONG).show()
            }
        })
    }

    private val physicalApertureMm: Float
        get() = settings.physicalApertureMm(camera.info?.physicalApertureMm ?: Float.NaN)

    private fun configureGuide() = guide.configure(settings.requiredApertureMm, physicalApertureMm)

    /** プレビューを縦向きで view 全体に center-crop で表示する。 */
    private fun updateTransform() {
        val info = camera.info ?: return
        val w = texture.width.toFloat(); val h = texture.height.toFloat()
        if (w == 0f || h == 0f) return
        val (cw, ch) = contentSize(info)
        val scale = maxOf(w / cw, h / ch)
        texture.setTransform(Matrix().apply {
            setScale(cw * scale / w, ch * scale / h, w / 2, h / 2)
        })
    }

    /** 縦向き表示での映像の縦横比 (幅, 高さ)。 */
    private fun contentSize(info: CameraInfo): Pair<Float, Float> {
        val p = info.previewSize
        return if (info.sensorOrientation % 180 == 90) p.height.toFloat() to p.width.toFloat()
        else p.width.toFloat() to p.height.toFloat()
    }

    private fun onTapFocus(vx: Float, vy: Float) {
        val info = camera.info ?: return
        val w = texture.width.toFloat(); val h = texture.height.toFloat()
        val (cw, ch) = contentSize(info)
        val scale = maxOf(w / cw, h / ch)
        // 表示映像内の正規化座標 (縦向き)
        val u = ((vx - w / 2) / (cw * scale) + 0.5f).coerceIn(0f, 1f)
        val v = ((vy - h / 2) / (ch * scale) + 0.5f).coerceIn(0f, 1f)
        // 縦向き表示 → センサ座標
        val sensor = when (info.sensorOrientation) {
            90 -> v to 1 - u
            180 -> 1 - u to 1 - v
            270 -> 1 - v to u
            else -> u to v
        }
        focusSensor = sensor
        guide.focusPoint = vx to vy
        camera.focusAt(sensor.first, sensor.second)
    }

    private fun openSettings() {
        if (state != State.IDLE) return
        SettingsDialog.show(this, settings, camera.info?.physicalApertureMm, gyroCalibrationText(), ::calibrateGyro) { s ->
            settings = s
            s.save(this)
            configureGuide()
        }
    }

    private fun gyroCalibrationText(): String {
        val c = gyroCalibration ?: return "未較正"
        val min = (System.currentTimeMillis() - c.wallMs) / 60000
        val mrad = c.bias.joinToString(", ") { "%.2f".format(it * 1000) }
        return "$min 分前 ($mrad mrad/s)"
    }

    private fun calibrateGyro() {
        Toast.makeText(this, "ジャイロ較正中… 動かさないでください", Toast.LENGTH_SHORT).show()
        tracker.calibrateGyro(GYRO_CALIB_MS) { r -> runOnUiThread {
            val (mean, sd) = r ?: return@runOnUiThread Toast.makeText(this, "ジャイロの値が得られません", Toast.LENGTH_LONG).show()
            if (sd.any { it > GYRO_CALIB_MAX_SD }) {
                Toast.makeText(this, "揺れが大きいため較正を中止しました", Toast.LENGTH_LONG).show()
                return@runOnUiThread
            }
            val c = GyroCalibration(mean, System.currentTimeMillis())
            c.save(this)
            gyroCalibration = c
            tracker.gyroBias = mean
            Toast.makeText(this, "較正しました: ${gyroCalibrationText()}", Toast.LENGTH_LONG).show()
        } }
    }

    private fun toggleCapture() = when (state) {
        State.IDLE -> startCapture()
        State.CAPTURING -> stopCapture()
        State.STOPPING -> Unit
    }

    private fun startCapture() {
        val info = camera.info ?: return
        val phys = physicalApertureMm
        if (phys.isNaN()) {
            Toast.makeText(this, "物理開口径を設定してください", Toast.LENGTH_LONG).show()
            return openSettings()
        }
        val name = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val rec = SessionRecorder(File(getExternalFilesDir(null), name), info, settings, phys, focusSensor, gyroCalibration)
        recorder = rec
        coverage = CoverageMap(settings.requiredApertureMm, phys)
        configureGuide()
        frameIndex = 0
        lastTriggerMs = 0L
        triggered.clear()
        camera.sink = rec
        tracker.rawSink = rec
        val odo = vo ?: return
        odo.reset(focusSensor ?: (0.5f to 0.5f))
        lastVoStep = null
        odo.onStep = { st -> lastVoStep = st; rec.onVoStep(st) }
        camera.analysisSink = { img -> processAnalysis(odo, img) }
        camera.lockForCapture(settings.maxExposureMs.takeIf { it > 0 }?.let { (it * 1e6).toLong() })
        state = State.CAPTURING
        startButton.text = "停止"
        settingsButton.isEnabled = false
    }

    /** 解析スレッド: Y 面を複製して位置推定に回す。 */
    private fun processAnalysis(odo: VisualOdometry, img: Image) {
        val ts = img.timestamp
        val gray = img.use {
            val p = it.planes[0]
            Mat(it.height, it.width, CvType.CV_8UC1, p.buffer, p.rowStride.toLong()).clone()
        }
        val d = camera.focusStatus.distanceDiopter
        odo.process(gray, ts, d?.takeIf { it > 0f }?.let { 1000.0 / it })
    }

    private fun stopCapture() {
        state = State.STOPPING
        startButton.text = "保存中…"
        tracker.rawSink = null
        camera.analysisSink = null
        vo?.onStep = null
        // 残りのフレームは onTick で書き込み完了を待つ
    }

    private fun finishCapture() {
        tracker.rawSink = null
        camera.analysisSink = null
        vo?.onStep = null
        camera.unlock()
        val rec = recorder ?: return
        rec.close()
        camera.sink = null
        recorder = null
        state = State.IDLE
        startButton.text = "撮影開始"
        settingsButton.isEnabled = true
        Toast.makeText(this, "$frameIndex 枚保存: ${rec.dir.name}", Toast.LENGTH_LONG).show()
    }

    private fun onTick() {
        val info = camera.info
        when (state) {
            State.IDLE -> status.text = buildString {
                append("形式: ${info?.formatName ?: "-"}  ")
                append("要求 %.1f mm / 物理 %.3f mm\n".format(settings.requiredApertureMm, physicalApertureMm))
                append(focusText())
                append("\nジャイロ較正: ${gyroCalibrationText()}")
            }
            State.CAPTURING -> {
                val pos = vo!!.positionMm()
                guide.setCurrent(pos[0], pos[1])
                if (shouldTrigger(pos)) trigger(pos)
                val cov = coverage!!.coverage * 100
                val st = lastVoStep
                status.text = "撮影中 %d 枚  塗り %.1f%%  位置 (%.1f, %.1f) mm\n".format(frameIndex, cov, pos[0], pos[1]) +
                    "追跡点 ${st?.points ?: "-"} (AF ${st?.afPoints ?: "-"}, 推定 ${st?.inliers ?: "-"})  " + focusText()
                if (settings.autoStopCoveragePercent > 0 && cov >= settings.autoStopCoveragePercent) stopCapture()
            }
            State.STOPPING -> if (camera.inflightCount == 0) finishCapture()
        }
    }

    private fun focusText(): String {
        val f = camera.focusStatus
        val mode = if (focusSensor != null) "タップ" else "連続"
        val dist = when (val d = f.distanceDiopter) {
            null -> "-"
            0f -> "∞"
            else -> "%.1f cm".format(100 / d)
        }
        val st = when (f.afState) {
            CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED, CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED -> "合焦"
            CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED, CaptureResult.CONTROL_AF_STATE_PASSIVE_UNFOCUSED -> "非合焦"
            CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN, CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN -> "走査中"
            else -> ""
        }
        return "AF($mode): $dist $st [${camera.info?.focusCalibrationName ?: "-"}]"
    }

    private fun shouldTrigger(pos: FloatArray): Boolean {
        // 要求開口の円の外の視点は合成に寄与しない
        if (settings.limitToCircle && hypot(pos[0], pos[1]) > settings.captureRadiusMm(physicalApertureMm)) return false
        if (triggered.isEmpty()) return true
        return when (settings.triggerMode) {
            TriggerMode.INTERVAL_MS -> SystemClock.uptimeMillis() - lastTriggerMs >= settings.intervalMs
            // 撮影済みの最も近い位置から離れたら撮る (往復の行間や隙間も埋まる)
            TriggerMode.SPACING_PERCENT -> triggered.minOf { hypot(pos[0] - it[0], pos[1] - it[1]) } >=
                physicalApertureMm * settings.spacingPercent / 100
        }
    }

    private fun trigger(pos: FloatArray) {
        val tag = FrameTag(frameIndex, SystemClock.elapsedRealtimeNanos(), pos)
        if (!camera.capture(tag)) return
        frameIndex++
        lastTriggerMs = SystemClock.uptimeMillis()
        triggered += pos
        coverage!!.paint(pos[0], pos[1])
        guide.addPoint(pos[0], pos[1])
    }

    companion object {
        private const val GYRO_CALIB_MS = 2000L
        /** 較正中の角速度の標準偏差がこれ [rad/s] を超えたら、静置できていないとみなす。 */
        private const val GYRO_CALIB_MAX_SD = 0.01
    }
}
