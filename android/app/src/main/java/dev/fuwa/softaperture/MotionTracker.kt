package dev.fuwa.softaperture

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * IMU の生値を [rawSink] へ流し、直近のジャイロ値を保持して任意区間の相対回転を返す。
 * (加速度の二重積分による位置推定は精度が出ないため行わない。位置は [VisualOdometry] が推定する)
 */
class MotionTracker(ctx: Context) : SensorEventListener {
    fun interface RawSink {
        fun onSensor(sensorName: String, timestampNs: Long, values: FloatArray)
    }

    @Volatile var rawSink: RawSink? = null

    private val sm = ctx.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val thread = HandlerThread("imu").apply { start() }
    private val handler = Handler(thread.looper)

    /** ジャイロのリングバッファ (timestamp, wx, wy, wz)。 */
    private val gyroTs = LongArray(GYRO_BUF)
    private val gyroW = Array(GYRO_BUF) { DoubleArray(3) }
    private var gyroHead = 0
    private var gyroCount = 0
    private val lock = Any()

    fun start() {
        for (type in listOf(
            Sensor.TYPE_ACCELEROMETER, Sensor.TYPE_GYROSCOPE,
            Sensor.TYPE_LINEAR_ACCELERATION, Sensor.TYPE_GAME_ROTATION_VECTOR,
        )) {
            sm.getDefaultSensor(type)?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST, handler) }
        }
    }

    fun stop() = sm.unregisterListener(this)

    fun quit() { stop(); thread.quitSafely() }

    override fun onSensorChanged(e: SensorEvent) {
        val name = when (e.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> "accel"
            Sensor.TYPE_GYROSCOPE -> "gyro"
            Sensor.TYPE_GAME_ROTATION_VECTOR -> "game_rot"
            Sensor.TYPE_LINEAR_ACCELERATION -> "linear_accel"
            else -> return
        }
        rawSink?.onSensor(name, e.timestamp, e.values)
        if (e.sensor.type == Sensor.TYPE_GYROSCOPE) synchronized(lock) {
            gyroTs[gyroHead] = e.timestamp
            for (i in 0..2) gyroW[gyroHead][i] = e.values[i].toDouble()
            gyroHead = (gyroHead + 1) % GYRO_BUF
            if (gyroCount < GYRO_BUF) gyroCount++
        }
    }

    /**
     * 端末座標系での t1 → t2 の相対回転 R (row-major)。t1 時点の座標系で見た t2 時点の姿勢 (v_t1 = R v_t2)。
     * 区間のジャイロをサンプル時刻で区切って積分する。
     */
    fun rotationBetween(t1: Long, t2: Long): DoubleArray = synchronized(lock) {
        val r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        var prev = t1
        val start = (gyroHead - gyroCount + GYRO_BUF) % GYRO_BUF
        for (k in 0 until gyroCount) {
            val i = (start + k) % GYRO_BUF
            val ts = gyroTs[i]
            if (ts <= t1) continue
            // サンプルは直前区間の角速度とみなす。t2 を越えた分は t2 で打ち切る
            val end = minOf(ts, t2)
            val dt = (end - prev) * 1e-9
            rotate(r, DoubleArray(3) { gyroW[i][it] * dt })
            prev = end
            if (ts >= t2) break
        }
        r
    }

    override fun onAccuracyChanged(sensor: Sensor, accuracy: Int) {}

    companion object {
        private const val GYRO_BUF = 2048

        /** r ← r · exp([θ]×) */
        fun rotate(r: DoubleArray, t: DoubleArray) {
            val th = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2])
            if (th < 1e-12) return
            val k = DoubleArray(3) { t[it] / th }
            val s = sin(th); val c = cos(th); val cc = 1 - c
            val d = doubleArrayOf(
                c + k[0] * k[0] * cc, k[0] * k[1] * cc - k[2] * s, k[0] * k[2] * cc + k[1] * s,
                k[1] * k[0] * cc + k[2] * s, c + k[1] * k[1] * cc, k[1] * k[2] * cc - k[0] * s,
                k[2] * k[0] * cc - k[1] * s, k[2] * k[1] * cc + k[0] * s, c + k[2] * k[2] * cc,
            )
            val a = r.copyOf()
            for (i in 0..2) for (j in 0..2) r[3 * i + j] = (0..2).sumOf { a[3 * i + it] * d[3 * it + j] }
        }
    }
}
