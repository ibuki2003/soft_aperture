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
 * IMU の生値を [rawSink] へ流しつつ、加速度の二重積分で端末の変位を推定する。
 *
 * [reset] 後、静止状態が [CALIB_NS] 続くまで加速度 (重力 + バイアス) とジャイロバイアスの平均を端末座標系で測る。
 * 以後はジャイロ積分で較正時点からの相対姿勢を追い、加速度を較正時点の端末座標系に戻して重力分を差し引き積分する。
 * (game rotation vector は静止中も 0.1° 単位で揺れ、重力が漏れて大きくドリフトするため使わない)
 * 変位は較正完了時点の端末座標系 (x: 右, y: 上, z: 画面手前) [mm]。
 */
class MotionTracker(ctx: Context) : SensorEventListener {
    fun interface RawSink {
        fun onSensor(sensorName: String, timestampNs: Long, values: FloatArray)
    }

    /** 較正結果。いずれも端末座標系。 */
    class Calibration(val timestampNs: Long, val accelMean: DoubleArray, val gyroBias: DoubleArray, val samples: Int)

    @Volatile var rawSink: RawSink? = null
    @Volatile var onCalibrated: ((Calibration) -> Unit)? = null

    private val sm = ctx.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val thread = HandlerThread("imu").apply { start() }
    private val handler = Handler(thread.looper)
    private val lock = Any()

    // 較正
    private var calibrating = false
    private val calibAccel = ArrayList<Pair<Long, DoubleArray>>()
    private val calibGyro = ArrayList<Pair<Long, DoubleArray>>()
    private var lastGyroNorm = 0.0
    private var calib: Calibration? = null

    // 推定状態 (較正時点の端末座標系)
    /** 現在の端末座標系 → 較正時点の端末座標系 (row-major)。 */
    private val rot = DoubleArray(9)
    private var lastGyroTs = 0L
    private val vel = DoubleArray(3)
    private val pos = DoubleArray(3)
    private var lastAccelTs = 0L

    val isCalibrated: Boolean get() = synchronized(lock) { calib != null }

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

    /** 推定を破棄して較正からやり直す。 */
    fun reset() = synchronized(lock) {
        calib = null
        calibrating = true
        calibAccel.clear(); calibGyro.clear()
    }

    /** 較正完了時点の端末座標系での変位 [mm]。未較正なら 0。 */
    fun positionMm(): FloatArray = synchronized(lock) {
        FloatArray(3) { (pos[it] * 1000.0).toFloat() }
    }

    override fun onSensorChanged(e: SensorEvent) {
        when (e.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> {
                rawSink?.onSensor("accel", e.timestamp, e.values)
                onAccel(e.timestamp, e.values)
            }
            Sensor.TYPE_GYROSCOPE -> {
                rawSink?.onSensor("gyro", e.timestamp, e.values)
                onGyro(e.timestamp, e.values)
            }
            Sensor.TYPE_GAME_ROTATION_VECTOR -> rawSink?.onSensor("game_rot", e.timestamp, e.values)
            Sensor.TYPE_LINEAR_ACCELERATION -> rawSink?.onSensor("linear_accel", e.timestamp, e.values)
        }
    }

    private fun onGyro(ts: Long, w: FloatArray) = synchronized(lock) {
        val v = DoubleArray(3) { w[it].toDouble() }
        lastGyroNorm = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if (calibrating) {
            if (lastGyroNorm > STILL_GYRO_RAD_S) { calibAccel.clear(); calibGyro.clear() }
            else calibGyro += ts to v
            return@synchronized
        }
        val c = calib ?: return@synchronized
        if (lastGyroTs != 0L) {
            val dt = (ts - lastGyroTs) * 1e-9
            rotate(DoubleArray(3) { (v[it] - c.gyroBias[it]) * dt })
        }
        lastGyroTs = ts
    }

    /** rot ← rot · exp([θ]×) */
    private fun rotate(t: DoubleArray) {
        val th = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2])
        if (th < 1e-12) return
        val k = DoubleArray(3) { t[it] / th }
        val s = sin(th); val c = cos(th); val cc = 1 - c
        val d = doubleArrayOf(
            c + k[0] * k[0] * cc, k[0] * k[1] * cc - k[2] * s, k[0] * k[2] * cc + k[1] * s,
            k[1] * k[0] * cc + k[2] * s, c + k[1] * k[1] * cc, k[1] * k[2] * cc - k[0] * s,
            k[2] * k[0] * cc - k[1] * s, k[2] * k[1] * cc + k[0] * s, c + k[2] * k[2] * cc,
        )
        val r = rot.copyOf()
        for (i in 0..2) for (j in 0..2) rot[3 * i + j] = (0..2).sumOf { r[3 * i + it] * d[3 * it + j] }
    }

    private fun onAccel(ts: Long, a: FloatArray) {
        var done: Calibration? = null
        synchronized(lock) {
            val v = DoubleArray(3) { a[it].toDouble() }
            if (calibrating) {
                done = calibrate(ts, v)
                return@synchronized
            }
            val c = calib ?: return@synchronized
            if (lastAccelTs != 0L) {
                val dt = (ts - lastAccelTs) * 1e-9
                for (i in 0..2) {
                    val a0 = rot[3 * i] * v[0] + rot[3 * i + 1] * v[1] + rot[3 * i + 2] * v[2]
                    vel[i] += (a0 - c.accelMean[i]) * dt
                    pos[i] += vel[i] * dt
                }
            }
            lastAccelTs = ts
        }
        done?.let { onCalibrated?.invoke(it) }
    }

    /** 静止判定しつつサンプルを貯め、十分たまったら較正を確定する。 */
    private fun calibrate(ts: Long, a: DoubleArray): Calibration? {
        if (lastGyroNorm > STILL_GYRO_RAD_S) return null
        calibAccel += ts to a
        if (ts - calibAccel.first().first < CALIB_NS || calibGyro.isEmpty()) return null

        val mean = DoubleArray(3) { i -> calibAccel.sumOf { it.second[i] } / calibAccel.size }
        val maxDev = calibAccel.maxOf { (_, v) -> sqrt((0..2).sumOf { (v[it] - mean[it]).let { d -> d * d } }) }
        if (maxDev > STILL_ACCEL_M_S2) {
            // 前半を捨てて窓をずらす
            val cut = calibAccel[calibAccel.size / 2].first
            calibAccel.removeAll { it.first < cut }
            calibGyro.removeAll { it.first < cut }
            return null
        }
        val gyroBias = DoubleArray(3) { i -> calibGyro.sumOf { it.second[i] } / calibGyro.size }
        calibrating = false
        rot.fill(0.0); rot[0] = 1.0; rot[4] = 1.0; rot[8] = 1.0
        vel.fill(0.0); pos.fill(0.0)
        lastAccelTs = ts; lastGyroTs = 0L
        return Calibration(ts, mean, gyroBias, calibAccel.size).also {
            calib = it; calibAccel.clear(); calibGyro.clear()
        }
    }

    override fun onAccuracyChanged(sensor: Sensor, accuracy: Int) {}

    companion object {
        const val CALIB_NS = 500_000_000L
        private const val STILL_GYRO_RAD_S = 0.05
        private const val STILL_ACCEL_M_S2 = 0.3
    }
}
