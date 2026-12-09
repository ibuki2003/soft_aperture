package dev.fuwa.softaperture

import android.content.Context

/** 撮影トリガの方式。 */
enum class TriggerMode { INTERVAL_MS, SPACING_PERCENT }

data class Settings(
    /** ガイド円の直径として扱う要求開口径 [mm]。 */
    val requiredApertureMm: Float = 20f,
    /** 物理開口径 [mm] の手動指定。null ならカメラ特性から算出した値を使う。 */
    val physicalApertureOverrideMm: Float? = null,
    val triggerMode: TriggerMode = TriggerMode.SPACING_PERCENT,
    /** INTERVAL_MS のときの撮影間隔 [ms]。 */
    val intervalMs: Int = 200,
    /** SPACING_PERCENT のときの撮影間隔。物理開口径に対する割合 [%]。 */
    val spacingPercent: Float = 50f,
    /** 塗り潰し率がこの値 [%] 以上で自動停止。0 で無効。 */
    val autoStopCoveragePercent: Float = 0f,
) {
    fun physicalApertureMm(fromCamera: Float): Float = physicalApertureOverrideMm ?: fromCamera

    fun save(ctx: Context) {
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putFloat("requiredApertureMm", requiredApertureMm)
            .putFloat("physicalApertureOverrideMm", physicalApertureOverrideMm ?: -1f)
            .putString("triggerMode", triggerMode.name)
            .putInt("intervalMs", intervalMs)
            .putFloat("spacingPercent", spacingPercent)
            .putFloat("autoStopCoveragePercent", autoStopCoveragePercent)
            .apply()
    }

    companion object {
        private const val PREFS = "settings"

        fun load(ctx: Context): Settings {
            val p = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val d = Settings()
            return Settings(
                requiredApertureMm = p.getFloat("requiredApertureMm", d.requiredApertureMm),
                physicalApertureOverrideMm = p.getFloat("physicalApertureOverrideMm", -1f).takeIf { it > 0f },
                triggerMode = TriggerMode.valueOf(p.getString("triggerMode", d.triggerMode.name)!!),
                intervalMs = p.getInt("intervalMs", d.intervalMs),
                spacingPercent = p.getFloat("spacingPercent", d.spacingPercent),
                autoStopCoveragePercent = p.getFloat("autoStopCoveragePercent", d.autoStopCoveragePercent),
            )
        }
    }
}
