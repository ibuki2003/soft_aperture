package dev.fuwa.softaperture

import android.content.Context

/** 撮影トリガの方式。 */
enum class TriggerMode { INTERVAL_MS, SPACING_PERCENT }

/** 撮影画像の保存形式。 */
enum class CaptureFormat(val label: String) {
    /** RAW_SENSOR をそのまま DNG に。 */
    RAW("RAW"),
    /** RAW_SENSOR を同色 2×2 の和で縦横 1/2 にした DNG。 */
    RAW_BINNED("RAW 1/2"),
    /** ISP 現像の JPEG。トーンカーブを既知の曲線に固定し、エッジ強調とノイズ除去を切る。 */
    JPEG_TONEMAP("JPEG (既知トーンカーブ)"),
}

data class Settings(
    /** ガイド円の直径として扱う要求開口径 [mm]。 */
    val requiredApertureMm: Float = 20f,
    /** 物理開口径 [mm] の手動指定。null ならカメラ特性から算出した値を使う。 */
    val physicalApertureOverrideMm: Float? = null,
    val triggerMode: TriggerMode = TriggerMode.SPACING_PERCENT,
    /** INTERVAL_MS のときの撮影間隔 [ms]。 */
    val intervalMs: Int = 200,
    /** SPACING_PERCENT のときの撮影間隔。物理開口径に対する割合 [%]。撮影済みの最も近い位置からの距離で判定する。 */
    val spacingPercent: Float = 50f,
    /** 塗り潰し率がこの値 [%] 以上で自動停止。0 で無効。 */
    val autoStopCoveragePercent: Float = 0f,
    /** 撮影中の露光時間の上限 [ms]。AE の値がこれを超えたら ISO で補う。0 で無効。 */
    val maxExposureMs: Float = 10f,
    /** 視点がガイドの円 (ブラシがはみ出さない範囲 + 余裕) の外にあるときは撮影しない。位置推定が壊れていても撮れるよう無効にできる。 */
    val limitToCircle: Boolean = true,
    /** 撮影範囲の余裕。物理開口径に対する割合 [%]。視点中心の許容半径は (D − a)/2 + a·この値/100。 */
    val boundaryMarginPercent: Float = 25f,
    val captureFormat: CaptureFormat = CaptureFormat.RAW,
) {
    /** 撮影を許す視点中心の半径 [mm]。 */
    fun captureRadiusMm(physicalMm: Float): Float =
        (requiredApertureMm - physicalMm) / 2 + physicalMm * boundaryMarginPercent / 100

    fun physicalApertureMm(fromCamera: Float): Float = physicalApertureOverrideMm ?: fromCamera

    fun save(ctx: Context) {
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putFloat("requiredApertureMm", requiredApertureMm)
            .putFloat("physicalApertureOverrideMm", physicalApertureOverrideMm ?: -1f)
            .putString("triggerMode", triggerMode.name)
            .putInt("intervalMs", intervalMs)
            .putFloat("spacingPercent", spacingPercent)
            .putFloat("autoStopCoveragePercent", autoStopCoveragePercent)
            .putFloat("maxExposureMs", maxExposureMs)
            .putBoolean("limitToCircle", limitToCircle)
            .putFloat("boundaryMarginPercent", boundaryMarginPercent)
            .putString("captureFormat", captureFormat.name)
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
                maxExposureMs = p.getFloat("maxExposureMs", d.maxExposureMs),
                limitToCircle = p.getBoolean("limitToCircle", d.limitToCircle),
                boundaryMarginPercent = p.getFloat("boundaryMarginPercent", d.boundaryMarginPercent),
                captureFormat = p.getString("captureFormat", null)
                    ?.let { n -> CaptureFormat.entries.find { it.name == n } } ?: d.captureFormat,
            )
        }
    }
}

