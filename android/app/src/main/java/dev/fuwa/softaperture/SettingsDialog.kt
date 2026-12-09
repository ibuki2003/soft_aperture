package dev.fuwa.softaperture

import android.app.AlertDialog
import android.content.Context
import android.text.InputType
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.TextView

/** 設定 popup。OK で [onSave] に新しい設定を渡す。 */
object SettingsDialog {
    fun show(
        ctx: Context, current: Settings, cameraApertureMm: Float?,
        onSave: (Settings) -> Unit,
    ) {
        val pad = (16 * ctx.resources.displayMetrics.density).toInt()
        val root = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, 0)
        }
        fun label(text: String) = root.addView(TextView(ctx).apply { this.text = text })
        val d = Settings()

        /** 空欄なら初期値。初期値と同じ値は空欄で表示し、placeholder に初期値を示す。 */
        class Field(private val e: EditText, private val default: Float) {
            fun value(): Float = e.text.toString().toFloatOrNull()?.takeIf { it >= 0f } ?: default
        }
        fun number(name: String, value: Float, default: Float): Field {
            label(name)
            val e = EditText(ctx).apply {
                inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
                setText(if (value == default) "" else value.fmt())
                hint = default.fmt()
                root.addView(this)
            }
            return Field(e, default)
        }

        val required = number("要求開口径 [mm]", current.requiredApertureMm, d.requiredApertureMm)

        val camText = cameraApertureMm?.let { "%.3f".format(it) } ?: "取得不可"
        label("物理開口径 [mm] (空欄でカメラ値)")
        val physical = EditText(ctx).apply {
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
            setText(current.physicalApertureOverrideMm?.fmt() ?: "")
            hint = camText
            root.addView(this)
        }

        label("撮影トリガ")
        val byInterval = RadioButton(ctx).apply { text = "時間間隔"; id = 1 }
        val bySpacing = RadioButton(ctx).apply { text = "移動距離"; id = 2 }
        val group = RadioGroup(ctx).apply {
            orientation = RadioGroup.HORIZONTAL
            addView(byInterval); addView(bySpacing)
            check(if (current.triggerMode == TriggerMode.INTERVAL_MS) 1 else 2)
        }
        root.addView(group)

        val interval = number("時間間隔 [ms]", current.intervalMs.toFloat(), d.intervalMs.toFloat())
        val spacing = number("移動距離 [物理開口径に対する%] (撮影済みの最も近い位置から)", current.spacingPercent, d.spacingPercent)

        val limit = CheckBox(ctx).apply {
            text = "円の外では撮影しない"
            isChecked = current.limitToCircle
            root.addView(this)
        }
        val margin = number("円の外側の余裕 [物理開口径に対する%]", current.boundaryMarginPercent, d.boundaryMarginPercent)

        val autoStop = number("自動停止する塗り潰し率 [%] (0 で無効)", current.autoStopCoveragePercent, d.autoStopCoveragePercent)
        label("保存形式")
        val formatGroup = RadioGroup(ctx).apply {
            orientation = RadioGroup.VERTICAL
            CaptureFormat.entries.forEachIndexed { i, f ->
                addView(RadioButton(ctx).apply { text = f.label; id = 100 + i })
            }
            check(100 + current.captureFormat.ordinal)
        }
        root.addView(formatGroup)

        val maxExposure = number("露光時間の上限 [ms] (0 で無効)", current.maxExposureMs, d.maxExposureMs)

        AlertDialog.Builder(ctx)
            .setTitle("設定")
            .setView(android.widget.ScrollView(ctx).apply { addView(root) })
            .setPositiveButton("OK") { _, _ ->
                val s = Settings(
                    requiredApertureMm = required.value().coerceAtLeast(0.1f),
                    physicalApertureOverrideMm = physical.text.toString().toFloatOrNull()?.takeIf { it > 0f },
                    triggerMode = if (group.checkedRadioButtonId == 1) TriggerMode.INTERVAL_MS else TriggerMode.SPACING_PERCENT,
                    intervalMs = interval.value().toInt().coerceAtLeast(1),
                    spacingPercent = spacing.value().coerceAtLeast(1f),
                    autoStopCoveragePercent = autoStop.value().coerceAtMost(100f),
                    maxExposureMs = maxExposure.value(),
                    limitToCircle = limit.isChecked,
                    boundaryMarginPercent = margin.value(),
                    captureFormat = CaptureFormat.entries[formatGroup.checkedRadioButtonId - 100],
                )
                onSave(s)
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }
}

private fun Float.fmt(): String = if (this == toInt().toFloat()) toInt().toString() else toString()
