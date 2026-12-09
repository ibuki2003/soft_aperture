package dev.fuwa.softaperture

import android.app.AlertDialog
import android.content.Context
import android.text.InputType
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.TextView

/** 設定 popup。OK で [onSave] に新しい設定を渡す。 */
object SettingsDialog {
    fun show(ctx: Context, current: Settings, cameraApertureMm: Float?, onSave: (Settings) -> Unit) {
        val pad = (16 * ctx.resources.displayMetrics.density).toInt()
        val root = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, 0)
        }
        fun label(text: String) = root.addView(TextView(ctx).apply { this.text = text })
        fun number(value: String, hint: String = "") = EditText(ctx).apply {
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
            setText(value)
            this.hint = hint
            root.addView(this)
        }

        label("要求開口径 [mm]")
        val required = number(current.requiredApertureMm.toString())

        val camText = cameraApertureMm?.let { "%.3f".format(it) } ?: "取得不可"
        label("物理開口径 [mm] (空欄でカメラ値: $camText)")
        val physical = number(current.physicalApertureOverrideMm?.toString() ?: "", camText)

        label("撮影トリガ")
        val byInterval = RadioButton(ctx).apply { text = "時間間隔"; id = 1 }
        val bySpacing = RadioButton(ctx).apply { text = "移動距離"; id = 2 }
        val group = RadioGroup(ctx).apply {
            orientation = RadioGroup.HORIZONTAL
            addView(byInterval); addView(bySpacing)
            check(if (current.triggerMode == TriggerMode.INTERVAL_MS) 1 else 2)
        }
        root.addView(group)

        label("時間間隔 [ms]")
        val interval = number(current.intervalMs.toString())
        label("移動距離 [物理開口径に対する%]")
        val spacing = number(current.spacingPercent.toString())
        label("自動停止する塗り潰し率 [%] (0 で無効)")
        val autoStop = number(current.autoStopCoveragePercent.toString())

        AlertDialog.Builder(ctx)
            .setTitle("設定")
            .setView(android.widget.ScrollView(ctx).apply { addView(root) })
            .setPositiveButton("OK") { _, _ ->
                fun EditText.f(default: Float) = text.toString().toFloatOrNull()?.takeIf { it >= 0f } ?: default
                val s = Settings(
                    requiredApertureMm = required.f(current.requiredApertureMm).coerceAtLeast(0.1f),
                    physicalApertureOverrideMm = physical.text.toString().toFloatOrNull()?.takeIf { it > 0f },
                    triggerMode = if (group.checkedRadioButtonId == 1) TriggerMode.INTERVAL_MS else TriggerMode.SPACING_PERCENT,
                    intervalMs = interval.f(current.intervalMs.toFloat()).toInt().coerceAtLeast(1),
                    spacingPercent = spacing.f(current.spacingPercent).coerceAtLeast(1f),
                    autoStopCoveragePercent = autoStop.f(current.autoStopCoveragePercent).coerceAtMost(100f),
                )
                onSave(s)
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }
}
