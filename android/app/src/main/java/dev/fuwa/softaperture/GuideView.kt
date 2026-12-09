package dev.fuwa.softaperture

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View
import kotlin.math.min

/**
 * 中央の円形ガイド。外周円の直径が要求開口径、撮影済み位置を物理開口径の円で塗る。
 * 座標は端末変位 [mm] (x: 右, y: 上)。
 */
class GuideView(ctx: Context) : View(ctx) {
    private var requiredMm = 20f
    private var brushMm = 2f
    private val points = ArrayList<Pair<Float, Float>>()
    private var current: Pair<Float, Float>? = null
    /** フォーカス指定点 (view 座標)。 */
    var focusPoint: Pair<Float, Float>? = null
        set(v) { field = v; invalidate() }

    private var layer: Bitmap? = null
    private val outline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 4f; color = Color.WHITE
    }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(255, 60, 200, 255) }
    private val layerPaint = Paint().apply { alpha = 110 }
    private val cursor = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 3f; color = Color.YELLOW
    }
    private val focusPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 3f; color = Color.GREEN
    }

    private val guideRadiusPx get() = 0.4f * min(width, height)
    private val pxPerMm get() = guideRadiusPx / (requiredMm / 2)

    fun configure(requiredMm: Float, physicalMm: Float) {
        this.requiredMm = requiredMm
        this.brushMm = physicalMm
        clear()
    }

    fun clear() {
        points.clear(); current = null
        layer?.eraseColor(Color.TRANSPARENT)
        invalidate()
    }

    fun addPoint(xMm: Float, yMm: Float) {
        points += xMm to yMm
        layer?.let { paintPoint(Canvas(it), xMm, yMm) }
        invalidate()
    }

    fun setCurrent(xMm: Float, yMm: Float) { current = xMm to yMm; invalidate() }

    private fun toPx(xMm: Float, yMm: Float) = (width / 2f + xMm * pxPerMm) to (height / 2f - yMm * pxPerMm)

    private fun paintPoint(c: Canvas, xMm: Float, yMm: Float) {
        val (x, y) = toPx(xMm, yMm)
        c.drawCircle(x, y, brushMm / 2 * pxPerMm, fill)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        if (w == 0 || h == 0) return
        layer = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also { b ->
            val c = Canvas(b)
            points.forEach { (x, y) -> paintPoint(c, x, y) }
        }
    }

    override fun onDraw(canvas: Canvas) {
        layer?.let { canvas.drawBitmap(it, 0f, 0f, layerPaint) }
        canvas.drawCircle(width / 2f, height / 2f, guideRadiusPx, outline)
        // 物理開口径の大きさの参照円 (中心)
        canvas.drawCircle(width / 2f, height / 2f, brushMm / 2 * pxPerMm, outline.apply { alpha = 120 })
        outline.alpha = 255
        current?.let { (xm, ym) ->
            val (x, y) = toPx(xm, ym)
            canvas.drawCircle(x, y, brushMm / 2 * pxPerMm, cursor)
            canvas.drawLine(x - 12, y, x + 12, y, cursor)
            canvas.drawLine(x, y - 12, x, y + 12, cursor)
        }
        focusPoint?.let { (x, y) -> canvas.drawRect(x - 40, y - 40, x + 40, y + 40, focusPaint) }
    }
}
