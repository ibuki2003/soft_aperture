package dev.fuwa.softaperture

import kotlin.math.hypot

/**
 * 要求開口径の円を格子に分割し、撮影位置ごとに物理開口径の円で塗った割合を数える。
 * 座標は円の中心を原点とする [mm]。
 */
class CoverageMap(private val requiredMm: Float, private val brushMm: Float, private val n: Int = 128) {
    private val cell = requiredMm / n
    private val inside = BooleanArray(n * n)
    private val painted = BooleanArray(n * n)
    private val insideCount: Int
    private var paintedCount = 0

    init {
        var c = 0
        for (j in 0 until n) for (i in 0 until n) {
            if (hypot(cx(i), cx(j)) <= requiredMm / 2) { inside[j * n + i] = true; c++ }
        }
        insideCount = c
    }

    private fun cx(i: Int) = (i + 0.5f) * cell - requiredMm / 2

    fun paint(x: Float, y: Float) {
        val r = brushMm / 2
        val i0 = ((x - r + requiredMm / 2) / cell).toInt().coerceIn(0, n - 1)
        val i1 = ((x + r + requiredMm / 2) / cell).toInt().coerceIn(0, n - 1)
        val j0 = ((y - r + requiredMm / 2) / cell).toInt().coerceIn(0, n - 1)
        val j1 = ((y + r + requiredMm / 2) / cell).toInt().coerceIn(0, n - 1)
        for (j in j0..j1) for (i in i0..i1) {
            val k = j * n + i
            if (inside[k] && !painted[k] && hypot(cx(i) - x, cx(j) - y) <= r) {
                painted[k] = true; paintedCount++
            }
        }
    }

    /** 塗り潰し率 [0, 1]。 */
    val coverage: Float get() = if (insideCount == 0) 0f else paintedCount.toFloat() / insideCount
}
