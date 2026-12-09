package dev.fuwa.softaperture

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.os.Build
import android.util.Rational
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * RAW_SENSOR の画像を、同色の 2×2 画素の和で縦横 1/2 のベイヤー配列に縮小して DNG に書く。
 *
 * 和をとるので値は線形のまま失われず、黒レベル・白レベルも 4 倍にして書く。
 * DngCreator は縮小した画像を受け付けないため、TIFF/DNG を直接組み立てる。
 * レンズシェーディング補正 (GainMap) は含めない。
 */
object BinnedDng {
    fun write(out: OutputStream, image: Image, ch: CameraCharacteristics, result: TotalCaptureResult, exifOrientation: Int) {
        val plane = image.planes[0]
        val src = plane.buffer.order(ByteOrder.LITTLE_ENDIAN)
        val rowStride = plane.rowStride
        require(plane.pixelStride == 2)
        val w = image.width / 4 * 2; val h = image.height / 4 * 2
        val out16 = ShortArray(w * h)
        // 出力の行を帯に分けて並列に処理する。入力は行単位で ShortArray に一括コピーしてから足す
        (0 until BANDS).map { band ->
            pool.submit {
                val rowLen = image.width
                val r0 = ShortArray(rowLen); val r1 = ShortArray(rowLen)
                val view = src.duplicate().order(ByteOrder.LITTLE_ENDIAN)
                for (y in band * h / BANDS until (band + 1) * h / BANDS) {
                    val by = (y shr 1) * 4 + (y and 1)
                    view.position(by * rowStride); view.asShortBuffer().get(r0)
                    view.position((by + 2) * rowStride); view.asShortBuffer().get(r1)
                    val o = y * w
                    for (x in 0 until w) {
                        val bx = (x shr 1) * 4 + (x and 1)
                        val s = (r0[bx].toInt() and 0xffff) + (r0[bx + 2].toInt() and 0xffff) +
                            (r1[bx].toInt() and 0xffff) + (r1[bx + 2].toInt() and 0xffff)
                        out16[o + x] = minOf(s, 0xffff).toShort()
                    }
                }
            }
        }.forEach { it.get() }
        val pixels = ByteBuffer.allocate(w * h * 2).order(ByteOrder.LITTLE_ENDIAN)
        pixels.asShortBuffer().put(out16)

        val cfa = when (ch.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)) {
            CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG -> byteArrayOf(1, 0, 2, 1)
            CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG -> byteArrayOf(1, 2, 0, 1)
            CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR -> byteArrayOf(2, 1, 1, 0)
            else -> byteArrayOf(0, 1, 1, 2)
        }
        val black = result.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.map { it * 4 }
            ?: ch.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)!!.let { p ->
                listOf(p.getOffsetForIndex(0, 0), p.getOffsetForIndex(1, 0), p.getOffsetForIndex(0, 1), p.getOffsetForIndex(1, 1))
                    .map { it * 4f }
            }
        val white = (result.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
            ?: ch.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)!!) * 4

        val t = Tiff()
        t.long(254, 0) // NewSubfileType
        t.long(256, w); t.long(257, h)
        t.short(258, 16) // BitsPerSample
        t.short(259, 1) // Compression: none
        t.short(262, 32803) // PhotometricInterpretation: CFA
        t.ascii(271, Build.MANUFACTURER); t.ascii(272, Build.MODEL)
        t.stripOffsets = 273
        t.short(274, exifOrientation)
        t.short(277, 1) // SamplesPerPixel
        t.long(278, h) // RowsPerStrip
        t.long(279, w * h * 2) // StripByteCounts
        t.short(284, 1) // PlanarConfiguration
        t.ascii(305, "soft_aperture")
        t.shorts(33421, 2, 2) // CFARepeatPatternDim
        t.bytes(33422, cfa) // CFAPattern
        t.bytes(50706, byteArrayOf(1, 4, 0, 0)) // DNGVersion
        t.bytes(50707, byteArrayOf(1, 1, 0, 0)) // DNGBackwardVersion
        t.ascii(50708, "${Build.MANUFACTURER} ${Build.MODEL}") // UniqueCameraModel
        t.shorts(50713, 2, 2) // BlackLevelRepeatDim
        t.rationals(50714, black.map { Rational((it * 100).toInt(), 100) }, signed = false) // BlackLevel
        t.long(50717, white) // WhiteLevel
        ch.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1)?.let { t.rationals(50721, it.toList(), signed = true) }
        ch.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2)?.let { t.rationals(50722, it.toList(), signed = true) }
        result.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.let { t.rationals(50728, it.toList(), signed = false) } // AsShotNeutral
        ch.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1)?.let { t.short(50778, it) }
        ch.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.let { t.short(50779, it.toInt()) }
        ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1)?.let { t.rationals(50964, it.toList(), signed = true) }
        ch.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2)?.let { t.rationals(50965, it.toList(), signed = true) }
        t.write(out, pixels.array())
    }

    private const val BANDS = 4
    private val pool = java.util.concurrent.Executors.newFixedThreadPool(BANDS)

    private fun android.hardware.camera2.params.ColorSpaceTransform.toList(): List<Rational> =
        (0 until 9).map { getElement(it % 3, it / 3) }

    /** 1 IFD だけの little-endian TIFF。 */
    private class Tiff {
        private class Entry(val tag: Int, val type: Int, val count: Int, val data: ByteArray)
        private val entries = ArrayList<Entry>()
        var stripOffsets = -1

        private fun add(tag: Int, type: Int, count: Int, fill: ByteBuffer.() -> Unit) {
            val size = count * when (type) { 1, 2, 7 -> 1; 3 -> 2; 4 -> 4; else -> 8 }
            entries += Entry(tag, type, count, ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN).apply(fill).array())
        }
        fun short(tag: Int, v: Int) = add(tag, 3, 1) { putShort(v.toShort()) }
        fun shorts(tag: Int, vararg v: Int) = add(tag, 3, v.size) { v.forEach { putShort(it.toShort()) } }
        fun long(tag: Int, v: Int) = add(tag, 4, 1) { putInt(v) }
        fun bytes(tag: Int, v: ByteArray) = add(tag, 1, v.size) { put(v) }
        fun ascii(tag: Int, s: String) = (s.toByteArray() + 0).let { b -> add(tag, 2, b.size) { put(b) } }
        fun rationals(tag: Int, v: List<Rational>, signed: Boolean) =
            add(tag, if (signed) 10 else 5, v.size) { v.forEach { putInt(it.numerator); putInt(it.denominator) } }

        fun write(out: OutputStream, pixels: ByteArray) {
            val all = (entries + Entry(stripOffsets, 4, 1, ByteArray(4))).sortedBy { it.tag }
            val ifdSize = 2 + all.size * 12 + 4
            var dataOff = 8 + ifdSize
            val extOffsets = all.associateWith { e -> if (e.data.size > 4) dataOff.also { dataOff += (e.data.size + 1) and 1.inv() } else 0 }
            val imageOff = dataOff
            val head = ByteBuffer.allocate(imageOff).order(ByteOrder.LITTLE_ENDIAN)
            head.put('I'.code.toByte()).put('I'.code.toByte()).putShort(42).putInt(8)
            head.putShort(all.size.toShort())
            for (e in all) {
                head.putShort(e.tag.toShort()).putShort(e.type.toShort()).putInt(e.count)
                when {
                    e.tag == stripOffsets -> head.putInt(imageOff)
                    e.data.size > 4 -> head.putInt(extOffsets[e]!!)
                    else -> head.put(e.data.copyOf(4))
                }
            }
            head.putInt(0)
            for (e in all) if (e.data.size > 4) { head.position(extOffsets[e]!!); head.put(e.data) }
            out.write(head.array())
            out.write(pixels)
        }
    }
}
