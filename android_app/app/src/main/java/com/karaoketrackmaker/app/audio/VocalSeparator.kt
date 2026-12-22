package com.karaoketrackmaker.app.audio

import android.content.ContentValues
import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin

data class DecodedAudio(
    val left: FloatArray,
    val right: FloatArray,
    val sampleRate: Int
)

data class SeparationResult(
    val instrumentalFile: File,
    val vocalsFile: File,
    val durationSec: Int
)

object VocalSeparator {

    private const val N_FFT = 4096
    private const val HOP = 1024

    fun separate(
        context: Context,
        sourceUri: Uri,
        baseName: String,
        strength: Float,
        outputDir: File,
        onProgress: (Int, String) -> Unit
    ): SeparationResult {
        outputDir.mkdirs()
        onProgress(5, "Decoding audio file...")
        val decoded = decodeUriToStereoPcm(context, sourceUri) { pct ->
            onProgress(5 + (pct * 0.25f).toInt(), "Decoding audio file...")
        }

        val nSamples = decoded.left.size
        if (nSamples == 0) {
            throw IllegalStateException("Could not decode any audio samples from this file.")
        }

        onProgress(30, "Removing singer vocals...")
        val mid = FloatArray(nSamples) { i -> 0.5f * (decoded.left[i] + decoded.right[i]) }
        val side = FloatArray(nSamples) { i -> 0.5f * (decoded.left[i] - decoded.right[i]) }

        val window = FloatArray(N_FFT) { i ->
            (0.5 * (1.0 - cos(2.0 * PI * i / (N_FFT - 1)))).toFloat()
        }

        val freqs = FloatArray(N_FFT / 2 + 1) { k ->
            k.toFloat() * decoded.sampleRate.toFloat() / N_FFT.toFloat()
        }
        val bandWeight = FloatArray(N_FFT / 2 + 1) { k ->
            val f = freqs[k]
            val lowRamp = ((f - 140f) / 120f).coerceIn(0f, 1f)
            val highRamp = 1f - 0.75f * ((f - 7500f) / 2500f).coerceIn(0f, 1f)
            lowRamp * highRamp
        }

        val pad = N_FFT / 2
        val paddedLen = nSamples + 2 * pad
        val nFrames = 1 + (paddedLen - N_FFT) / HOP
        val outLen = N_FFT + (nFrames - 1) * HOP

        val instMidOut = FloatArray(outLen)
        val vocMidOut = FloatArray(outLen)
        val winSum = FloatArray(outLen)

        val mReal = FloatArray(N_FFT)
        val mImag = FloatArray(N_FFT)
        val sReal = FloatArray(N_FFT)
        val sImag = FloatArray(N_FFT)
        val vReal = FloatArray(N_FFT)
        val vImag = FloatArray(N_FFT)

        val clampedStrength = strength.coerceIn(0f, 1f)
        val cosTable = FloatArray(N_FFT / 2) { k -> cos(2.0 * PI * k / N_FFT).toFloat() }
        val sinTable = FloatArray(N_FFT / 2) { k -> sin(2.0 * PI * k / N_FFT).toFloat() }

        for (frameIdx in 0 until nFrames) {
            val start = frameIdx * HOP
            for (i in 0 until N_FFT) {
                val srcIdx = (start + i - pad).coerceIn(0, nSamples - 1)
                val w = window[i]
                mReal[i] = mid[srcIdx] * w
                mImag[i] = 0f
                sReal[i] = side[srcIdx] * w
                sImag[i] = 0f
            }

            fft(mReal, mImag, inverse = false, cosTable = cosTable, sinTable = sinTable)
            fft(sReal, sImag, inverse = false, cosTable = cosTable, sinTable = sinTable)

            for (k in 0..N_FFT / 2) {
                val mr = mReal[k]
                val mi = mImag[k]
                val sr = sReal[k]
                val si = sImag[k]
                val magM2 = mr * mr + mi * mi
                val magS2 = sr * sr + si * si
                val centerRatio = magM2 / (magM2 + magS2 + 1e-10f)
                val vocalProb = ((centerRatio - 0.45f) / 0.55f).coerceIn(0f, 1f)
                val midGain = 1f - clampedStrength * bandWeight[k] * vocalProb.pow(1.2f)
                val vocGain = 1f - midGain

                vReal[k] = mr * vocGain
                vImag[k] = mi * vocGain
                mReal[k] = mr * midGain
                mImag[k] = mi * midGain

                if (k in 1 until N_FFT / 2) {
                    val mirror = N_FFT - k
                    vReal[mirror] = mReal[mirror] * vocGain
                    vImag[mirror] = mImag[mirror] * vocGain
                    mReal[mirror] *= midGain
                    mImag[mirror] *= midGain
                }
            }

            fft(mReal, mImag, inverse = true, cosTable = cosTable, sinTable = sinTable)
            fft(vReal, vImag, inverse = true, cosTable = cosTable, sinTable = sinTable)

            for (i in 0 until N_FFT) {
                val w = window[i]
                val outPos = start + i
                instMidOut[outPos] += mReal[i] * w
                vocMidOut[outPos] += vReal[i] * w
                winSum[outPos] += w * w
            }

            if (frameIdx % 40 == 0) {
                val pct = 30 + ((frameIdx.toFloat() / nFrames) * 55f).toInt()
                onProgress(pct, "Removing singer vocals...")
            }
        }

        val instLeft = FloatArray(nSamples)
        val instRight = FloatArray(nSamples)
        val vocMono = FloatArray(nSamples)
        for (i in 0 until nSamples) {
            val idx = i + pad
            val norm = if (winSum[idx] > 1e-8f) winSum[idx] else 1f
            val iMid = instMidOut[idx] / norm
            val sVal = side[i]
            instLeft[i] = (iMid + sVal).coerceIn(-1f, 1f)
            instRight[i] = (iMid - sVal).coerceIn(-1f, 1f)
            vocMono[i] = (vocMidOut[idx] / norm).coerceIn(-1f, 1f)
        }

        onProgress(88, "Saving karaoke track...")
        val safeBase = baseName.replace(Regex("[^A-Za-z0-9._-]+"), "_").trim('_').ifEmpty { "song" }
        val instFile = File(outputDir, "${safeBase}_karaoke.wav")
        val vocFile = File(outputDir, "${safeBase}_vocals.wav")

        writeStereoWav(instFile, instLeft, instRight, decoded.sampleRate)
        writeStereoWav(vocFile, vocMono, vocMono, decoded.sampleRate)

        onProgress(100, "Karaoke track ready!")
        return SeparationResult(
            instrumentalFile = instFile,
            vocalsFile = vocFile,
            durationSec = (nSamples / decoded.sampleRate).coerceAtLeast(1)
        )
    }

    fun saveWavToDownloads(context: Context, sourceFile: File, displayName: String): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, displayName)
                put(MediaStore.Downloads.MIME_TYPE, "audio/wav")
                put(
                    MediaStore.Downloads.RELATIVE_PATH,
                    "${Environment.DIRECTORY_DOWNLOADS}/KaraokeTrackMaker"
                )
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("Unable to create file in Downloads.")
            resolver.openOutputStream(uri)?.use { out ->
                sourceFile.inputStream().use { input -> input.copyTo(out) }
            }
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            return "Downloads/KaraokeTrackMaker/$displayName"
        } else {
            @Suppress("DEPRECATION")
            val downloadsDir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
                "KaraokeTrackMaker"
            )
            downloadsDir.mkdirs()
            val dest = File(downloadsDir, displayName)
            sourceFile.copyTo(dest, overwrite = true)
            return dest.absolutePath
        }
    }

    private fun decodeUriToStereoPcm(
        context: Context,
        uri: Uri,
        onDecodeProgress: (Int) -> Unit
    ): DecodedAudio {
        val extractor = MediaExtractor()
        extractor.setDataSource(context, uri, null)

        var audioTrackIdx = -1
        var format: MediaFormat? = null
        for (i in 0 until extractor.trackCount) {
            val tf = extractor.getTrackFormat(i)
            val mime = tf.getString(MediaFormat.KEY_MIME) ?: ""
            if (mime.startsWith("audio/")) {
                audioTrackIdx = i
                format = tf
                break
            }
        }
        if (audioTrackIdx < 0 || format == null) {
            extractor.release()
            throw IllegalArgumentException("No audio track found in selected file.")
        }

        extractor.selectTrack(audioTrackIdx)
        val mime = format.getString(MediaFormat.KEY_MIME)!!
        var sampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        var channelCount = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        val durationUs = if (format.containsKey(MediaFormat.KEY_DURATION)) {
            format.getLong(MediaFormat.KEY_DURATION)
        } else {
            0L
        }

        val codec = MediaCodec.createDecoderByType(mime)
        codec.configure(format, null, null, 0)
        codec.start()

        val bufferInfo = MediaCodec.BufferInfo()
        val leftList = ArrayList<Float>(1024 * 64)
        val rightList = ArrayList<Float>(1024 * 64)
        var sawInputEOS = false
        var sawOutputEOS = false

        try {
            while (!sawOutputEOS) {
                if (!sawInputEOS) {
                    val inIdx = codec.dequeueInputBuffer(10_000)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)!!
                        val sampleSize = extractor.readSampleData(inBuf, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(
                                inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                            sawInputEOS = true
                        } else {
                            val pts = extractor.sampleTime
                            codec.queueInputBuffer(inIdx, 0, sampleSize, pts, 0)
                            extractor.advance()
                            if (durationUs > 0L) {
                                onDecodeProgress(((pts * 100L) / durationUs).toInt().coerceIn(0, 100))
                            }
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10_000)
                when {
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val newFmt = codec.outputFormat
                        if (newFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                            sampleRate = newFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        }
                        if (newFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                            channelCount = newFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                        }
                    }
                    outIdx >= 0 -> {
                        val outBuf = codec.getOutputBuffer(outIdx)
                        if (outBuf != null && bufferInfo.size > 0) {
                            outBuf.position(bufferInfo.offset)
                            outBuf.limit(bufferInfo.offset + bufferInfo.size)
                            val shortBuf = outBuf.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                            val nShorts = shortBuf.remaining()
                            val frames = nShorts / channelCount
                            for (f in 0 until frames) {
                                val l = shortBuf.get() / 32768f
                                val r = if (channelCount >= 2) {
                                    val rVal = shortBuf.get() / 32768f
                                    for (c in 2 until channelCount) shortBuf.get()
                                    rVal
                                } else {
                                    l
                                }
                                leftList.add(l)
                                rightList.add(r)
                            }
                        }
                        codec.releaseOutputBuffer(outIdx, false)
                        if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            sawOutputEOS = true
                        }
                    }
                }
            }
        } finally {
            codec.stop()
            codec.release()
            extractor.release()
        }

        return DecodedAudio(
            left = leftList.toFloatArray(),
            right = rightList.toFloatArray(),
            sampleRate = sampleRate
        )
    }

    private fun fft(
        real: FloatArray,
        imag: FloatArray,
        inverse: Boolean,
        cosTable: FloatArray,
        sinTable: FloatArray
    ) {
        val n = real.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = real[i]; real[i] = real[j]; real[j] = tr
                val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti
            }
        }

        var len = 2
        while (len <= n) {
            val halfLen = len shr 1
            val step = n / len
            for (i in 0 until n step len) {
                var tableIdx = 0
                for (k in 0 until halfLen) {
                    val c = cosTable[tableIdx]
                    val s = if (inverse) sinTable[tableIdx] else -sinTable[tableIdx]
                    val evenIdx = i + k
                    val oddIdx = evenIdx + halfLen
                    val tre = real[oddIdx] * c - imag[oddIdx] * s
                    val tim = real[oddIdx] * s + imag[oddIdx] * c
                    real[oddIdx] = real[evenIdx] - tre
                    imag[oddIdx] = imag[evenIdx] - tim
                    real[evenIdx] += tre
                    imag[evenIdx] += tim
                    tableIdx += step
                }
            }
            len = len shl 1
        }

        if (inverse) {
            val invN = 1f / n
            for (i in 0 until n) {
                real[i] *= invN
                imag[i] *= invN
            }
        }
    }

    private fun writeStereoWav(
        file: File,
        left: FloatArray,
        right: FloatArray,
        sampleRate: Int
    ) {
        val numSamples = left.size
        val dataSize = numSamples * 2 * 2
        val byteRate = sampleRate * 2 * 2

        BufferedOutputStream(FileOutputStream(file), 65536).use { out ->
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            header.put("RIFF".toByteArray(Charsets.US_ASCII))
            header.putInt(36 + dataSize)
            header.put("WAVE".toByteArray(Charsets.US_ASCII))
            header.put("fmt ".toByteArray(Charsets.US_ASCII))
            header.putInt(16)
            header.putShort(1) // PCM
            header.putShort(2) // Stereo
            header.putInt(sampleRate)
            header.putInt(byteRate)
            header.putShort(4) // Block align
            header.putShort(16) // Bits per sample
            header.put("data".toByteArray(Charsets.US_ASCII))
            header.putInt(dataSize)
            out.write(header.array())

            val chunkFrames = 4096
            val pcmBuf = ByteBuffer.allocate(chunkFrames * 4).order(ByteOrder.LITTLE_ENDIAN)
            var idx = 0
            while (idx < numSamples) {
                pcmBuf.clear()
                val end = (idx + chunkFrames).coerceAtMost(numSamples)
                for (i in idx until end) {
                    val l = (left[i].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                    val r = (right[i].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                    pcmBuf.putShort(l)
                    pcmBuf.putShort(r)
                }
                out.write(pcmBuf.array(), 0, pcmBuf.position())
                idx = end
            }
        }
        // Ensure size is flushed
        RandomAccessFile(file, "r").close()
    }
}
