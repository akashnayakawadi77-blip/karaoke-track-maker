package com.karaoketrackmaker.app.audio

import android.content.ContentValues
import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin

data class SeparationResult(
    val instrumentalWav: File,
    val vocalsWav: File,
    val instrumentalMp3: File?,
    val vocalsMp3: File?,
    val durationSec: Int
)

data class DecodedFileInfo(
    val rawFile: File,
    val sampleRate: Int,
    val totalFrames: Int
)

object VocalSeparator {

    private const val N_FFT = 4096
    private const val HOP = 1024
    private const val PAD = N_FFT / 2
    private const val RING_SIZE = 8192
    private const val RING_MASK = RING_SIZE - 1

    fun separate(
        context: Context,
        sourceUri: Uri,
        baseName: String,
        strength: Float,
        outputDir: File,
        onProgress: (Int, String) -> Unit
    ): SeparationResult {
        outputDir.mkdirs()
        var lastReportedPct = -1
        fun report(pct: Int, msg: String) {
            val clamped = pct.coerceIn(0, 100)
            if (clamped != lastReportedPct) {
                lastReportedPct = clamped
                onProgress(clamped, msg)
            }
        }

        report(5, "Decoding audio file...")
        val rawPcmFile = File(outputDir, "decoded_stereo.pcm")
        val decoded = decodeUriToRawStereoFile(context, sourceUri, rawPcmFile) { pct ->
            report(5 + (pct * 0.25f).toInt(), "Decoding audio file...")
        }

        val nSamples = decoded.totalFrames
        if (nSamples <= 0) {
            rawPcmFile.delete()
            throw IllegalStateException("Could not decode any audio samples from this file.")
        }

        report(30, "Removing singer vocals...")

        val safeBase = baseName.replace(Regex("[^A-Za-z0-9._-]+"), "_").trim('_').ifEmpty { "song" }
        val instFile = File(outputDir, "${safeBase}_karaoke.wav")
        val vocFile = File(outputDir, "${safeBase}_vocals.wav")
        val instMp3File = File(outputDir, "${safeBase}_karaoke.mp3")
        val vocMp3File = File(outputDir, "${safeBase}_vocals.mp3")

        try {
            processStreamingStft(
                rawFile = decoded.rawFile,
                nSamples = nSamples,
                sampleRate = decoded.sampleRate,
                strength = strength,
                instFile = instFile,
                vocFile = vocFile
            ) { pct ->
                report(30 + (pct * 0.58f).toInt(), "Removing singer vocals...")
            }
        } finally {
            rawPcmFile.delete()
        }

        report(90, "Encoding MP3 track...")
        val finalInstMp3 = convertWavToMp3(instFile, instMp3File)
        report(96, "Encoding vocals MP3...")
        val finalVocMp3 = convertWavToMp3(vocFile, vocMp3File)

        report(100, "Karaoke track ready!")
        return SeparationResult(
            instrumentalWav = instFile,
            vocalsWav = vocFile,
            instrumentalMp3 = finalInstMp3,
            vocalsMp3 = finalVocMp3,
            durationSec = (nSamples / decoded.sampleRate).coerceAtLeast(1)
        )
    }

    private fun processStreamingStft(
        rawFile: File,
        nSamples: Int,
        sampleRate: Int,
        strength: Float,
        instFile: File,
        vocFile: File,
        onStftProgress: (Int) -> Unit
    ) {
        val window = FloatArray(N_FFT) { i ->
            (0.5 * (1.0 - cos(2.0 * PI * i / (N_FFT - 1)))).toFloat()
        }

        val bandWeight = FloatArray(N_FFT / 2 + 1) { k ->
            val f = k.toFloat() * sampleRate.toFloat() / N_FFT.toFloat()
            val lowRamp = ((f - 130f) / 100f).coerceIn(0f, 1f)
            val highRamp = 1f - 0.60f * ((f - 8500f) / 3500f).coerceIn(0f, 1f)
            lowRamp * highRamp
        }

        val reverbBandWeight = FloatArray(N_FFT / 2 + 1) { k ->
            val f = k.toFloat() * sampleRate.toFloat() / N_FFT.toFloat()
            val low = ((f - 220f) / 130f).coerceIn(0f, 1f)
            val high = 1f - ((f - 3600f) / 900f).coerceIn(0f, 1f)
            low * high
        }

        val cosTable = FloatArray(N_FFT / 2) { k -> cos(2.0 * PI * k / N_FFT).toFloat() }
        val sinTable = FloatArray(N_FFT / 2) { k -> sin(2.0 * PI * k / N_FFT).toFloat() }
        val clampedStrength = strength.coerceIn(0f, 1f)

        val paddedLen = nSamples + 2 * PAD
        val nFrames = 1 + (paddedLen - N_FFT) / HOP

        val instRing = FloatArray(RING_SIZE)
        val instSideRing = FloatArray(RING_SIZE)
        val vocRing = FloatArray(RING_SIZE)
        val winRing = FloatArray(RING_SIZE)

        val rawMask = FloatArray(N_FFT / 2 + 1)
        val smoothedMask = FloatArray(N_FFT / 2 + 1)

        val mReal = FloatArray(N_FFT)
        val mImag = FloatArray(N_FFT)
        val sReal = FloatArray(N_FFT)
        val sImag = FloatArray(N_FFT)
        val vReal = FloatArray(N_FFT)
        val vImag = FloatArray(N_FFT)

        val midWin = FloatArray(N_FFT)
        val sideWin = FloatArray(N_FFT)
        val ioBuf = ByteArray(HOP * 4)

        var framesReadFromDisk = 0
        var firstSampleL = 0f
        var firstSampleR = 0f
        var lastSampleL = 0f
        var lastSampleR = 0f

        BufferedInputStream(FileInputStream(rawFile), 65536).use { rawIn ->
            fun readNextSamplePair(): Pair<Float, Float> {
                if (framesReadFromDisk >= nSamples) {
                    return lastSampleL to lastSampleR
                }
                val b0 = rawIn.read()
                val b1 = rawIn.read()
                val b2 = rawIn.read()
                val b3 = rawIn.read()
                if (b3 < 0) return lastSampleL to lastSampleR
                val lShort = ((b1 shl 8) or (b0 and 0xFF)).toShort()
                val rShort = ((b3 shl 8) or (b2 and 0xFF)).toShort()
                val l = lShort / 32768f
                val r = rShort / 32768f
                if (framesReadFromDisk == 0) {
                    firstSampleL = l
                    firstSampleR = r
                }
                lastSampleL = l
                lastSampleR = r
                framesReadFromDisk++
                return l to r
            }

            // Prime initial N_FFT window covering padded indices [0 .. N_FFT - 1]
            // Padded indices [0 .. PAD - 1] clamp to sample 0; [PAD .. N_FFT - 1] are samples [0 .. PAD - 1]
            val initialSamples = (N_FFT - PAD).coerceAtMost(nSamples)
            for (i in 0 until initialSamples) {
                val (l, r) = readNextSamplePair()
                val idx = PAD + i
                midWin[idx] = 0.5f * (l + r)
                sideWin[idx] = 0.5f * (l - r)
            }
            for (i in initialSamples until (N_FFT - PAD)) {
                val idx = PAD + i
                midWin[idx] = 0.5f * (lastSampleL + lastSampleR)
                sideWin[idx] = 0.5f * (lastSampleL - lastSampleR)
            }
            val firstMid = 0.5f * (firstSampleL + firstSampleR)
            val firstSide = 0.5f * (firstSampleL - firstSampleR)
            for (i in 0 until PAD) {
                midWin[i] = firstMid
                sideWin[i] = firstSide
            }

            val instOut = BufferedOutputStream(FileOutputStream(instFile), 65536)
            val vocOut = BufferedOutputStream(FileOutputStream(vocFile), 65536)
            val outChunkInst = ByteBuffer.allocate(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)
            val outChunkVoc = ByteBuffer.allocate(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)

            val placeholderHeader = ByteArray(44)
            instOut.write(placeholderHeader)
            vocOut.write(placeholderHeader)

            var writtenSamples = 0
            var nextFlushP = PAD

            fun flushRange(endExclusive: Int) {
                val limit = endExclusive.coerceAtMost(PAD + nSamples)
                while (nextFlushP < limit) {
                    val slot = nextFlushP and RING_MASK
                    val norm = if (winRing[slot] > 1e-8f) winRing[slot] else 1f
                    val iMid = instRing[slot] / norm
                    val vMid = vocRing[slot] / norm
                    val sVal = instSideRing[slot] / norm

                    instRing[slot] = 0f
                    instSideRing[slot] = 0f
                    vocRing[slot] = 0f
                    winRing[slot] = 0f

                    val il = ((iMid + sVal).coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                    val ir = ((iMid - sVal).coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                    val vm = (vMid.coerceIn(-1f, 1f) * 32767f).toInt().toShort()

                    outChunkInst.putShort(il)
                    outChunkInst.putShort(ir)
                    outChunkVoc.putShort(vm)
                    outChunkVoc.putShort(vm)

                    if (!outChunkInst.hasRemaining()) {
                        instOut.write(outChunkInst.array(), 0, outChunkInst.position())
                        vocOut.write(outChunkVoc.array(), 0, outChunkVoc.position())
                        outChunkInst.clear()
                        outChunkVoc.clear()
                    }
                    writtenSamples++
                    nextFlushP++
                }
            }

            try {
                for (frameIdx in 0 until nFrames) {
                    val start = frameIdx * HOP

                    if (frameIdx > 0) {
                        System.arraycopy(midWin, HOP, midWin, 0, N_FFT - HOP)
                        System.arraycopy(sideWin, HOP, sideWin, 0, N_FFT - HOP)
                        for (i in 0 until HOP) {
                            val (l, r) = readNextSamplePair()
                            val dst = N_FFT - HOP + i
                            midWin[dst] = 0.5f * (l + r)
                            sideWin[dst] = 0.5f * (l - r)
                        }
                    }

                    for (i in 0 until N_FFT) {
                        val w = window[i]
                        mReal[i] = midWin[i] * w
                        mImag[i] = 0f
                        sReal[i] = sideWin[i] * w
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
                        val rho = (magM2 - magS2) / (magM2 + magS2 + 1e-10f)
                        val t = ((rho - 0.02f) / 0.40f).coerceIn(0f, 1f)
                        rawMask[k] = t * t * (3f - 2f * t)
                    }

                    val reverbDuckScale = if (clampedStrength > 0.65f) {
                        0.38f * ((clampedStrength - 0.65f) / 0.35f)
                    } else {
                        0f
                    }

                    for (k in 0..N_FFT / 2) {
                        val prev = if (k > 0) rawMask[k - 1] else rawMask[k]
                        val next = if (k < N_FFT / 2) rawMask[k + 1] else rawMask[k]
                        val freqSmoothed = 0.25f * prev + 0.50f * rawMask[k] + 0.25f * next
                        val mask = 0.60f * freqSmoothed + 0.40f * smoothedMask[k]
                        smoothedMask[k] = mask

                        val midGain = (1f - clampedStrength * bandWeight[k] * mask).coerceIn(0f, 1f)
                        val vocGain = 1f - midGain
                        val sideGain = if (mask > 0.35f && reverbDuckScale > 0f) {
                            (1f - reverbDuckScale * reverbBandWeight[k] * mask).coerceIn(0.45f, 1f)
                        } else {
                            1f
                        }

                        val mr = mReal[k]
                        val mi = mImag[k]
                        vReal[k] = mr * vocGain
                        vImag[k] = mi * vocGain
                        mReal[k] = mr * midGain
                        mImag[k] = mi * midGain
                        sReal[k] *= sideGain
                        sImag[k] *= sideGain

                        if (k in 1 until N_FFT / 2) {
                            val mirror = N_FFT - k
                            vReal[mirror] = mReal[mirror] * vocGain
                            vImag[mirror] = mImag[mirror] * vocGain
                            mReal[mirror] *= midGain
                            mImag[mirror] *= midGain
                            sReal[mirror] *= sideGain
                            sImag[mirror] *= sideGain
                        }
                    }

                    fft(mReal, mImag, inverse = true, cosTable = cosTable, sinTable = sinTable)
                    fft(sReal, sImag, inverse = true, cosTable = cosTable, sinTable = sinTable)
                    fft(vReal, vImag, inverse = true, cosTable = cosTable, sinTable = sinTable)

                    for (i in 0 until N_FFT) {
                        val w = window[i]
                        val slot = (start + i) and RING_MASK
                        instRing[slot] += mReal[i] * w
                        instSideRing[slot] += sReal[i] * w
                        vocRing[slot] += vReal[i] * w
                        winRing[slot] += w * w
                    }

                    flushRange((frameIdx + 1) * HOP)

                    if (frameIdx % 25 == 0) {
                        onStftProgress(((frameIdx.toFloat() / nFrames) * 100f).toInt())
                    }
                }

                flushRange(PAD + nSamples)

                if (outChunkInst.position() > 0) {
                    instOut.write(outChunkInst.array(), 0, outChunkInst.position())
                    vocOut.write(outChunkVoc.array(), 0, outChunkVoc.position())
                }
            } finally {
                instOut.close()
                vocOut.close()
            }

            patchWavHeader(instFile, writtenSamples, sampleRate)
            patchWavHeader(vocFile, writtenSamples, sampleRate)
        }
    }

    private fun patchWavHeader(file: File, numSamples: Int, sampleRate: Int) {
        val dataSize = numSamples * 4
        val byteRate = sampleRate * 4
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(36 + dataSize)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16)
        header.putShort(1)
        header.putShort(2)
        header.putInt(sampleRate)
        header.putInt(byteRate)
        header.putShort(4)
        header.putShort(16)
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(dataSize)

        RandomAccessFile(file, "rw").use { raf ->
            raf.seek(0)
            raf.write(header.array())
        }
    }

    fun convertWavToMp3Public(wavFile: File, mp3File: File): File? = convertWavToMp3(wavFile, mp3File)

    fun decodeUriToRawStereoFilePublic(
        context: Context,
        uri: Uri,
        rawOutFile: File,
        onDecodeProgress: (Int) -> Unit
    ): DecodedFileInfo = decodeUriToRawStereoFile(context, uri, rawOutFile, onDecodeProgress)

    private fun convertWavToMp3(wavFile: File, mp3File: File): File? {
        return try {
            if (mp3File.exists()) mp3File.delete()
            val args = arrayOf(
                "-b", "256",
                "-q", "2",
                "--silent",
                wavFile.absolutePath,
                mp3File.absolutePath
            )
            de.sciss.jump3r.Main().run(args)
            if (mp3File.exists() && mp3File.length() > 0L) mp3File else null
        } catch (_: Throwable) {
            null
        }
    }

    fun saveAudioToDownloads(
        context: Context,
        sourceFile: File,
        displayName: String,
        mimeType: String
    ): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, displayName)
                put(MediaStore.Downloads.MIME_TYPE, mimeType)
                put(
                    MediaStore.Downloads.RELATIVE_PATH,
                    "${Environment.DIRECTORY_DOWNLOADS}/Sangitam"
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
            return "Downloads/Sangitam/$displayName"
        } else {
            @Suppress("DEPRECATION")
            val downloadsDir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
                "Sangitam"
            )
            downloadsDir.mkdirs()
            val dest = File(downloadsDir, displayName)
            sourceFile.copyTo(dest, overwrite = true)
            return dest.absolutePath
        }
    }

    private fun decodeUriToRawStereoFile(
        context: Context,
        uri: Uri,
        rawOutFile: File,
        onDecodeProgress: (Int) -> Unit
    ): DecodedFileInfo {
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
        var pcmEncoding = if (format.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
            format.getInteger(MediaFormat.KEY_PCM_ENCODING)
        } else {
            AudioFormat.ENCODING_PCM_16BIT
        }
        val durationUs = if (format.containsKey(MediaFormat.KEY_DURATION)) {
            format.getLong(MediaFormat.KEY_DURATION)
        } else {
            0L
        }

        val codec = MediaCodec.createDecoderByType(mime)
        codec.configure(format, null, null, 0)
        codec.start()

        val bufferInfo = MediaCodec.BufferInfo()
        var totalFrames = 0
        var sawInputEOS = false
        var sawOutputEOS = false

        val writeBuf = ByteBuffer.allocate(65536).order(ByteOrder.LITTLE_ENDIAN)

        BufferedOutputStream(FileOutputStream(rawOutFile), 65536).use { rawOut ->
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
                            if (newFmt.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                                pcmEncoding = newFmt.getInteger(MediaFormat.KEY_PCM_ENCODING)
                            }
                        }
                        outIdx >= 0 -> {
                            val outBuf = codec.getOutputBuffer(outIdx)
                            if (outBuf != null && bufferInfo.size > 0) {
                                outBuf.position(bufferInfo.offset)
                                outBuf.limit(bufferInfo.offset + bufferInfo.size)

                                if (pcmEncoding == AudioFormat.ENCODING_PCM_FLOAT) {
                                    val floatBuf = outBuf.order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                                    val frames = floatBuf.remaining() / channelCount
                                    for (f in 0 until frames) {
                                        val l = (floatBuf.get().coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                                        val r = if (channelCount >= 2) {
                                            val rv = (floatBuf.get().coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                                            for (c in 2 until channelCount) floatBuf.get()
                                            rv
                                        } else {
                                            l
                                        }
                                        if (writeBuf.remaining() < 4) {
                                            rawOut.write(writeBuf.array(), 0, writeBuf.position())
                                            writeBuf.clear()
                                        }
                                        writeBuf.putShort(l)
                                        writeBuf.putShort(r)
                                        totalFrames++
                                    }
                                } else {
                                    val shortBuf = outBuf.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                                    val frames = shortBuf.remaining() / channelCount
                                    for (f in 0 until frames) {
                                        val l = shortBuf.get()
                                        val r = if (channelCount >= 2) {
                                            val rv = shortBuf.get()
                                            for (c in 2 until channelCount) shortBuf.get()
                                            rv
                                        } else {
                                            l
                                        }
                                        if (writeBuf.remaining() < 4) {
                                            rawOut.write(writeBuf.array(), 0, writeBuf.position())
                                            writeBuf.clear()
                                        }
                                        writeBuf.putShort(l)
                                        writeBuf.putShort(r)
                                        totalFrames++
                                    }
                                }
                            }
                            codec.releaseOutputBuffer(outIdx, false)
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                sawOutputEOS = true
                            }
                        }
                    }
                }
                if (writeBuf.position() > 0) {
                    rawOut.write(writeBuf.array(), 0, writeBuf.position())
                }
            } finally {
                codec.stop()
                codec.release()
                extractor.release()
            }
        }

        return DecodedFileInfo(
            rawFile = rawOutFile,
            sampleRate = sampleRate,
            totalFrames = totalFrames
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
}
