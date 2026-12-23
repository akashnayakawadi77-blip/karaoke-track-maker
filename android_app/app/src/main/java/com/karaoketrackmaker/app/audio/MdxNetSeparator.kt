package com.karaoketrackmaker.app.audio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.net.Uri
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

object MdxNetSeparator {

    private const val MODEL_URL =
        "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_3.onnx"
    private const val MODEL_FILE_NAME = "UVR-MDX-NET-Inst_HQ_3.onnx"

    private const val N_FFT = 6144
    private const val HOP = 1024
    private const val DIM_F = 3072
    private const val DIM_T = 256
    private const val TRIM = N_FFT / 2 // 3072
    private const val CHUNK_SIZE = (DIM_T - 1) * HOP // 261,120
    private const val GEN_SIZE = CHUNK_SIZE - 2 * TRIM // 254,976
    private const val TARGET_SR = 44100

    fun isModelDownloaded(context: Context): Boolean {
        val modelFile = getModelFile(context)
        return modelFile.exists() && modelFile.length() > 50_000_000L
    }

    fun getModelFile(context: Context): File {
        val dir = File(context.filesDir, "models")
        dir.mkdirs()
        return File(dir, MODEL_FILE_NAME)
    }

    fun ensureModelDownloaded(
        context: Context,
        onProgress: (Int, String) -> Unit
    ): File {
        val modelFile = getModelFile(context)
        if (isModelDownloaded(context)) {
            return modelFile
        }

        val tmpFile = File(modelFile.parentFile, "$MODEL_FILE_NAME.tmp")
        if (tmpFile.exists()) tmpFile.delete()

        onProgress(1, "Downloading AI Vocal Model (0 / 64 MB)...")
        var currentUrl = MODEL_URL
        var conn: HttpURLConnection? = null
        for (redirect in 0 until 6) {
            val c = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 30_000
                readTimeout = 30_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "Sangitam-Android/1.1")
            }
            val code = c.responseCode
            if (code in 300..399) {
                val loc = c.getHeaderField("Location") ?: break
                c.disconnect()
                currentUrl = loc
            } else {
                conn = c
                break
            }
        }

        val activeConn = conn ?: throw IllegalStateException("Failed to connect to AI model server.")
        try {
            if (activeConn.responseCode !in 200..299) {
                throw IllegalStateException("Model download failed (HTTP ${activeConn.responseCode}).")
            }
            val totalBytes = activeConn.contentLengthLong.coerceAtLeast(64_000_000L)
            var downloaded = 0L
            var lastMb = -1L
            val buf = ByteArray(65536)

            BufferedInputStream(activeConn.inputStream, 65536).use { input ->
                BufferedOutputStream(FileOutputStream(tmpFile), 65536).use { output ->
                    while (true) {
                        val read = input.read(buf)
                        if (read < 0) break
                        output.write(buf, 0, read)
                        downloaded += read
                        val mb = downloaded / (1024L * 1024L)
                        if (mb != lastMb) {
                            lastMb = mb
                            val pct = ((downloaded * 18L) / totalBytes).toInt().coerceIn(1, 18)
                            val totalMb = totalBytes / (1024L * 1024L)
                            onProgress(pct, "Downloading AI Vocal Model ($mb / $totalMb MB)...")
                        }
                    }
                }
            }
            if (!tmpFile.renameTo(modelFile)) {
                tmpFile.copyTo(modelFile, overwrite = true)
                tmpFile.delete()
            }
        } catch (t: Throwable) {
            tmpFile.delete()
            throw t
        } finally {
            activeConn.disconnect()
        }

        return modelFile
    }

    fun separateWithAi(
        context: Context,
        sourceUri: Uri,
        baseName: String,
        outputDir: File,
        onProgress: (Int, String) -> Unit
    ): SeparationResult {
        outputDir.mkdirs()
        var lastPct = -1
        fun report(pct: Int, msg: String) {
            val clamped = pct.coerceIn(0, 100)
            if (clamped != lastPct) {
                lastPct = clamped
                onProgress(clamped, msg)
            }
        }

        val modelFile = ensureModelDownloaded(context, ::report)

        report(20, "Decoding audio...")
        val rawPcmFile = File(outputDir, "decoded_stereo_ai.pcm")
        val decoded = VocalSeparator.decodeUriToRawStereoFilePublic(context, sourceUri, rawPcmFile) { pct ->
            report(20 + (pct * 0.12f).toInt(), "Decoding audio...")
        }
        val nSamplesOrig = decoded.totalFrames
        if (nSamplesOrig <= 0) {
            rawPcmFile.delete()
            throw IllegalStateException("Could not decode audio samples from this file.")
        }

        val safeBase = baseName.replace(Regex("[^A-Za-z0-9._-]+"), "_").trim('_').ifEmpty { "song" }
        val instWav = File(outputDir, "${safeBase}_karaoke.wav")
        val vocWav = File(outputDir, "${safeBase}_vocals.wav")
        val instMp3 = File(outputDir, "${safeBase}_karaoke.mp3")
        val vocMp3 = File(outputDir, "${safeBase}_vocals.mp3")

        report(33, "Loading AI neural engine...")
        val ortEnv = OrtEnvironment.getEnvironment()
        val sessionOpts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
        }

        val window = FloatArray(N_FFT) { i ->
            (0.5 * (1.0 - cos(2.0 * PI * i / N_FFT.toDouble()))).toFloat()
        }
        val fftHelper = Fft6144()

        val paddedLen = CHUNK_SIZE + 2 * TRIM
        val stftLReal = FloatArray(N_FFT)
        val stftLImag = FloatArray(N_FFT)
        val stftRReal = FloatArray(N_FFT)
        val stftRImag = FloatArray(N_FFT)

        val outL = FloatArray(paddedLen)
        val outR = FloatArray(paddedLen)
        val winSum = FloatArray(paddedLen)

        val chunkL = FloatArray(CHUNK_SIZE)
        val chunkR = FloatArray(CHUNK_SIZE)
        val inputArray = FloatArray(4 * DIM_F * DIM_T)
        val shape = longArrayOf(1L, 4L, DIM_F.toLong(), DIM_T.toLong())

        val totalBytes = rawPcmFile.length()
        val totalPcmFrames = (totalBytes / 4L).toInt()
        val numChunks = ((totalPcmFrames + GEN_SIZE - 1) / GEN_SIZE).coerceAtLeast(1)

        ortEnv.createSession(modelFile.absolutePath, sessionOpts).use { session ->
            val inputName = session.inputNames.first()

            BufferedInputStream(FileInputStream(rawPcmFile), 65536).use { rawIn ->
                // Pre-load all PCM? No! Read sequentially chunk by chunk with overlap TRIM!
                // Each chunk needs [pos - TRIM .. pos - TRIM + CHUNK_SIZE - 1]
                // Since pos advances by GEN_SIZE = CHUNK_SIZE - 2*TRIM, the next chunk overlaps
                // the previous chunk by exactly 2 * TRIM = 6144 samples!
                val overlapL = FloatArray(2 * TRIM)
                val overlapR = FloatArray(2 * TRIM)
                var framesRead = 0

                fun readSamplePair(): Pair<Float, Float> {
                    if (framesRead >= totalPcmFrames) return 0f to 0f
                    val b0 = rawIn.read()
                    val b1 = rawIn.read()
                    val b2 = rawIn.read()
                    val b3 = rawIn.read()
                    if (b3 < 0) return 0f to 0f
                    framesRead++
                    val l = ((b1 shl 8) or (b0 and 0xFF)).toShort() / 32768f
                    val r = ((b3 shl 8) or (b2 and 0xFF)).toShort() / 32768f
                    return l to r
                }

                val instOut = BufferedOutputStream(FileOutputStream(instWav), 65536)
                val vocOut = BufferedOutputStream(FileOutputStream(vocWav), 65536)
                val wavBufInst = ByteBuffer.allocate(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)
                val wavBufVoc = ByteBuffer.allocate(4096 * 4).order(ByteOrder.LITTLE_ENDIAN)
                instOut.write(ByteArray(44))
                vocOut.write(ByteArray(44))

                var writtenSamples = 0

                try {
                    for (chunkIdx in 0 until numChunks) {
                        val pct = 35 + ((chunkIdx.toFloat() / numChunks) * 53f).toInt()
                        report(pct, "AI removing vocals (${chunkIdx + 1}/$numChunks)...")

                        if (chunkIdx == 0) {
                            for (i in 0 until TRIM) {
                                chunkL[i] = 0f
                                chunkR[i] = 0f
                            }
                            for (i in TRIM until CHUNK_SIZE) {
                                val (l, r) = readSamplePair()
                                chunkL[i] = l
                                chunkR[i] = r
                            }
                        } else {
                            System.arraycopy(overlapL, 0, chunkL, 0, 2 * TRIM)
                            System.arraycopy(overlapR, 0, chunkR, 0, 2 * TRIM)
                            for (i in 2 * TRIM until CHUNK_SIZE) {
                                val (l, r) = readSamplePair()
                                chunkL[i] = l
                                chunkR[i] = r
                            }
                        }

                        // Save last 2*TRIM samples for next chunk's overlap
                        System.arraycopy(chunkL, CHUNK_SIZE - 2 * TRIM, overlapL, 0, 2 * TRIM)
                        System.arraycopy(chunkR, CHUNK_SIZE - 2 * TRIM, overlapR, 0, 2 * TRIM)

                        // Compute STFT for 256 frames
                        val plane = DIM_F * DIM_T
                        for (t in 0 until DIM_T) {
                            val frameStart = t * HOP
                            for (i in 0 until N_FFT) {
                                val cIdx = frameStart + i - TRIM
                                val w = window[i]
                                if (cIdx in 0 until CHUNK_SIZE) {
                                    stftLReal[i] = chunkL[cIdx] * w
                                    stftRReal[i] = chunkR[cIdx] * w
                                } else {
                                    stftLReal[i] = 0f
                                    stftRReal[i] = 0f
                                }
                                stftLImag[i] = 0f
                                stftRImag[i] = 0f
                            }

                            fftHelper.fft(stftLReal, stftLImag, inverse = false)
                            fftHelper.fft(stftRReal, stftRImag, inverse = false)

                            for (f in 0 until DIM_F) {
                                val idx = f * DIM_T + t
                                inputArray[idx] = stftLReal[f]
                                inputArray[plane + idx] = stftLImag[f]
                                inputArray[2 * plane + idx] = stftRReal[f]
                                inputArray[3 * plane + idx] = stftRImag[f]
                            }
                        }

                        // Run ONNX inference
                        val tensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(inputArray), shape)
                        val outArray: FloatArray
                        tensor.use { t ->
                            session.run(mapOf(inputName to t)).use { results ->
                                val outTensor = results[0] as OnnxTensor
                                val fb = outTensor.floatBuffer
                                outArray = FloatArray(fb.remaining())
                                fb.get(outArray)
                            }
                        }

                        // Reconstruct via ISTFT
                        outL.fill(0f)
                        outR.fill(0f)
                        winSum.fill(0f)

                        for (t in 0 until DIM_T) {
                            val frameStart = t * HOP
                            stftLReal.fill(0f)
                            stftLImag.fill(0f)
                            stftRReal.fill(0f)
                            stftRImag.fill(0f)

                            for (f in 0 until DIM_F) {
                                val idx = f * DIM_T + t
                                val lr = outArray[idx]
                                val li = outArray[plane + idx]
                                val rr = outArray[2 * plane + idx]
                                val ri = outArray[3 * plane + idx]

                                stftLReal[f] = lr
                                stftLImag[f] = if (f == 0) 0f else li
                                stftRReal[f] = rr
                                stftRImag[f] = if (f == 0) 0f else ri

                                if (f > 0) {
                                    val mirror = N_FFT - f
                                    stftLReal[mirror] = lr
                                    stftLImag[mirror] = -li
                                    stftRReal[mirror] = rr
                                    stftRImag[mirror] = -ri
                                }
                            }

                            fftHelper.fft(stftLReal, stftLImag, inverse = true)
                            fftHelper.fft(stftRReal, stftRImag, inverse = true)

                            for (i in 0 until N_FFT) {
                                val w = window[i]
                                val pos = frameStart + i
                                outL[pos] += stftLReal[i] * w
                                outR[pos] += stftRReal[i] * w
                                winSum[pos] += w * w
                            }
                        }

                        // Write clean middle GEN_SIZE samples [TRIM .. CHUNK_SIZE - TRIM)
                        val remainingSamples = (totalPcmFrames - writtenSamples).coerceAtLeast(0)
                        val toWrite = GEN_SIZE.coerceAtMost(remainingSamples)
                        for (i in 0 until toWrite) {
                            val cIdx = TRIM + i
                            val pIdx = TRIM + cIdx
                            val norm = if (winSum[pIdx] > 1e-8f) winSum[pIdx] else 1f
                            val il = (outL[pIdx] / norm).coerceIn(-1f, 1f)
                            val ir = (outR[pIdx] / norm).coerceIn(-1f, 1f)
                            val vl = (chunkL[cIdx] - il).coerceIn(-1f, 1f)
                            val vr = (chunkR[cIdx] - ir).coerceIn(-1f, 1f)

                            wavBufInst.putShort((il * 32767f).toInt().toShort())
                            wavBufInst.putShort((ir * 32767f).toInt().toShort())
                            wavBufVoc.putShort((vl * 32767f).toInt().toShort())
                            wavBufVoc.putShort((vr * 32767f).toInt().toShort())

                            if (!wavBufInst.hasRemaining()) {
                                instOut.write(wavBufInst.array(), 0, wavBufInst.position())
                                vocOut.write(wavBufVoc.array(), 0, wavBufVoc.position())
                                wavBufInst.clear()
                                wavBufVoc.clear()
                            }
                            writtenSamples++
                        }
                    }

                    if (wavBufInst.position() > 0) {
                        instOut.write(wavBufInst.array(), 0, wavBufInst.position())
                        vocOut.write(wavBufVoc.array(), 0, wavBufVoc.position())
                    }
                } finally {
                    instOut.close()
                    vocOut.close()
                }

                patchWavHeader(instWav, writtenSamples, decoded.sampleRate)
                patchWavHeader(vocWav, writtenSamples, decoded.sampleRate)
            }
        }

        rawPcmFile.delete()

        report(90, "Encoding MP3 track...")
        val finalInstMp3 = VocalSeparator.convertWavToMp3Public(instWav, instMp3)
        report(96, "Encoding vocals MP3...")
        val finalVocMp3 = VocalSeparator.convertWavToMp3Public(vocWav, vocMp3)

        report(100, "Karaoke track ready!")
        return SeparationResult(
            instrumentalWav = instWav,
            vocalsWav = vocWav,
            instrumentalMp3 = finalInstMp3,
            vocalsMp3 = finalVocMp3,
            durationSec = (nSamplesOrig / decoded.sampleRate.coerceAtLeast(1)).coerceAtLeast(1)
        )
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
}

/**
 * Exact 6144-point mixed-radix FFT (6144 = 3 * 2048).
 */
private class Fft6144 {
    private val n = 6144
    private val n2 = 2048

    private val cos2048 = FloatArray(n2 / 2) { k -> cos(2.0 * PI * k / n2).toFloat() }
    private val sin2048 = FloatArray(n2 / 2) { k -> sin(2.0 * PI * k / n2).toFloat() }

    private val tw1Cos = FloatArray(n2) { k -> cos(2.0 * PI * k / n).toFloat() }
    private val tw1Sin = FloatArray(n2) { k -> sin(2.0 * PI * k / n).toFloat() }
    private val tw2Cos = FloatArray(n2) { k -> cos(4.0 * PI * k / n).toFloat() }
    private val tw2Sin = FloatArray(n2) { k -> sin(4.0 * PI * k / n).toFloat() }

    private val subR0 = FloatArray(n2)
    private val subI0 = FloatArray(n2)
    private val subR1 = FloatArray(n2)
    private val subI1 = FloatArray(n2)
    private val subR2 = FloatArray(n2)
    private val subI2 = FloatArray(n2)

    fun fft(real: FloatArray, imag: FloatArray, inverse: Boolean) {
        for (m in 0 until n2) {
            val base = 3 * m
            subR0[m] = real[base];     subI0[m] = imag[base]
            subR1[m] = real[base + 1]; subI1[m] = imag[base + 1]
            subR2[m] = real[base + 2]; subI2[m] = imag[base + 2]
        }

        fft2048(subR0, subI0, inverse)
        fft2048(subR1, subI1, inverse)
        fft2048(subR2, subI2, inverse)

        val w3Imag = if (inverse) 0.8660254f else -0.8660254f
        val sign = if (inverse) 1f else -1f

        for (k in 0 until n2) {
            val x0r = subR0[k]
            val x0i = subI0[k]

            val c1 = tw1Cos[k]
            val s1 = sign * tw1Sin[k]
            val x1r = subR1[k] * c1 - subI1[k] * s1
            val x1i = subR1[k] * s1 + subI1[k] * c1

            val c2 = tw2Cos[k]
            val s2 = sign * tw2Sin[k]
            val x2r = subR2[k] * c2 - subI2[k] * s2
            val x2i = subR2[k] * s2 + subI2[k] * c2

            val sum12r = x1r + x2r
            val sum12i = x1i + x2i
            val diff12r = x1r - x2r
            val diff12i = x1i - x2i

            real[k] = x0r + sum12r
            imag[k] = x0i + sum12i

            val halfR = x0r - 0.5f * sum12r
            val halfI = x0i - 0.5f * sum12i
            val rotR = -w3Imag * diff12i
            val rotI = w3Imag * diff12r

            real[k + n2] = halfR + rotR
            imag[k + n2] = halfI + rotI
            real[k + 2 * n2] = halfR - rotR
            imag[k + 2 * n2] = halfI - rotI
        }

        if (inverse) {
            val invN = 1f / n
            for (i in 0 until n) {
                real[i] *= invN
                imag[i] *= invN
            }
        }
    }

    private fun fft2048(real: FloatArray, imag: FloatArray, inverse: Boolean) {
        var j = 0
        for (i in 1 until n2) {
            var bit = n2 shr 1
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
        while (len <= n2) {
            val halfLen = len shr 1
            val step = n2 / len
            for (i in 0 until n2 step len) {
                var tableIdx = 0
                for (k in 0 until halfLen) {
                    val c = cos2048[tableIdx]
                    val s = if (inverse) sin2048[tableIdx] else -sin2048[tableIdx]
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
    }
}
