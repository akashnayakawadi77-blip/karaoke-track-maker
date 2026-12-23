package com.karaoketrackmaker.app

import android.content.Intent
import android.media.MediaPlayer
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AudioFile
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.MicOff
import androidx.compose.material.icons.filled.MusicNote
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import com.karaoketrackmaker.app.audio.MdxNetSeparator
import com.karaoketrackmaker.app.audio.SeparationResult
import com.karaoketrackmaker.app.audio.VocalSeparator
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private val BgDark = Color(0xFF0B0D14)
private val CardDark = Color(0xFF141824)
private val CardElevated = Color(0xFF1B2030)
private val AccentPurple = Color(0xFF7C5CFF)
private val AccentGreen = Color(0xFF10B981)
private val TextPrimary = Color(0xFFF3F5F9)
private val TextMuted = Color(0xFF98A2B3)
private val BorderColor = Color(0xFF283046)

enum class StemTab(val label: String) {
    INSTRUMENTAL("Instrumental"),
    ORIGINAL("Original"),
    VOCALS("Vocals Only")
}

enum class OutputFormat(val label: String, val mimeType: String) {
    MP3("MP3", "audio/mpeg"),
    WAV("WAV", "audio/wav")
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = AccentPurple,
                    background = BgDark,
                    surface = CardDark,
                    onBackground = TextPrimary,
                    onSurface = TextPrimary
                )
            ) {
                KaraokeAppScreen()
            }
        }
    }
}

@Composable
fun KaraokeAppScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var selectedUri by remember { mutableStateOf<Uri?>(null) }
    var selectedName by remember { mutableStateOf<String?>(null) }
    var useAiMode by remember { mutableStateOf(true) }
    var aiModelReady by remember { mutableStateOf(MdxNetSeparator.isModelDownloaded(context)) }
    var strength by remember { mutableFloatStateOf(0.96f) }

    var isProcessing by remember { mutableStateOf(false) }
    var progressPct by remember { mutableIntStateOf(0) }
    var progressMsg by remember { mutableStateOf("") }
    var errorMsg by remember { mutableStateOf<String?>(null) }
    var savedBanner by remember { mutableStateOf<String?>(null) }

    var result by remember { mutableStateOf<SeparationResult?>(null) }
    var activeTab by remember { mutableStateOf(StemTab.INSTRUMENTAL) }
    var selectedFormat by remember { mutableStateOf(OutputFormat.MP3) }

    var isPlaying by remember { mutableStateOf(false) }
    var currentPosMs by remember { mutableIntStateOf(0) }
    var totalDurationMs by remember { mutableIntStateOf(1) }

    val mediaPlayer = remember { MediaPlayer() }

    fun resolveStemFile(tab: StemTab, res: SeparationResult, fmt: OutputFormat): File {
        val targetTab = if (tab == StemTab.ORIGINAL) StemTab.INSTRUMENTAL else tab
        return when (targetTab) {
            StemTab.INSTRUMENTAL -> if (fmt == OutputFormat.MP3 && res.instrumentalMp3 != null) res.instrumentalMp3 else res.instrumentalWav
            StemTab.VOCALS -> if (fmt == OutputFormat.MP3 && res.vocalsMp3 != null) res.vocalsMp3 else res.vocalsWav
            StemTab.ORIGINAL -> res.instrumentalWav
        }
    }

    fun loadStemIntoPlayer(
        tab: StemTab,
        res: SeparationResult,
        fmt: OutputFormat,
        srcUri: Uri?,
        seekToMs: Int,
        autoPlay: Boolean
    ) {
        try {
            mediaPlayer.reset()
            when (tab) {
                StemTab.INSTRUMENTAL, StemTab.VOCALS -> {
                    val file = resolveStemFile(tab, res, fmt)
                    mediaPlayer.setDataSource(file.absolutePath)
                }
                StemTab.ORIGINAL -> {
                    if (srcUri != null) {
                        mediaPlayer.setDataSource(context, srcUri)
                    } else {
                        return
                    }
                }
            }
            mediaPlayer.prepare()
            totalDurationMs = mediaPlayer.duration.coerceAtLeast(1)
            val safeSeek = seekToMs.coerceIn(0, totalDurationMs)
            mediaPlayer.seekTo(safeSeek)
            currentPosMs = safeSeek
            if (autoPlay) {
                mediaPlayer.start()
                isPlaying = true
            } else {
                isPlaying = false
            }
            mediaPlayer.setOnCompletionListener {
                isPlaying = false
                currentPosMs = 0
            }
        } catch (e: Exception) {
            errorMsg = "Playback error: ${e.message}"
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            try {
                mediaPlayer.release()
            } catch (_: Exception) {
            }
        }
    }

    LaunchedEffect(isPlaying) {
        while (isPlaying) {
            try {
                if (mediaPlayer.isPlaying) {
                    currentPosMs = mediaPlayer.currentPosition
                }
            } catch (_: Exception) {
            }
            delay(250)
        }
    }

    val pickAudioLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            selectedUri = uri
            selectedName = queryDisplayName(context, uri) ?: "Selected Audio"
            errorMsg = null
            savedBanner = null
            result = null
            isPlaying = false
            try {
                mediaPlayer.reset()
            } catch (_: Exception) {
            }
        }
    }

    Scaffold(
        containerColor = BgDark
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            // Header
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Image(
                    painter = painterResource(id = R.drawable.sangitam_logo),
                    contentDescription = "Sangitam Logo",
                    modifier = Modifier
                        .size(48.dp)
                        .clip(RoundedCornerShape(12.dp))
                )
                Column {
                    Text(
                        text = "Sangitam",
                        fontSize = 22.sp,
                        fontWeight = FontWeight.Bold,
                        color = TextPrimary
                    )
                    Text(
                        text = "Offline karaoke & vocal remover",
                        fontSize = 13.sp,
                        color = TextMuted
                    )
                }
            }

            // Input Card
            Card(
                colors = CardDefaults.cardColors(containerColor = CardDark),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .border(1.dp, BorderColor, RoundedCornerShape(16.dp))
            ) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .background(CardElevated)
                            .border(1.dp, BorderColor, RoundedCornerShape(12.dp))
                            .clickable(enabled = !isProcessing) {
                                pickAudioLauncher.launch(arrayOf("audio/*"))
                            }
                            .padding(20.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Default.AudioFile,
                                contentDescription = null,
                                tint = AccentPurple,
                                modifier = Modifier.size(34.dp)
                            )
                            Text(
                                text = selectedName ?: "Tap to choose a song from your phone",
                                fontWeight = FontWeight.SemiBold,
                                color = TextPrimary,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Text(
                                text = "Supports MP3, M4A, WAV, AAC, FLAC, OGG",
                                fontSize = 12.sp,
                                color = TextMuted
                            )
                        }
                    }

                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(
                            text = "Separation Engine",
                            fontSize = 13.sp,
                            color = TextMuted
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            FilterChip(
                                selected = useAiMode,
                                enabled = !isProcessing,
                                onClick = { useAiMode = true },
                                label = { Text("AI Studio (Best)", fontSize = 12.sp) },
                                colors = FilterChipDefaults.filterChipColors(
                                    selectedContainerColor = AccentPurple.copy(alpha = 0.25f),
                                    selectedLabelColor = TextPrimary
                                )
                            )
                            FilterChip(
                                selected = !useAiMode,
                                enabled = !isProcessing,
                                onClick = { useAiMode = false },
                                label = { Text("Fast DSP", fontSize = 12.sp) },
                                colors = FilterChipDefaults.filterChipColors(
                                    selectedContainerColor = AccentPurple.copy(alpha = 0.25f),
                                    selectedLabelColor = TextPrimary
                                )
                            )
                        }
                        if (useAiMode) {
                            Text(
                                text = if (aiModelReady) {
                                    "AI Neural Model ready (100% offline)"
                                } else {
                                    "First run downloads 64 MB AI model once (saved offline)"
                                },
                                fontSize = 12.sp,
                                color = if (aiModelReady) Color(0xFF6EE7B7) else TextMuted
                            )
                        }
                    }

                    if (!useAiMode) Column {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = "Vocal Cut Strength",
                                fontSize = 13.sp,
                                color = TextMuted
                            )
                            Text(
                                text = "${(strength * 100).toInt()}%",
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = TextPrimary
                            )
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            listOf(
                                "Gentle" to 0.78f,
                                "Karaoke Pro" to 0.96f,
                                "Ultra Cut" to 1.0f
                            ).forEach { (presetName, presetVal) ->
                                val isSelected = kotlin.math.abs(strength - presetVal) < 0.015f
                                FilterChip(
                                    selected = isSelected,
                                    enabled = !isProcessing,
                                    onClick = { strength = presetVal },
                                    label = { Text(presetName, fontSize = 12.sp) },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = AccentPurple.copy(alpha = 0.25f),
                                        selectedLabelColor = TextPrimary
                                    )
                                )
                            }
                        }
                        Slider(
                            value = strength,
                            onValueChange = { strength = it },
                            valueRange = 0.5f..1.0f,
                            enabled = !isProcessing,
                            colors = SliderDefaults.colors(
                                thumbColor = AccentPurple,
                                activeTrackColor = AccentPurple
                            )
                        )
                    }

                    Button(
                        onClick = {
                            val uri = selectedUri ?: return@Button
                            isProcessing = true
                            errorMsg = null
                            savedBanner = null
                            progressPct = 0
                            progressMsg = "Starting..."
                            scope.launch {
                                try {
                                    val baseName = (selectedName ?: "song").substringBeforeLast('.')
                                    val outDir = File(context.cacheDir, "karaoke_output")
                                    val sepResult = withContext(Dispatchers.Default) {
                                        if (useAiMode) {
                                            MdxNetSeparator.separateWithAi(
                                                context = context,
                                                sourceUri = uri,
                                                baseName = baseName,
                                                outputDir = outDir
                                            ) { pct, msg ->
                                                scope.launch(Dispatchers.Main) {
                                                    progressPct = pct
                                                    progressMsg = msg
                                                }
                                            }
                                        } else {
                                            VocalSeparator.separate(
                                                context = context,
                                                sourceUri = uri,
                                                baseName = baseName,
                                                strength = strength,
                                                outputDir = outDir
                                            ) { pct, msg ->
                                                scope.launch(Dispatchers.Main) {
                                                    progressPct = pct
                                                    progressMsg = msg
                                                }
                                            }
                                        }
                                    }
                                    aiModelReady = MdxNetSeparator.isModelDownloaded(context)
                                    result = sepResult
                                    activeTab = StemTab.INSTRUMENTAL
                                    selectedFormat = if (sepResult.instrumentalMp3 != null) OutputFormat.MP3 else OutputFormat.WAV
                                    loadStemIntoPlayer(StemTab.INSTRUMENTAL, sepResult, selectedFormat, uri, 0, autoPlay = false)
                                } catch (t: Throwable) {
                                    errorMsg = t.message ?: t::class.java.simpleName
                                } finally {
                                    isProcessing = false
                                }
                            }
                        },
                        enabled = selectedUri != null && !isProcessing,
                        colors = ButtonDefaults.buttonColors(containerColor = AccentPurple),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(50.dp)
                    ) {
                        Icon(Icons.Default.MusicNote, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = if (isProcessing) "Processing..." else "Make Karaoke Track",
                            fontWeight = FontWeight.SemiBold,
                            fontSize = 15.sp
                        )
                    }

                    if (isProcessing) {
                        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            LinearProgressIndicator(
                                progress = { progressPct / 100f },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(8.dp)
                                    .clip(RoundedCornerShape(4.dp)),
                                color = AccentPurple,
                                trackColor = CardElevated
                            )
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(progressMsg, fontSize = 12.sp, color = TextMuted)
                                Text("$progressPct%", fontSize = 12.sp, color = TextMuted)
                            }
                        }
                    }

                    if (errorMsg != null) {
                        Text(
                            text = errorMsg!!,
                            color = Color(0xFFFCA5A5),
                            fontSize = 13.sp
                        )
                    }
                }
            }

            // Results & Player Card
            val res = result
            if (res != null) {
                Card(
                    colors = CardDefaults.cardColors(containerColor = CardDark),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .border(1.dp, BorderColor, RoundedCornerShape(16.dp))
                ) {
                    Column(
                        modifier = Modifier.padding(18.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "Preview & Save",
                                fontWeight = FontWeight.Bold,
                                fontSize = 16.sp,
                                color = TextPrimary
                            )
                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                OutputFormat.entries.forEach { fmt ->
                                    val available = fmt == OutputFormat.WAV || res.instrumentalMp3 != null
                                    FilterChip(
                                        selected = selectedFormat == fmt,
                                        enabled = available,
                                        onClick = {
                                            if (selectedFormat != fmt && available) {
                                                val wasPlaying = isPlaying
                                                val pos = currentPosMs
                                                selectedFormat = fmt
                                                if (activeTab != StemTab.ORIGINAL) {
                                                    loadStemIntoPlayer(activeTab, res, fmt, selectedUri, pos, wasPlaying)
                                                }
                                            }
                                        },
                                        label = { Text(fmt.label, fontSize = 12.sp) },
                                        colors = FilterChipDefaults.filterChipColors(
                                            selectedContainerColor = AccentGreen.copy(alpha = 0.25f),
                                            selectedLabelColor = TextPrimary
                                        )
                                    )
                                }
                            }
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            StemTab.entries.forEach { tab ->
                                FilterChip(
                                    selected = activeTab == tab,
                                    onClick = {
                                        if (activeTab != tab) {
                                            val wasPlaying = isPlaying
                                            val pos = currentPosMs
                                            activeTab = tab
                                            loadStemIntoPlayer(tab, res, selectedFormat, selectedUri, pos, wasPlaying)
                                        }
                                    },
                                    label = {
                                        Text(
                                            tab.label,
                                            fontSize = 12.sp,
                                            maxLines = 1
                                        )
                                    },
                                    colors = FilterChipDefaults.filterChipColors(
                                        selectedContainerColor = AccentPurple.copy(alpha = 0.25f),
                                        selectedLabelColor = TextPrimary
                                    )
                                )
                            }
                        }

                        // Player Controls
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(12.dp))
                                .background(CardElevated)
                                .padding(horizontal = 10.dp, vertical = 6.dp)
                        ) {
                            IconButton(
                                onClick = {
                                    if (isPlaying) {
                                        mediaPlayer.pause()
                                        isPlaying = false
                                    } else {
                                        mediaPlayer.start()
                                        isPlaying = true
                                    }
                                }
                            ) {
                                Icon(
                                    imageVector = if (isPlaying) Icons.Default.Pause else Icons.Default.PlayArrow,
                                    contentDescription = if (isPlaying) "Pause" else "Play",
                                    tint = Color.White
                                )
                            }
                            Slider(
                                value = currentPosMs.toFloat(),
                                onValueChange = { newVal ->
                                    currentPosMs = newVal.toInt()
                                    mediaPlayer.seekTo(currentPosMs)
                                },
                                valueRange = 0f..totalDurationMs.toFloat(),
                                modifier = Modifier.weight(1f),
                                colors = SliderDefaults.colors(
                                    thumbColor = AccentPurple,
                                    activeTrackColor = AccentPurple
                                )
                            )
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = "${formatMs(currentPosMs)} / ${formatMs(totalDurationMs)}",
                                fontSize = 12.sp,
                                color = TextMuted
                            )
                        }

                        // Save & Share buttons
                        val exportFile = resolveStemFile(activeTab, res, selectedFormat)
                        val exportMime = if (exportFile.extension.equals("mp3", ignoreCase = true)) {
                            OutputFormat.MP3.mimeType
                        } else {
                            OutputFormat.WAV.mimeType
                        }
                        val saveLabel = if (activeTab == StemTab.VOCALS) {
                            "Save Vocals (${selectedFormat.label})"
                        } else {
                            "Save Karaoke (${selectedFormat.label})"
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Button(
                                onClick = {
                                    scope.launch {
                                        try {
                                            val savedPath = withContext(Dispatchers.IO) {
                                                VocalSeparator.saveAudioToDownloads(
                                                    context,
                                                    exportFile,
                                                    exportFile.name,
                                                    exportMime
                                                )
                                            }
                                            savedBanner = "Saved to $savedPath"
                                        } catch (e: Exception) {
                                            errorMsg = "Save failed: ${e.message}"
                                        }
                                    }
                                },
                                colors = ButtonDefaults.buttonColors(containerColor = AccentGreen),
                                shape = RoundedCornerShape(10.dp),
                                modifier = Modifier.weight(1f)
                            ) {
                                Icon(Icons.Default.Download, contentDescription = null, tint = Color(0xFF042F2E))
                                Spacer(Modifier.width(6.dp))
                                Text(saveLabel, color = Color(0xFF042F2E), fontWeight = FontWeight.SemiBold, maxLines = 1)
                            }

                            OutlinedButton(
                                onClick = {
                                    val shareUri = FileProvider.getUriForFile(
                                        context,
                                        "${context.packageName}.fileprovider",
                                        exportFile
                                    )
                                    val intent = Intent(Intent.ACTION_SEND).apply {
                                        type = exportMime
                                        putExtra(Intent.EXTRA_STREAM, shareUri)
                                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                    }
                                    context.startActivity(Intent.createChooser(intent, "Share ${exportFile.name}"))
                                },
                                shape = RoundedCornerShape(10.dp)
                            ) {
                                Icon(Icons.Default.Share, contentDescription = null)
                                Spacer(Modifier.width(6.dp))
                                Text("Share")
                            }
                        }

                        if (savedBanner != null) {
                            Text(
                                text = savedBanner!!,
                                color = Color(0xFF6EE7B7),
                                fontSize = 13.sp,
                                fontWeight = FontWeight.Medium
                            )
                        }
                    }
                }
            }
        }
    }
}

private fun queryDisplayName(context: android.content.Context, uri: Uri): String? {
    context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
        val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
        if (nameIdx >= 0 && cursor.moveToFirst()) {
            return cursor.getString(nameIdx)
        }
    }
    return uri.lastPathSegment
}

private fun formatMs(ms: Int): String {
    val totalSec = (ms / 1000).coerceAtLeast(0)
    val min = totalSec / 60
    val sec = totalSec % 60
    return "%d:%02d".format(min, sec)
}
