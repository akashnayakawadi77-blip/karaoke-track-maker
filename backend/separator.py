"""Audio vocal separation engine for Karaoke Track Maker.

Supports two separation modes:
1. AI Studio Mode (Demucs `htdemucs`): Neural source separation for studio-grade
   vocal removal (requires `demucs` + `torch`).
2. Fast DSP Mode: Pure-NumPy STFT mid/side spectral masking that works out of
   the box with zero extra ML dependencies.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

import imageio_ffmpeg
import numpy as np


SAMPLE_RATE = 44100


def get_ffmpeg_exe() -> str:
    """Return the bundled ffmpeg executable path and ensure its folder is on PATH."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_dir = str(Path(ffmpeg_exe).parent)
    if ffmpeg_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    return ffmpeg_exe


def is_demucs_available() -> bool:
    """Check whether the `demucs` package is installed in the current Python env."""
    return importlib.util.find_spec("demucs") is not None


def decode_audio_to_stereo_f32(input_path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio/video file to stereo float32 PCM of shape (N, 2) using ffmpeg."""
    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"Failed to decode audio with ffmpeg: {err}")

    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    n_frames = len(audio) // 2
    return audio[: n_frames * 2].reshape(n_frames, 2).copy()


def encode_stereo_f32(
    audio: np.ndarray,
    output_path: Path,
    sample_rate: int = SAMPLE_RATE,
    bitrate: str = "320k",
) -> None:
    """Encode stereo float32 PCM of shape (N, 2) to WAV or MP3 using ffmpeg."""
    ffmpeg_exe = get_ffmpeg_exe()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0).astype(np.float32)

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-i",
        "pipe:0",
    ]
    if output_path.suffix.lower() == ".mp3":
        cmd.extend(["-codec:a", "libmp3lame", "-b:a", bitrate])
    else:
        cmd.extend(["-codec:a", "pcm_s16le"])
    cmd.append(str(output_path))

    proc = subprocess.run(
        cmd,
        input=clipped.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"Failed to encode audio to {output_path.name}: {err}")


def _stft(signal: np.ndarray, n_fft: int = 4096, hop: int = 1024) -> np.ndarray:
    """Compute 1D real STFT returning complex array of shape (frames, bins)."""
    window = np.hanning(n_fft).astype(np.float32)
    pad = n_fft // 2
    padded = np.pad(signal, (pad, pad), mode="reflect")
    n_frames = 1 + (len(padded) - n_fft) // hop
    strides = (padded.strides[0] * hop, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, n_fft), strides=strides
    )
    return np.fft.rfft(frames * window, axis=1)


def _istft(stft_matrix: np.ndarray, length: int, n_fft: int = 4096, hop: int = 1024) -> np.ndarray:
    """Reconstruct 1D signal from STFT using overlap-add."""
    window = np.hanning(n_fft).astype(np.float32)
    n_frames = stft_matrix.shape[0]
    pad = n_fft // 2
    out_len = n_fft + (n_frames - 1) * hop
    output = np.zeros(out_len, dtype=np.float32)
    win_sum = np.zeros(out_len, dtype=np.float32)

    frames = np.fft.irfft(stft_matrix, n=n_fft, axis=1).astype(np.float32)
    win_sq = window * window
    for i in range(n_frames):
        start = i * hop
        output[start : start + n_fft] += frames[i] * window
        win_sum[start : start + n_fft] += win_sq

    nonzero = win_sum > 1e-8
    output[nonzero] /= win_sum[nonzero]
    return output[pad : pad + length]


def separate_fast_dsp(
    input_path: Path,
    instrumental_out: Path,
    vocals_out: Path,
    strength: float = 0.9,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict:
    """Separate vocals using frequency-selective STFT mid/side masking.

    Preserves sub-bass (<160 Hz) and high-frequency air (>9 kHz) while
    attenuating center-panned vocal energy in the 160 Hz - 9 kHz range.
    """
    if progress_cb:
        progress_cb(10, "Decoding audio...")
    stereo = decode_audio_to_stereo_f32(input_path, SAMPLE_RATE)
    n_samples = stereo.shape[0]

    if progress_cb:
        progress_cb(30, "Analyzing stereo spectrum...")
    left = stereo[:, 0]
    right = stereo[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    n_fft = 4096
    hop = 1024
    M = _stft(mid, n_fft=n_fft, hop=hop)
    S = _stft(side, n_fft=n_fft, hop=hop)

    if progress_cb:
        progress_cb(55, "Removing center vocals & preserving bass/instruments...")

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SAMPLE_RATE)
    # Smooth band weight: 0 below 140 Hz (keep bass/kick), ramps to 1 by 260 Hz,
    # stays 1 up to 7500 Hz, ramps down to 0.25 above 10000 Hz (keep hi-hats).
    low_ramp = np.clip((freqs - 140.0) / 120.0, 0.0, 1.0)
    high_ramp = 1.0 - 0.75 * np.clip((freqs - 7500.0) / 2500.0, 0.0, 1.0)
    band_weight = (low_ramp * high_ramp).astype(np.float32)[None, :]

    mag_m2 = np.abs(M) ** 2
    mag_s2 = np.abs(S) ** 2
    center_ratio = mag_m2 / (mag_m2 + mag_s2 + 1e-10)

    # Soft mask: strong attenuation where energy is heavily center-panned in vocal band
    strength = float(np.clip(strength, 0.0, 1.0))
    vocal_prob = np.clip((center_ratio - 0.45) / 0.55, 0.0, 1.0)
    mid_gain = 1.0 - strength * band_weight * (vocal_prob ** 1.2)

    M_inst = M * mid_gain
    M_voc = M - M_inst

    if progress_cb:
        progress_cb(75, "Reconstructing instrumental & vocal stems...")

    inst_mid = _istft(M_inst, n_samples, n_fft=n_fft, hop=hop)
    voc_mid = _istft(M_voc, n_samples, n_fft=n_fft, hop=hop)

    inst_stereo = np.stack([inst_mid + side, inst_mid - side], axis=1)
    voc_stereo = np.stack([voc_mid, voc_mid], axis=1)

    if progress_cb:
        progress_cb(90, "Encoding output tracks...")
    encode_stereo_f32(inst_stereo, instrumental_out, SAMPLE_RATE)
    encode_stereo_f32(voc_stereo, vocals_out, SAMPLE_RATE)

    if progress_cb:
        progress_cb(100, "Done!")
    return {
        "engine": "fast_dsp",
        "duration_sec": round(n_samples / SAMPLE_RATE, 2),
    }


def separate_demucs(
    input_path: Path,
    instrumental_out: Path,
    vocals_out: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict:
    """Separate vocals using Meta's Demucs (`htdemucs`) two-stems mode."""
    import sys

    if not is_demucs_available():
        raise RuntimeError(
            "AI Studio engine (demucs) is not installed. Use Fast DSP mode or run Install_AI_Engine.bat."
        )

    get_ffmpeg_exe()  # Ensure ffmpeg is on PATH
    if progress_cb:
        progress_cb(10, "Preparing audio for AI Studio (Demucs)...")

    with tempfile.TemporaryDirectory(prefix="karaoke_demucs_") as tmpdir:
        tmp_path = Path(tmpdir)
        wav_input = tmp_path / "input.wav"
        stereo = decode_audio_to_stereo_f32(input_path, SAMPLE_RATE)
        duration_sec = round(stereo.shape[0] / SAMPLE_RATE, 2)
        encode_stereo_f32(stereo, wav_input, SAMPLE_RATE)

        out_dir = tmp_path / "demucs_out"
        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems=vocals",
            "-n",
            "htdemucs",
            "-o",
            str(out_dir),
            str(wav_input),
        ]

        if progress_cb:
            progress_cb(25, "Running AI vocal separation (this may take 20-60s on CPU)...")

        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Demucs failed:\n{proc.stdout[-800:]}")

        stem_dir = out_dir / "htdemucs" / "input"
        no_vocals_wav = stem_dir / "no_vocals.wav"
        vocals_wav = stem_dir / "vocals.wav"
        if not no_vocals_wav.exists() or not vocals_wav.exists():
            raise RuntimeError("Demucs finished but expected stem files were not found.")

        if progress_cb:
            progress_cb(88, "Encoding final karaoke & vocal tracks...")

        if instrumental_out.suffix.lower() == ".wav":
            shutil.copy2(no_vocals_wav, instrumental_out)
        else:
            inst_audio = decode_audio_to_stereo_f32(no_vocals_wav, SAMPLE_RATE)
            encode_stereo_f32(inst_audio, instrumental_out, SAMPLE_RATE)

        if vocals_out.suffix.lower() == ".wav":
            shutil.copy2(vocals_wav, vocals_out)
        else:
            voc_audio = decode_audio_to_stereo_f32(vocals_wav, SAMPLE_RATE)
            encode_stereo_f32(voc_audio, vocals_out, SAMPLE_RATE)

    if progress_cb:
        progress_cb(100, "Done!")
    return {
        "engine": "demucs_htdemucs",
        "duration_sec": duration_sec,
    }
