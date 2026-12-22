# Karaoke Track Maker

Remove singer vocals from any song and keep the instrumental — available as both a **PC Web App** and an **Offline Android App**.

## Android App (Download APK)
Download the latest APK from [Releases](https://github.com/akashnayakawadi77-blip/karaoke-track-maker/releases/latest) and install it on Android 8.0+.

- **100% Offline**: Decodes MP3, M4A, WAV, AAC, FLAC, and OGG on-device using `MediaExtractor` + `MediaCodec`.
- **Vocal Removal**: Frequency-selective STFT mid/side spectral masking preserves bass and stereo instruments while attenuating center-panned vocals.
- **Preview & Save**: Switch between **Instrumental**, **Original**, and **Vocals Only**, then save to `Downloads/KaraokeTrackMaker/` or share.

## PC Web App
1. Double-click `Launch_Karaoke_Track_Maker.bat`.
2. Open `http://127.0.0.1:8088` in your browser.
3. Optional: run `Install_AI_Engine.bat` to enable AI Studio (`demucs`) separation.
