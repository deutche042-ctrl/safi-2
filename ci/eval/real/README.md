# Real-audio evaluation corpus

This directory holds **real** speech/music material for the quality gate. It is
evaluation data only; it is not shipped in the extension and is never fetched at
runtime.

## Sources and licences

- **Music and vocals**: *Software-Entwicklungskit — Everything is Free*
  (github.com/ichbinsoftware/everythingisfree), released under **CC0 1.0**.
  We use the original session stems (lead/background vocals, drums, bass,
  synths, effects) and build 12-second mixtures ourselves. This keeps the
  ground truth exact and avoids re-distributing any commercial master.
- **Quran**: Abdul Basit Murattal, Al-Baqarah 2:255, from everyayah.com
  (free Quran audio). A 12-second excerpt is used for speech-preservation tests.

## What each case contains

- `real_song_*` — a 12 s mixture of real vocals + real music at **-6 dB SNR**
  (music is twice as loud as the voice). Files: `mix.wav`, `speech.wav`,
  `music.wav`, `meta.json`.
- `real_music_*` — the real instrumental only (`mix.wav`, `music.wav`).
- `real_vocal_*` — the real vocal stem only (`mix.wav`, `speech.wav`).
- `real_quran` — real recitation only.
- `real_quran_music` — the same recitation over a loud real instrumental at
  -6 dB SNR.

All WAVs are 48 kHz, 16-bit, stereo. The corpus is deterministic: the files are
committed, so CI does not download anything and the metrics are reproducible.