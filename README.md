# SheetSage2 for gufo

Music audio to an editable ABC score — melody, chords, beats, key and
structure — with the [SheetSage2](https://huggingface.co/m-a-p/SheetSage2)
model: a MERT-v2-FullSong encoder with a LoRA notation decoder head, served
by [gufo](https://github.com/gufo-org/gufo) as a source extension.

This is the transcription direction of the YuE2 flow: gufo's yue2 writes a
song from a style and lyrics and accepts an ABC `score` as input; SheetSage2
turns an existing recording back into that same artifact.

## Status

- Oracle-exact against the official Python pipeline on two fixtures (a 10 s
  clip and a 146.8 s song): mel frontend, encoder memory, generated tokens
  and the full ABC score all match exactly.
- FP32 end-to-end on HIP ( gfx1151 / Strix Halo ); no quantization — Q8_0
  measurably corrupts chords.
- The source is CC BY-NC 4.0: the ported tokenizer tables and chord
  spelling derive from upstream SheetSage2 code, which has no separate
  license and whose repository is tagged `cc-by-nc-4.0`. The weights are
  CC BY-NC 4.0, like gufo's official yue2. See `THIRD_PARTY_NOTICES.md`.

## Build

With a gufo checkout (Windows recipe per `BUILD-WINDOWS.md`):

```powershell
python tools/windows/check_extension_packages.py --extension-dir C:/src/sheetsage2-gufo-extension
tools/windows/vs-env.cmd cmake --preset windows-release -DGUFO_EXTENSION_DIRS=C:/src/sheetsage2-gufo-extension
tools/windows/vs-env.cmd cmake --build --preset windows-release --target gufo
```

Windows is the only supported platform: `platforms` in `extension.json` lists
nothing else, so gufo leaves the extension out of a Linux build. The HIP
engine needs the ROCm SDK; the CPU-only part of the extension builds
without it.

## Use

```sh
gufo transcribe -m <SheetSage2 snapshot> --mert-model <MERT-v2-FullSong snapshot> song.wav
gufo serve asr --model sheetsage2   # then POST /v1/audio/transcriptions
```

The model takes no text input: the `language` and `prompt` request fields are
accepted for OpenAI clients that always send them, and have no effect.

`gufo model install sheetsage2` fetches both pinned snapshots (revisions in
`models.lock.json`).

Add `--melody-only` to leave chord symbols out of the score, for example to
write a cover with your own harmony.

`--bf16` is experimental: it runs the encoder's weight projections in BF16,
the precision the upstream scores were measured with, and keeps the rest in
FP32. Its speed and accuracy on a GPU are not measured yet.

The result text is the ABC score. JSON results (`verbose_json`, or `--format
json`) add:

- `segments`: the sections of the song (verse, chorus, …) with their times;
- `raw_model_text`: every decoded event with its time, tab-separated;
- `incomplete` and `timestamp_failure_reason`: set when the token limit cut a
  window short, or when the events do not form a valid score. In that case the
  text is one ABC comment with the reason, and the events are still there.

## Tests

- `sheetsage2_cpu_test` — tokenizer tables, task prefix, timestamp rounding and
  model path lookup; needs no weights.
- `sheetsage2_notation_test` — grammar, window stitching and ABC rendering
  against the official Python code, on synthetic token streams; needs no
  weights. `reference/generate_golden.py` writes its fixture.
- `sheetsage2_export_test` — timed sections and the event listing; needs no
  weights.
- `sheetsage2_hip_oracle_test` — exact-match oracle against the official
  pipeline outputs. Needs `SHEETSAGE2_ORACLE_DIR` (official outputs),
  `SHEETSAGE2_MODEL_DIR` and `SHEETSAGE2_MERT_DIR`; exits 77 (skip) without
  them. See `reference/` for the official-pipeline scripts.

## Layout

Flat extension layout: the engine (`*.cpp`, `hip/`), the official-pipeline
reference scripts and fixtures (`reference/`), the tests (`tests/`), the
weight lock (`models.lock.json`) and the manifest (`extension.json`,
`extension.cmake`). Quality and benchmark evidence lives in `docs/`.

## Support

- Maintainer: [@yelliver](https://github.com/yelliver). Report problems in the
  [issues](https://github.com/yelliver/sheetsage2-gufo-extension/issues).
- Gufo: built and benchmarked with revision `b11c6cfd`; needs extension API
  0.3.141 or later.
- Platform: Windows on `gfx1151` (Strix Halo).
- Weights: the pinned snapshots in `models.lock.json`, installed by
  `gufo model install sheetsage2`.
- Known gaps: see [quality](docs/QUALITY.md) and
  [benchmarks](docs/BENCHMARKS.md).

## Releases

- 0.1.0: first version, with FP32 transcription to ABC.

## License

CC BY-NC 4.0 (see `LICENSE`). The ported tokenizer tables and chord
spelling derive from the upstream SheetSage2 code, which has no separate
license of its own and whose repository is tagged `cc-by-nc-4.0`; this
repository matches that tag. Third-party sources and their terms are
listed in `THIRD_PARTY_NOTICES.md`.
