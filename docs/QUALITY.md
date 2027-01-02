# SheetSage2 quality

`sheetsage2_hip_oracle_test` (`tests/hip_oracle_test.cpp`) compares each stage
with the official Python pipeline: `reference/run_official.py` runs the
unmodified snapshot code on CPU float32 and writes the fixtures (set
`SHEETSAGE2_ORACLE_DIR` to the fixture directory, `SHEETSAGE2_MODEL_DIR` the
SheetSage2 checkpoint and `SHEETSAGE2_MERT_DIR` the MERT encoder; without them
the test skips with 77). As of 2026-12-30 on gfx1151 under Windows, with torch
2.8.0+cpu and transformers 4.45.2, run from this repository against the
extension's own engine:

| Stage | 10 s clip | 146.8 s song | Gate |
| --- | --- | --- | --- |
| Task prefix | identical ids | identical ids | exact |
| Mel frontend | worst abs diff 0.0011, cosine 1 | worst abs diff 0.001453161, cosine 1 | worst < 1e-2 |
| Encoder memory | worst row cosine 0.9999927 | worst row cosine 0.9999645 | cosine > 0.999 |
| Generated tokens | 100/100 exact | 1431/1431 exact | exact |
| ABC score | exact | exact | exact |

The decode is greedy under the grammar, so the token sequence and the score are
deterministic and gate on exact match; the float stages carry CPU/GPU rounding
and gate on cosine. The encoder stage runs through `EncodeForVerification`, an
oracle-only seam that encodes one given mel window, so a token mismatch can be
localised to the frontend or the encoder.

The two fixtures:

- the 10 s clip is `reference/oracle_input.wav`, 24 kHz mono PCM16;
- the 146.8 s song is `test-song-24k.wav`, a 24 kHz mono conversion of a 48 kHz
  stereo song that ffmpeg itself made.

Both fit one 300 s window, so the oracle exercises one window each.
`sheetsage2_notation_test` compares multi-window stitching and the overlap
prefix with the official Python code on synthetic token streams; no real song
longer than one window is gated yet. The renderer's key and chord spelling is also its own logic rather than
the compiled-in sidecar tables; the exact ABC match on both fixtures and on
the synthetic songs gates it.

The `gufo transcribe` CLI through the installed module reproduces the official
score byte-for-byte on both fixtures (the ABC comparison ignores trailing
blank lines, the way the oracle test does), verified 2026-12-30.

> **Warning:** the two sides resample differently. The official `load_audio`
> pipes every file through `ffmpeg -i <file> -vn -ac 1 -ar 24000 -f f32le
> pipe:1`; Gufo decodes with its own reader and a windowed-sinc resampler. Run
> on the original 48 kHz stereo file, the official mel and Gufo's differ by
> 0.297 worst absolute and the tokens diverge at position 17 — a resampler
> difference, not a port bug. The oracle gates therefore run on identical
> 24 kHz mono waveforms, which is why the song fixture is converted first.

`reference/evaluate.py` scores chords and melody notes on annotated songs with
`mir_eval`, to measure what this difference costs on real files. No results
are recorded yet.

The MERT code the oracle runs is the pinned repository revision ef3b0e44
(`mert-pinned`); its weights are byte-identical to the locked 2c4d36a0
checkpoint (the only diff is an autocast guard, irrelevant in float32), so the
lock stays on 2c4d36a0.

`sheetsage2_cpu_test` needs no model files: it checks the task-prefix protocol
against the verified tokenizer sidecar and the compiled-in table invariants the
grammar and the renderer share. It passes as of 2026-12-30.