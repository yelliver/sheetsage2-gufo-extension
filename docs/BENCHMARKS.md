# SheetSage2 benchmarks

All tables are from 2026-12-31, Windows 11 on gfx1151 (Strix Halo), ROCm
10.1, FP32, a `windows-release` build of gufo main (b11c6cfd) with this
repository linked as the sheetsage2 extension source (revision d43b4b0),
measured with the `gufo transcribe` CLI, one fresh process per run. The engine
is the extension's HIP runtime, not a built-in model. [Quality](QUALITY.md) ·
[Numbers](benchmarks.json)

Every clip runs one warm-up and three timed runs; the tables hold the medians
of the three. The request wall time includes the process start and the model
load; the stage times are the result JSON's `timings`, which exclude the load,
so they must not be summed into another headline. The page cache was not
dropped between runs. The CLI path is not streamed, so first text is not
measured.

## Single request

The 10 s clip is the oracle fixture `reference/oracle_input.wav`; the 146.8 s
song is `test-song-24k.wav`, a 24 kHz mono conversion of a full song, kept
outside the repository with the raw run data. Both fit one 300 s window, so
the encoder stage is the fixed cost of the window — 9.1 s for both clips — and
the decoder scales with the score: 100 generated tokens for the clip, 1431 for
the song. RTF is the request wall time over the audio length, lower is better;
real-time speed is its inverse. The three timed runs per clip agree within
0.6 s of wall time, so no run was excluded.

<!-- bench:single-request -->
| Audio length (s) | Median request (ms) | Real-time factor (x) | Real-time speed (x) | Audio encoder (ms) | Text prefill and generation (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10.00 | 14,083.00 | 1.41 | 0.71 | 9,147.20 | 667.18 |
| 146.80 | 22,036.00 | 0.15 | 6.66 | 9,129.35 | 8,827.06 |
<!-- /bench -->

## Concurrent requests

Not measured: the CLI path runs one request per process, and the serving path
was not benchmarked, so the concurrency cells stay TODO until a measured burst
exists.

<!-- bench:multi-request -->
| Concurrent requests | Median request (ms) | First text (ms) | Real-time speed per request (x) | Real-time speed (x) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | TODO | TODO | TODO | TODO |
| 2 | TODO | TODO | TODO | TODO |
| 4 | TODO | TODO | TODO | TODO |
| 8 | TODO | TODO | TODO | TODO |
<!-- /bench -->

## Loading and memory

Loading is the runtime's own model load, `load_ms` of the result JSON, the
median over the six timed runs — not server readiness.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| FP32 | 4.00 |
<!-- /bench -->

Memory is not measured: the CLI process exits with the request, so no resident
server footprint exists to sample.

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| ---: | ---: |
| 10 s clip | TODO |
<!-- /bench -->