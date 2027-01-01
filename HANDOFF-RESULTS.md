# SheetSage2 extension - test results for the #18-#27 stack (2027-01-02)

This file lives only on the temporary branch `tmp/pr-handoff`, beside `HANDOFF.md`. Do not merge it.

Environment:
- gufo: `69aac66a` (latest upstream/main), build `D:\Repos\gufo-0.46.0\build\ss2-top`
- Extension: `perf/decoder-bias` (#27, `7599f54`) = top of the stack minus #28, worktree `D:\Repos\ss2-top`. (The branch tips moved through the rewrites recorded below; the tested code tree is unchanged apart from the two benchmark doc lines.)
- GPU: gfx1151 (Strix Halo), ROCm therock 10.1.0
- Oracle venv: `D:\Dev\ss2-oracle-venv` - Python 3.11.16, torch 2.8.0+cpu, torchaudio 2.8.0+cpu, transformers 4.45.2, numpy 1.24.3, scipy 1.13.1 (matches the snapshot requirements.txt and the environment QUALITY.md records)
- Model: `gufo model install sheetsage2` → `D:\Dev\.gufo-models\sheetsage2` (verify ok), MERT weights `2c4d36a0`
- MERT oracle code: `D:\Dev\ss2-mert-pinned` = MERT code @ `ef3b0e44` (downloaded from HF) + hardlinked weights (hashes verified: modeling `69590E5E`, configuration `77B53EC9`, weights `E6DD2AB1` - matches BASE_CODE_HASHES + base_model_sha256)

## Host tests (on #27) - all PASS
- `sheetsage2_cpu_test`: exit 0
- `sheetsage2_notation_test` (fixture `tests/fixtures/notation_golden.txt`, 6 cases): exit 0
- `sheetsage2_export_test`: exit 0

## Oracle tests - both fixtures PASS (exit 0)

Oracle generated with `reference/run_official.py` (official pipeline, CPU float32):

| Stage | 10 s clip (`reference/oracle_input.wav`) | 255 s song (`D:\Dev\ss2-song\test-song-24k.wav`) | Gate | Result |
|---|---|---|---|---|
| Task prefix | identical | identical | exact | PASS |
| Mel frontend | worst 0.001101136, cosine 1 | worst 0.004387617, cosine 1 | < 1e-2 | PASS |
| Encoder memory | worst row cosine 0.9999927, mean 1 | worst 0.9998448, mean 0.9999999 | > 0.999 | PASS |
| Generated tokens | 100/100 exact | 1975/1975 exact | exact | PASS |
| ABC score | exact | exact | exact | PASS |

- 10 s: every number matches what QUALITY.md records (0.0011, 0.9999927, 100/100) → the oracle environment reproduces exactly.
- Song fixture: `Kẻ Say Tình 2.mp3` (255.2 s, 44.1 kHz stereo, provided by the owner) converted with ffmpeg → 24 kHz mono PCM16. NOT the original 146.8 s `test-song-24k.wav` (file not on the machine), so the 1431-token figure is not reproduced - the exact-match gate on the same file still proves the port is correct.
- Oracle dirs: `D:\Dev\ss2-oracle-10s`, `D:\Dev\ss2-oracle-song`. Logs: `D:\Repos\gufo-0.46.0\build\ss2-oracle-*.log`.

## Known issues
1. **#28 (`feat/bf16`, `ff96bf6`) - real compile bug**: `hip/bf16.hpp` calls `std::memcpy` inside a `__host__ __device__` function → clang-cl HIP rejects it ("reference to __host__ function 'memcpy'"). The file compiles into the HIP module regardless of whether `--bf16` is used → blocks the top-of-stack build. This is the High risk the handoff flagged. Suggested fix: `__builtin_bit_cast` (not applied - awaiting the owner's decision).
2. Multi-window (>300 s) on a real song is still not gated (QUALITY.md already notes this; needs a 6-10 minute song).
3. Benchmarks in `docs/benchmarks.json` were measured on gufo `b11c6cfd`; this round tested on `69aac66a` → decide whether to re-benchmark for the 0.2.0 release.

## Stack state (all 11 PRs MERGEABLE; latest tips in the "Rewrite round 4" section)
#18 fix/build-docs-and-path-resolution ← main · #19 test/notation-golden · #20 fix/checkpoint-loading · #21 fix/cancellation · #22 perf/load-memory · #23 fix/transcription-results (behavior change - needs owner OK) · #24 feat/melody-only · #25 test/accuracy-script · #26 perf/prefix-prefill · #27 perf/decoder-bias · #28 feat/bf16

## Decision 2027-01-02
- Deleted branch `tmp/pr165-notes` (owner decision): `20158e1` + `docs/PR165-FOLLOWUP.md` dropped from every ref. Not GC'd yet - recoverable with `git branch tmp/pr165-notes 20158e1fe0ebfa77f5879889351dcae62b90f421` before `git gc` prunes.

## Rewrite round 2 (2027-01-02): benchmark record points to 887ed56
- Amended the main tip `b3dd87e` → **`67c023c`** ("docs: refresh benchmark run metadata", message + author GiAnG + date 2026-12-31 preserved): `docs/benchmarks.json` + `docs/BENCHMARKS.md` record extension revision `887ed56ab9ea462004c8b8948ebc1d35dfe5b354` instead of `dfa7ff9...` (tree `039d37c` - same code, new hash inside the new main history).
- Rebased all 11 branches onto `67c023c`; each branch's old→new diff is exactly the two doc lines (code tree unchanged → the test results above remain valid). Force-pushed main + 11 branches; 11 PRs MERGEABLE.
- Intermediate tips after this round: #18 `a373c83` · #19 `68ea871` · #20 `e8e6bd1` · #21 `a92a668` · #22 `ab722c1` · #23 `22fd268` · #24 `fd26af7` · #25 `d654a8d` · #26 `7794f92` · #27 `770e5bc` · #28 `83a3da0` (all superseded by later rounds).
- `release/0.1.0` = `1aeaffc` untouched (registry pin safe). Old commits (`b3dd87e`, old tips) only in the local reflog.

## Rewrite round 3 (2027-01-02): scope added to the 4 main commits
- `git filter-branch --msg-filter` rewrote the 4 main commit messages with area scopes (the 11 stack commits already had scopes): `ea91675` feat(extension) → `8ca1a69` docs(bench) → `d2bb271` fix(license) → `af6d6db` docs(bench) (tip). Author GiAnG + author dates preserved; the tip tree before the amend was byte-identical to `67c023c`.
- Anti-orphaning: the new record hash was written into the two doc files (`887ed56...` → `d2bb271e85d171cd57d0cdf151e2c0af46c645d6` / short `d2bb271`), then the tip was amended `67c023c` → **`af6d6db`**. Diff `67c023c`→`af6d6db` = exactly the two doc lines.
- Rebased all 11 branches onto `af6d6db` (each branch's old→new diff = the two doc lines; code unchanged, results above remain valid; the tested #27 tree = `ffd8877`'s tree apart from the two doc lines). Force-pushed; 11 PRs MERGEABLE.
- Intermediate tips after this round: #18 `ed25cf8` · #19 `6db661b` · #20 `2599805` · #21 `1dbcc49` · #22 `4f032ea` · #23 `5e8d1c7` · #24 `e2d39ad` · #25 `74cab27` · #26 `a8c018e` · #27 `ffd8877` · #28 `d05ac21` (all superseded).
- `release/0.1.0` = `1aeaffc` untouched. Local backup of `67c023c` at `refs/original/refs/heads/main` (filter-branch) + reflog.

## Rewrite round 4 (2027-01-02): bench records point at the commit right before them
- Goal: every recorded `revision` in the bench docs must live inside the new main history (self-contained, no dependency on `release/0.1.0`).
- Commit 2 (`docs(bench): add benchmark...`): one line in `docs/benchmarks.json:76` changed - `aad9f541...` (old commit 1 hash, outside the new history) → `ea916751781063b59aad1b0910a752585f63b1a9` (new commit 1, tree `aa06c48` identical → matches the original author's intent: the benchmarked code = the feat commit). Commit 1 untouched, so its hash was already fixed - no chicken-and-egg.
- Tip (`docs(bench): refresh benchmark run metadata`): record `d2bb271...` → `d43b4b0dd70221edd97aa210f6d47041ed963aa2` (new hash of the license commit = the commit right before the tip). The cherry-pick conflicted exactly on this line → resolved as above.
- New main: `ea91675` (intact) → `3ca3c55` → `d43b4b0` → **`e93df5f`** (tip). Author + author dates preserved; diff `af6d6db`→`e93df5f` = exactly the two doc lines; no old hash remains in the tip.
- Rebased the 11 branches onto `e93df5f` (each branch's diff = the two doc lines; code unchanged, results valid). Force-pushed; `release/0.1.0` = `1aeaffc` untouched.
- Final tips: #18 `7b6ee3b` · #19 `5b512cd` · #20 `ab6aaa9` · #21 `7f0a4c6` · #22 `df684ca` · #23 `71adf5b` · #24 `46bc723` · #25 `f481dda` · #26 `fcf7128` · #27 `c0a414a` · #28 `b1b564d`.

## Registry repin PR - #186 (DRAFT, 2027-01-02)
- https://github.com/gufo-org/gufo-extension/pull/186 - "sheetsage2: repoint 0.1.0 to the rewritten history (e93df5f)", branch `sheetsage2-repoint-0.1.0` (fork, tip `d40bb08` from origin/main `7099049`).
- Entry: revision `1aeaffc...` → `e93df5fe053ae959e20d20d1f57c93f573ef8ed7`, digest `5da31692...` → `ebd06641b2699be3645a0e0377486551910d102ea2f3e4519f227cf9402a5850` (computed with `tools/registry.py digest` on a clean checkout with `core.autocrlf=false`; method verified by reproducing the old pin's digest for `1aeaffc` exactly). Version stays 0.1.0, notes unchanged. `index.json` regenerated, `check` PASS (54 entries).
- CI "Check entries and verify new releases": **pass** (GitHub fetches and verifies the digest).
- Body: explains the draft-opened-as-real → message normalization; code identical (two doc lines); bench records remapped mechanically; both branches kept (`release/0.1.0` = `1aeaffc` + `main` = `e93df5f`) so nothing breaks.
- Status: DRAFT - awaiting the owner's decision to mark ready.

## Remaining work (not done, awaiting per-item decisions)
- [ ] #28: fix the memcpy bug or defer
- [ ] Post results into each PR #18-#27 (handoff rule: record results/failures in each PR)
- [ ] Merge stage 1 (#18 + #19) with merge commits, no squash, no version bump; retarget bases after each merge
- [ ] A 6-10 minute song for multi-window, or record "not gated"
