# Handoff: test and merge PRs #18 to #28

You are taking over eleven stacked draft pull requests for this repository. Your job is to build them on a Strix Halo machine, test them on the GPU, fix what fails, and merge them in order once the owner agrees.

This file lives only on the temporary branch `tmp/pr-handoff`. Do not merge it. Delete the branch when the work is done.

## Current state

- All eleven PRs are open drafts. Each one is based on the branch of the PR before it, so its diff shows only its own change.
- `feat/bf16` (#28) is the top of the stack and contains everything.
- **No PR has been built with gufo or run on a GPU.** They were written on a Mac without ROCm.
- What was checked:
  - Every source file and `hip/kernels.hip` pass a syntax check, against declaration-only HIP and hipBLAS headers.
  - The new host tests pass with AddressSanitizer and UndefinedBehaviorSanitizer. `sheetsage2_cpu_test` used a small stand-in for gufo's JSON parser.
  - Window stitching and ABC rendering matched the official Python code on 360 synthetic songs.
- CI had not started any run when this was written. #19 adds the workflow, so check the Actions tab.

Treat every claim about speed as an estimate until you measure it.

## Rules

1. Ask the owner before merging, before marking a PR ready, and before changing behavior beyond a fix.
2. Follow gufo's conventions: single-line Conventional Commit messages and PR titles.
3. Use **merge commits**, not squash. Squashing breaks the PRs stacked above.
4. Do not loosen a threshold in `sheetsage2_hip_oracle_test` to make it pass.
5. Record results in the PR they belong to, including failures. Edit the "Not run" line in its description once it is no longer true.

## The stack, in merge order

| Order | PR | Branch | Change | Closes | Risk |
| ---: | --- | --- | --- | --- | --- |
| 1 | #18 | `fix/build-docs-and-path-resolution` | Table generator, README, timestamp rounding, encoder path | #3, #4, #5, #7 | Low |
| 2 | #19 | `test/notation-golden` | Notation test, CI, README | #6 | Low |
| 3 | #20 | `fix/checkpoint-loading` | gufo's safetensors reader, strict LoRA, notices | #9 | Medium |
| 4 | #21 | `fix/cancellation` | Cancel while queued or encoding | #8 | Medium |
| 5 | #22 | `perf/load-memory` | Reserve the staging buffer | #13 | Low |
| 6 | #23 | `fix/transcription-results` | Results without a score, `incomplete`, segments | #1, #2, #15 | Medium |
| 7 | #24 | `feat/melody-only` | `--melody-only` | #14 | Low |
| 8 | #25 | `test/accuracy-script` | `reference/evaluate.py` | none | Low |
| 9 | #26 | `perf/prefix-prefill` | Batched prefill of the overlap prefix | #10 | **High** |
| 10 | #27 | `perf/decoder-bias` | Bias added inside `RowDotKernel` | none | Medium |
| 11 | #28 | `feat/bf16` | Experimental `--bf16` | none | **High** |

Issues #11, #12, #16 and #17 stay open after the merge because they need measurements. See [After the merge](#after-the-merge).

## Set up

You need:

- a gufo checkout set up as its `BUILD-WINDOWS.md` describes, with ROCm 10.1. The existing benchmarks used gufo `b11c6cfd`; start with that revision so results are comparable;
- the two pinned snapshots: `m-a-p/SheetSage2` at `fc5537d1` and `m-a-p/MERT-v2-FullSong` at `2c4d36a0`. `gufo model install sheetsage2` fetches both;
- the oracle outputs. If they are not on the machine, create them with `reference/run_official.py`; its header shows the usage;
- a song longer than 300 s, better one of 6 to 10 minutes. Several checks below need more than one window.

Check out two copies of this repository, `main` and `feat/bf16`, so you can compare them:

```powershell
git clone https://github.com/yelliver/sheetsage2-gufo-extension C:/src/ss2-main
git -C C:/src/ss2-main worktree add C:/src/ss2-top origin/feat/bf16
```

From the gufo checkout, build each into its own directory. gufo's `windows-release` preset turns tests off, so turn them on:

```powershell
tools\windows\vs-env.cmd cmake --preset windows-release -B build\ss2-top -DBUILD_TESTING=ON -DGUFO_EXTENSION_DIRS=C:/src/ss2-top
tools\windows\vs-env.cmd cmake --build build\ss2-top --target gufo sheetsage2_cpu_test sheetsage2_notation_test sheetsage2_export_test sheetsage2_hip_oracle_test
```

Repeat with `ss2-main` for the baseline, leaving out `sheetsage2_notation_test` and `sheetsage2_export_test`, which `main` does not have. If configuring with tests on pulls in too much, adjust the command rather than the extension, and note what you used.

## Test the top of the stack first

One build of `feat/bf16` covers everything. Only go down the stack if something fails.

### 1. Host tests

```powershell
tools\windows\vs-env.cmd ctest --test-dir build\ss2-top -R "^sheetsage2\.(cpu|notation|export)$" --output-on-failure
```

All three must pass.

### 2. Oracle test

This is the most important check. Run it for both fixtures, the 10 s clip and the 146.8 s song:

```powershell
$env:SHEETSAGE2_ORACLE_DIR = "<oracle outputs of one fixture>"
$env:SHEETSAGE2_MODEL_DIR = "<SheetSage2 snapshot>"
$env:SHEETSAGE2_MERT_DIR = "<MERT-v2-FullSong snapshot>"
tools\windows\vs-env.cmd ctest --test-dir build\ss2-top -R "^sheetsage2\.oracle$" --output-on-failure
```

- Expected: exact tokens (100 and 1431) and exact ABC.
- A skip (exit code 77) is not a pass. It means a variable is missing.
- Both fixtures fit in one window, so this test does **not** cover #26. It does not use `--bf16` either.

### 3. Long song against `main`

Run the same long file with both builds:

```powershell
build\ss2-main\gufo.exe transcribe -m <SheetSage2> --mert-model <MERT> -f long.wav --format json > main.json
build\ss2-top\gufo.exe transcribe -m <SheetSage2> --mert-model <MERT> -f long.wav --format json > top.json
```

- Compare `text`. The ideal is identical.
- A small difference that starts in the second window or later can be legitimate. #26 uses matrix multiplication where `main` uses row dots, which rounds differently, and #18 can move a prefix timestamp by 10 ms.
- A difference in the first window, or a score that falls apart after it, is a bug.
- Compare `text_decoder_ms`. #26 and #27 should lower it.

To tell rounding from a bug in #26, set `kMinimumPrefill` in `hip/runtime.cpp` above 5120 and rebuild. That sends every prefix through the old token-by-token path. If the output then matches the build of #25, the difference comes from the batched prefill.

### 4. Result handling (#23)

- `segments` lists the song sections, and `raw_model_text` lists the events.
- Run with `-n 256` on a song that needs more tokens. The result must have `incomplete: true` and a reason that names the window.
- Transcribe a file with no music, such as 20 s of silence. The request should succeed with `incomplete: true` and a text that is one `% No ABC score: ...` line. On `main` it fails with an error.

### 5. Melody only (#24)

Add `--melody-only`. The score must have no quoted chord symbols, and both the `Vocal` and `Ins` voices must remain.

### 6. Cancellation (#21)

- Press Ctrl+C during the encoder stage. The process should stop in about 2 s instead of 9 s.
- Start `gufo serve asr --model <SheetSage2> --mert-model <MERT>`, send two requests, and disconnect the second while it waits. The first must finish normally, and a third request must still work.
- Check that `audio_encoder_ms` has not grown. The encoder now synchronizes every four layers.

### 7. Loading (#20, #22)

- The model loads with no error from the stricter reader.
- Peak process memory during the load is lower than on `main`. The estimate is 2.7 GB of staging instead of a 4.6 GB peak.
- A path ending in a slash finds the encoder beside the model, without `--mert-model`.

### 8. BF16 (#28)

Test this last and separately. Add `--bf16`.

- **Main risk:** rocBLAS on Windows may have no kernel for BF16 inputs with FP32 output on gfx1151. The call then fails, and gufo's notes say such a failure can leave the HIP context unusable. Restart the process before testing anything else.
- If it runs, compare its score with FP32 on several songs, and compare `audio_encoder_ms`.
- It has no exact gate. Judge accuracy with `reference/evaluate.py` on annotated songs.

## When something fails

1. Find the PR responsible. Build the branches between `main` and the top, halving the range each time.
2. Fix it on the branch that introduced it, not at the top of the stack.
3. Merge that branch into the next one, and repeat up to `feat/bf16`. Do not rebase or force-push; the stack relies on shared history.
4. Rebuild the top and rerun the oracle test.

Where to look first:

| Symptom | Likely place |
| --- | --- |
| Checkpoint rejected at load | #20: gufo's reader is stricter than the old one |
| Oracle tokens differ | #27: `RowDotKernel` and `Linear` in `hip/runtime.cpp` |
| Only long songs are wrong | #26: `Prefill`, `CausalMaskKernel`, `WriteCacheRowsKernel` |
| "audio request queue is full" | #21: gufo's gate holds at most 16 waiting requests |
| Clients report success with no score | #23: intended; they must check `incomplete` |

If #28 cannot work, leave it out. Nothing depends on it. If #26 or #27 has to be dropped, move the PRs above it to a new base first.

## Merge

Merge from #18 upward, only after the tests above pass and the owner agrees. For each PR:

```powershell
gh pr ready <N>
gh pr merge <N> --merge
gh pr edit <N+1> --base main
```

Then check that the next PR still shows only its own change. Delete a merged branch only after the next PR points to `main`; deleting it earlier may close that PR.

You can merge in stages:

1. **#18 and #19** once the host tests and the oracle test pass.
2. **#20 to #25** once loading, cancellation and result handling pass.
3. **#26 and #27** once the oracle test and the long song pass.
4. **#28** only if BF16 runs and its accuracy is acceptable. Otherwise keep it as a draft.

Before stage 2, confirm with the owner that #23's behavior change is wanted: a song without a valid score now returns success with `incomplete` set, instead of an error.

## Versions and releases

Do not bump the version in any of the eleven PRs. Release once for several stages, because each release in the gufo registry needs benchmarks measured on its code.

| Merge stage | PRs | Version |
| --- | --- | --- |
| 1 | #18, #19 | Stay at 0.1.0, no release |
| 2 | #20 to #25 | Stay at 0.1.0, no release |
| 3 | #26, #27 | Release **0.2.0** with stages 1 to 3 |
| 4 | #28 | Release **0.3.0** if BF16 works; otherwise none |

Before 1.0, gufo bumps the patch number for `fix` and `perf`, and the minor number for `feat` and breaking changes. Stage 2 adds `--melody-only` and changes how a missing score is reported, so the next release is 0.2.0, not 0.1.1.

If #26 or #27 is held up, release 0.2.0 after stage 2, then 0.2.1 once both are merged.

To release, after the owner agrees:

1. Rerun the benchmarks on the merged `main`. Update `docs/benchmarks.json` and `docs/BENCHMARKS.md`.
2. Open a separate PR titled `chore: release 0.2.0`. It holds the benchmark results, `version` in `extension.json`, and a 0.2.0 entry under Releases in the README. The entry must mention the behavior change in #23.
3. Check the result with the registry's validator: `python3 tools/registry.py benchmarks <path>/docs/benchmarks.json sheetsage2 0.2.0`, from a `gufo-org/gufo-extension` checkout.
4. Merge it and tag the merge commit `v0.2.0`.
5. Open a PR in `gufo-org/gufo-extension` that adds the release to `extensions/sheetsage2.json`.

Do not change code between steps 1 and 4. After measuring, the registry accepts changes only to Markdown files, the benchmark files and the `version` field.

## After the merge

- [ ] #17: rerun the benchmarks on the merged code and update `docs/benchmarks.json` and `docs/BENCHMARKS.md`. The registry requires them to match the released code. Record device memory too; the code's allocations add up to about 3.56 GiB in FP32.
- [ ] #12: profile the decoder with gufo's profiler, then decide whether to fuse more kernels.
- [ ] #16: run `reference/evaluate.py` on annotated 44.1/48 kHz songs and record the results in `docs/QUALITY.md`.
- [ ] #11: record BF16 speed and accuracy, or close the issue if it does not work.
- [ ] Release as described in [Versions and releases](#versions-and-releases).
- [ ] Delete `tmp/pr-handoff`.
