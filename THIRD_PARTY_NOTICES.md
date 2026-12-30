# Third-party notices

This extension is a C++/HIP port of the SheetSage2 pipeline for gufo.
The works it derives from, and their terms, are listed here.

## SheetSage2 (upstream code and weights)

- Source: https://huggingface.co/m-a-p/SheetSage2 (M-A-P).
- Parts of this extension derived from the upstream Python code:
  - `tokenizer_tables.cpp` and `reference/tokenizer_tables.json`: produced
    by running the official tokenizer files of the pinned snapshot
    (`tokenization_sheetsage2.py`, `labels_sheetsage2.py`, …) through
    `reference/extract_tokenizer_tables.py` — no reimplementation. The
    sidecar records the source revision and per-file sha256.
  - The local-key chord spelling in `notation.cpp` (`NormalizeKey`,
    `CorrectChord`, `Spell` and the key/quality tables) is a port of
    `chord_spelling_sheetsage2.py` from the same snapshot.
- Terms: the upstream repository is tagged `cc-by-nc-4.0`. Its `LICENSE`
  file covers the MERT2 checkpoint weights (CC BY-NC 4.0) and states that
  it "does not replace separately applicable licenses for code or
  dependencies"; no separate license for the Python code is published.
  This extension therefore treats the ported code as CC BY-NC 4.0, in
  line with the repository tag, and this repository carries the same
  license (see `LICENSE`).

## MERT-v2-FullSong weights

- https://huggingface.co/m-a-p/MERT-v2-FullSong — CC BY-NC 4.0, under the
  upstream MERT2 weight license. Attribution: MERT2, MERT-v2-FullSong,
  source repository above.
- The weights are not bundled in this repository; `gufo model install
  sheetsage2` fetches the pinned snapshots from Hugging Face.

## gufo

- The public extension headers (`<gufo/ext/...>`) and the
  `gufo_ext_runtime` library come from gufo
  (https://github.com/gufo-org/gufo), MIT License,
  Copyright (c) 2026 gufo contributors.

## Reference scripts

- `reference/run_official.py` runs the official SheetSage2 pipeline for
  oracle comparison; the official pipeline and its dependencies (PyTorch,
  transformers, mir_eval, …) keep their own licenses. The official code is
  covered by the SheetSage2 terms above.

## This extension

- Copyright (c) 2026 gufo contributors, CC BY-NC 4.0 (see `LICENSE`).