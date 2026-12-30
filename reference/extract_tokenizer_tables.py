#!/usr/bin/env python3
"""Extract the SheetSage2 tokenizer/grammar tables into a reviewable JSON sidecar.

Runs the OFFICIAL tokenizer from the m-a-p/SheetSage2 HF snapshot (no
reimplementation), verifies its fingerprint against config.json, and writes
everything the gufo C++ port needs:

  * special tokens and every token-block range (grammar + decoding)
  * label tables: prompts, field order, meters, structures, keys, chords
  * duration templates and quantization boundaries
  * provenance: source revision, per-file sha256, fingerprint verification

Usage (from the gufo repo root):

    python3 src/models/sheetsage2/reference/extract_tokenizer_tables.py \
        --snapshot <dir-with-SheetSage2-py-files> \
        --out src/models/sheetsage2/reference/tokenizer_tables.json

The snapshot is the model repo itself:

    hf download m-a-p/SheetSage2 \
        --revision fc5537d158e6045d5f45b3410c831fce638ca4c1

Dependencies: numpy, mir_eval (pip install numpy mir_eval).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SOURCE_FILES = (
    "tokenization_sheetsage2.py",
    "chord_spelling_sheetsage2.py",
    "durations_sheetsage2.py",
    "labels_sheetsage2.py",
    "schema_sheetsage2.py",
    "configuration_sheetsage2.py",
    "notation_sheetsage2.py",
    "io_sheetsage2.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path,
                        help="directory holding the SheetSage2 HF snapshot .py files")
    parser.add_argument("--out", required=True, type=Path,
                        help="path of the JSON sidecar to write")
    args = parser.parse_args()

    snapshot: Path = args.snapshot
    missing = [name for name in SOURCE_FILES if not (snapshot / name).is_file()]
    if missing:
        print(f"snapshot is missing files: {missing}", file=sys.stderr)
        return 1

    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    expected_fingerprint = str(config["tokenizer_fingerprint"])
    schema_version = str(config["tokenizer_schema_version"])
    vocab_size = int(config["vocab_size"])

    # The package uses relative imports; stage a copy under a valid package name.
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "sheetsage2"
        package.mkdir()
        for name in SOURCE_FILES:
            shutil.copy2(snapshot / name, package / name)
        (package / "__init__.py").write_text("", encoding="utf-8")
        sys.path.insert(0, str(Path(tmp)))
        from sheetsage2.tokenization_sheetsage2 import SheetSage2Tokenizer
        from sheetsage2.chord_spelling_sheetsage2 import normalize_key_name
        from sheetsage2.notation_sheetsage2 import chord_symbol_to_abc, key_symbol_to_abc

        # expected_fingerprint makes the constructor verify the layout itself.
        tok = SheetSage2Tokenizer(
            audio_length_seconds=float(config["input_audio_length"]),
            time_hz=int(config["time_hz"]),
            schema_version=schema_version,
            expected_fingerprint=expected_fingerprint,
        )

        if tok.n_tokens != vocab_size:
            print(f"n_tokens {tok.n_tokens} != config vocab_size {vocab_size}", file=sys.stderr)
            return 1

        # The 24 key tokens: id < 12 -> major, id >= 12 -> minor, root from the
        # chromatic-sharps ring, canonicalized by the official normalize_key_name.
        chromatic = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
        key_labels = [
            normalize_key_name(f"{chromatic[key_id % 12]}:{'minor' if key_id >= 12 else 'major'}")
            for key_id in range(tok.n_key_tokens)
        ]

        # ABC spellings for every key and chord label, from the official notation
        # module ("N" has no chord text; the C++ side stores "" for it).
        keys_abc = [key_symbol_to_abc(label) for label in key_labels]
        full_chords_abc = []
        for label in tok.full_chord_labels:
            abc = chord_symbol_to_abc(label)
            full_chords_abc.append("" if abc is None else abc)

    duration_templates = [int(value) for value in tok.duration_templates]
    duration_boundaries = [
        float((duration_templates[i] + duration_templates[i + 1]) / 2)
        for i in range(len(duration_templates) - 1)
    ]

    blocks = {
        "prompt": (tok.prompt_token_start, tok.prompt_token_end),
        "subbeat_shift": (tok.subbeat_shift_token_start, tok.subbeat_shift_token_end),
        "time": (tok.time_token_start, tok.time_token_end),
        "meter": (tok.meter_token_start, tok.meter_token_end),
        "eighth_position": (tok.eighth_position_token_start, tok.eighth_position_token_end),
        "structure": (tok.structure_token_start, tok.structure_token_end),
        "key": (tok.key_token_start, tok.key_token_end),
        "majmin_chord": (tok.majmin_chord_token_start, tok.majmin_chord_token_end),
        "full_chord": (tok.full_chord_token_start, tok.full_chord_token_end),
        "pitch": (tok.pitch_token_start, tok.pitch_token_end),
        "duration": (tok.duration_token_start, tok.duration_token_end),
    }

    table = {
        "provenance": {
            "source_repo": "m-a-p/SheetSage2",
            "source_revision": "fc5537d158e6045d5f45b3410c831fce638ca4c1",
            "generated_by": "src/models/sheetsage2/reference/extract_tokenizer_tables.py",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generated_with": {
                "python": sys.version.split()[0],
                "note": "tables come from the official tokenizer; no reimplementation",
            },
            "source_files": {name: sha256_file(snapshot / name) for name in SOURCE_FILES},
            "config_fingerprint": expected_fingerprint,
            "tokenizer_fingerprint": tok.vocab_fingerprint,
            "fingerprint_verified": tok.vocab_fingerprint == expected_fingerprint,
        },
        "schema_version": tok.schema_version,
        "audio_length_seconds": tok.audio_length_seconds,
        "time_hz": tok.time_hz,
        "n_tokens": tok.n_tokens,
        "special_tokens": {
            "pad": tok.pad_token,
            "sos": tok.sos_token,
            "eos": tok.eos_token,
            "out": tok.out_token,
        },
        "blocks": {
            name: {"start": start, "end": end, "count": end - start}
            for name, (start, end) in blocks.items()
        },
        "prompt_names": list(tok.prompt_names),
        "event_field_order": list(tok.event_field_order),
        "max_subbeat_shift": tok.max_subbeat_shift,
        "n_eighth_positions": tok.n_eighth_positions,
        "n_key_tokens": tok.n_key_tokens,
        "meter_pairs": [[int(n), int(d)] for n, d in tok.meter_pairs],
        "structure_labels": list(tok.structure_labels),
        "key_labels": key_labels,
        "keys_abc": keys_abc,
        "majmin_chord_labels": list(tok.majmin_chord_labels),
        "full_chord_labels": list(tok.full_chord_labels),
        "full_chords_abc": full_chords_abc,
        "duration_templates": duration_templates,
        "duration_boundaries": duration_boundaries,
        "semantics": {
            "pitch": "pitch_id = token - pitch.start; midi = pitch_id % 128; "
                     "track = 1 if pitch_id >= 128 else 0 (vocal/ instrumental)",
            "duration": "duration_bin = token - duration.start; "
                        "duration_steps = duration_templates[duration_bin]",
            "time": "time_seconds = (token - time.start) / time_hz",
            "subbeat_shift": "one or more shift tokens sum to the event's subbeat "
                             "advance; each token contributes at most max_subbeat_shift",
            "meter": "meter_pairs[token - meter.start] = [numerator, denominator]",
            "key": "key_labels[token - key.start]; id < 12 major, id >= 12 minor",
            "chord": "majmin_chord / full_chord label tables indexed by "
                     "token - block.start; 'N' is no chord",
            "event_order": "fields appear per event in event_field_order; "
                           "rhythm = optional meter then eighth_position",
            "abc": "keys_abc[i] is the ABC key signature for key_labels[i]; "
                   "full_chords_abc[i] is the ABC chord symbol for full_chord_labels[i] "
                   "(empty string = no chord)",
        },
    }

    if not table["provenance"]["fingerprint_verified"]:
        print("fingerprint verification failed", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"  n_tokens          : {tok.n_tokens}")
    print(f"  fingerprint       : {tok.vocab_fingerprint} (verified)")
    print(f"  blocks            : {len(table['blocks'])}")
    print(f"  full_chord_labels : {len(tok.full_chord_labels)}")
    print(f"  key_labels        : {key_labels[0]} .. {key_labels[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
