#!/usr/bin/env python3
"""Write tests/fixtures/notation_golden.txt from the official Python code.

Synthetic songs run through the unmodified host code of the SheetSage2
snapshot: window prefixes, stitching and ABC export. sheetsage2_notation_test
runs the same token streams through the C++ port and expects the same prefixes
and scores, without weights or a GPU. The tokens are random music, not model
output.

    python3 reference/generate_golden.py --snapshot <SheetSage2 dir>

Dependencies: numpy, mir_eval, pretty_midi. PyTorch is not needed.
"""

import argparse
import json
import random
import shutil
import sys
import tempfile
import types
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent.parent / "tests/fixtures/notation_golden.txt"
WINDOW, OVERLAP, LOOKAHEAD = 300.0, 200.0, 100.0
# (seed, seconds, silent range): one window, several, one whose last start is
# off the 10 ms grid, and one with a hole that upstream rejects.
CASES = ((1, 40.0, None), (2, 95.5, None), (3, 330.0, None), (4, 454.025, None),
         (7, 520.0, None), (6, 380.0, (120.0, 240.0)))


def load(snapshot, package):
    """Import the snapshot's host modules as a package, with a torch stub."""
    torch = types.ModuleType("torch")
    torch.bfloat16 = None
    torch.Tensor = type("Tensor", (), {})
    torch.inference_mode = lambda *a, **k: (lambda function: function)
    sys.modules["torch"] = torch
    target = package / "sheetsage2"
    target.mkdir()
    for path in snapshot.glob("*_sheetsage2.py"):
        shutil.copy2(path, target / path.name)
    (target / "__init__.py").write_text("")
    sys.path.insert(0, str(package))
    from sheetsage2 import exports_sheetsage2, generation_sheetsage2, tokenization_sheetsage2
    return exports_sheetsage2, generation_sheetsage2, tokenization_sheetsage2


def song(rng, tok, duration, silent):
    """(step, time, fields) events on a drifting beat grid."""
    numerator, denominator = rng.choice([(4, 4), (3, 4), (6, 8)])
    time, step, beat, first = rng.uniform(0, 1), 0, 0, True
    period = rng.uniform(0.7, 1.0)
    events = []
    while time < duration + 3:
        period = min(1.1, max(0.6, period * rng.uniform(0.99, 1.01)))
        for sub in range(4):
            fields = {}
            if sub == 0:
                fields["timestamp"] = True
                fields["rhythm"] = [tok.eighth_position_token_start + beat * 8 // denominator]
                if beat == 0:
                    fields["rhythm"].insert(0, tok.meter_to_token(numerator, denominator))
                    if first or rng.random() < 0.1:
                        fields["structure"] = [rng.randrange(tok.structure_token_start,
                                                             tok.structure_token_end)]
                    if first or rng.random() < 0.04:
                        fields["key"] = [rng.randrange(tok.key_token_start, tok.key_token_end)]
                if first or rng.random() < 0.3:
                    fields["chord"] = [rng.randrange(tok.full_chord_token_start,
                                                     tok.full_chord_token_end)]
            melody = []
            for track in (0, 1):
                if rng.random() < 0.15:
                    melody += [tok.pitch_token_start + 128 * track + rng.randrange(40, 90),
                               tok.duration_token_start + rng.randrange(1, 8)]
            if melody:
                fields["melody"] = melody
            when = time + period * sub / 4
            if fields and not (silent and silent[0] <= when < silent[1]):
                events.append((step + sub, when, fields))
        first = False
        step, time, beat = step + 4, time + period, (beat + 1) % numerator
    return events


def continuation(rng, tok, events, start, previous, stop):
    """The tokens a window generates after step `previous`."""
    out = []
    for step, time, fields in events:
        if step <= previous:
            continue
        if time - start >= WINDOW - 0.1:  # past the last timestamp token
            break
        out += tok.subbeat_shift_to_tokens(max(0, step - max(previous, 0)))
        previous = step
        for field in tok.event_field_order:
            if field == "timestamp" and field in fields:
                time_id = round((time - start + rng.uniform(-0.02, 0.02)) * tok.time_hz)
                time_id = max(0, min(time_id, tok.n_time_tokens - 1))
                out.append(tok.time_id_to_token(time_id))
                if time_id / tok.time_hz >= stop:
                    return out + [tok.eos_token]
            elif field in fields:
                out += fields[field]
    return out + [tok.eos_token]


def run(rng, exports, gen, tok, duration, silent):
    prompts = tok.normalize_prompts(gen.FULL_TASK_PROMPTS)
    events = song(rng, tok, duration, silent)
    start = accepted = 0.0
    stitched, windows = [], []
    while True:
        last = start + WINDOW >= duration - 1e-6
        accept_end = duration if last else start + WINDOW - LOOKAHEAD
        stop = min(duration - start, WINDOW) if last else WINDOW - LOOKAHEAD
        prefix, base, previous = None, 0, -1
        if windows:
            _, prefix, base = gen.build_overlap_prefix_tokens(stitched, tok, prompts, start, accepted)
            if prefix is None:
                raise SystemExit("a case lost its overlap prefix; choose another seed")
            previous = max(e["global_subbeat"] for e in stitched)
        prefix = prefix or tok.prompt_prefix(prompts)
        generated = continuation(rng, tok, events, start, previous, stop)
        windows.append((prefix, generated))
        decoded, _ = gen.decode_generated_tokens(tok, prefix + generated, "golden", len(windows) - 1)
        stitched += gen.stitched_window_events(
            decoded, gen.event_time_map(decoded, WINDOW), start, accepted, accept_end, duration,
            len(windows) - 1, global_subbeat_base=base or 0)
        if last:
            break
        accepted, start = accept_end, min(start + WINDOW - OVERLAP, duration - WINDOW)
    stitched.sort(key=lambda e: (e["time"], e["global_subbeat"]))
    result = exports.export_result(
        dict(schema_version=tok.schema_version, prompts=list(prompts), events=stitched, has_eos=True),
        tok, None, duration)
    return windows, result["payload"]["abc"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads((args.snapshot / "config.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as temp:
        exports, gen, tokenization = load(args.snapshot, Path(temp))
        tok = tokenization.SheetSage2Tokenizer(
            audio_length_seconds=float(config["input_audio_length"]), time_hz=int(config["time_hz"]),
            schema_version=str(config["tokenizer_schema_version"]),
            expected_fingerprint=str(config["tokenizer_fingerprint"]))
        lines = []
        for seed, duration, silent in CASES:
            windows, abc = run(random.Random(seed), exports, gen, tok, duration, silent)
            lines.append(f"case {duration!r} {len(windows)}")
            for prefix, generated in windows:
                lines.append(" ".join(map(str, ["prefix", len(prefix), *prefix])))
                lines.append(" ".join(map(str, ["tokens", len(generated), *generated])))
            score = [] if abc is None else abc.splitlines()
            lines += [f"score {len(score)}", *score]
            print(f"seed {seed}: {len(windows)} window(s), "
                  f"{'no score' if abc is None else f'{len(score)} score lines'}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
