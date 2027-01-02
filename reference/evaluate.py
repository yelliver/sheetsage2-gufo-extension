#!/usr/bin/env python3
"""Score gufo transcriptions against annotated songs with mir_eval.

The oracle test needs identical 24 kHz input. This script measures what users
get from their own files instead, such as 48 kHz stereo, where gufo and the
official pipeline resample differently.

DIR holds, per song NAME:

  NAME.json          `gufo transcribe ... --format json` (its raw_model_text)
  NAME.chords.lab    reference chords: start end label
  NAME.melody.lab    reference notes: start end midi_pitch (optional)

Pass a second directory with --compare to see the difference between two runs,
such as gufo reading the original file and reading ffmpeg's 24 kHz version:

    ffmpeg -i song.flac -vn -ac 1 -ar 24000 -c:a pcm_f32le song-24k.wav
    python3 reference/evaluate.py runs/original --compare runs/ffmpeg

Dependencies: numpy, mir_eval.
"""

import argparse
import json
from pathlib import Path

import mir_eval
import numpy as np

CHORD_METRICS = ("root", "majmin", "sevenths", "mirex")


def rows(path, convert):
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            start, end, value = line.split(maxsplit=2)
            result.append((float(start), float(end), convert(value.strip())))
    return result


def estimated(path):
    """Chord and note rows from the event listing of a gufo JSON result."""
    result = json.loads(path.read_text(encoding="utf-8"))
    if "raw_model_text" not in result:
        raise SystemExit(f"{path}: no raw_model_text; transcribe with --format json")
    chords, notes = [], []
    for line in result["raw_model_text"].splitlines()[1:]:
        time, _, fields = line.split("\t")
        for field in filter(None, fields.split("; ")):
            name, value = field.split("=", 1)
            if name == "chord":
                chords.append((float(time), value))
            elif name == "melody":
                for note in value[1:-1].split(","):
                    part = dict(item.split("=") for item in note.split(":"))
                    notes.append((float(time), float(part["end"]), float(part["pitch"])))
    ends = [time for time, _ in chords[1:]] + [float(result["duration"])]
    chords = [(start, end, label) for (start, label), end in zip(chords, ends) if end > start]
    return chords, notes, bool(result.get("incomplete"))


def split(table):
    intervals = np.array([row[:2] for row in table], dtype=float).reshape(-1, 2)
    return intervals, [row[2] for row in table]


def score(directory, name, references):
    chords, notes, incomplete = estimated(directory / f"{name}.json")
    scores = {}
    if chords:
        values = mir_eval.chord.evaluate(
            *split(rows(references / f"{name}.chords.lab", str)), *split(chords))
        scores = {metric: float(values[metric]) for metric in CHORD_METRICS}
    else:
        scores = dict.fromkeys(CHORD_METRICS, 0.0)
    melody = references / f"{name}.melody.lab"
    if melody.is_file():
        want, want_pitch = split(rows(melody, float))
        got, got_pitch = split(notes)
        # Onset within 50 ms and the same pitch; note ends are not scored.
        scores["note_f1"] = 0.0 if not notes else float(
            mir_eval.transcription.precision_recall_f1_overlap(
                want, mir_eval.util.midi_to_hz(np.array(want_pitch)),
                got, mir_eval.util.midi_to_hz(np.array(got_pitch)), offset_ratio=None)[2])
    return scores, incomplete


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare", type=Path, help="a second run of the same songs")
    parser.add_argument("--references", type=Path, help="reference .lab files (default: DIR)")
    args = parser.parse_args()
    references = args.references or args.directory
    names = sorted(path.name[:-len(".chords.lab")] for path in references.glob("*.chords.lab"))
    if not names:
        parser.error(f"no *.chords.lab in {references}")
    metrics = (*CHORD_METRICS, "note_f1")
    runs = [args.directory] + ([args.compare] if args.compare else [])
    totals = [{metric: [] for metric in metrics} for _ in runs]
    print("\t".join(["song", "run", *metrics, "incomplete"]))

    def show(name, run, values, note=""):
        cells = ["" if values.get(m) is None else f"{100 * values[m]:.2f}" for m in metrics]
        print("\t".join([name, run, *cells, note]))

    for name in names:
        for run, total in zip(runs, totals):
            values, incomplete = score(run, name, references)
            for metric, value in values.items():
                total[metric].append(value)
            show(name, run.name, values, "yes" if incomplete else "")
    means = [{m: float(np.mean(v)) for m, v in total.items() if v} for total in totals]
    for run, mean in zip(runs, means):
        show("mean", run.name, mean)
    if args.compare:
        show("difference", "", {m: means[1][m] - means[0][m] for m in means[0]})


if __name__ == "__main__":
    main()
