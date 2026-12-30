#!/usr/bin/env python3
"""Export the SheetSage2 oracles from the official Python path.

Runs the unmodified m-a-p/SheetSage2 snapshot code, float32 on CPU, over one
fixed WAV and writes what gufo's tests stage against:

  meta.json     durations, versions, token counts and the snapshot paths
  input.wav     a copy of the audio, so the oracle directory is self-contained
  prefix.npy    the task prefix ids (sos + the six prompt tokens + out)
  mel.npy       the mel frontend output, [frames][mel_bins], one window
  encoder.npy   the projected encoder memory, [frames][hidden]
  tokens.json   the per-window generated token ids (grammar-constrained greedy)
  tokens.txt    the official per-window token dump
  result.json   the official analyze result (events, ABC, warnings)

The mel and encoder stages feed the same padded window the transcription
consumes, so a token mismatch can be localised stage by stage.

Usage:
  python run_official.py --sheet-snapshot <SheetSage2 dir> \
      --mert-snapshot <MERT-v2-FullSong dir> --audio <wav> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import transformers


def main() -> int:
    parser = argparse.ArgumentParser(description="SheetSage2 oracle export")
    parser.add_argument("--sheet-snapshot", required=True, type=Path)
    parser.add_argument("--mert-snapshot", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    sheet = args.sheet_snapshot.resolve()
    mert = args.mert_snapshot.resolve()
    if not (sheet / "config.json").is_file() or not (
            sheet / "modeling_sheetsage2.py").is_file():
        parser.error(f"{sheet} is not a SheetSage2 snapshot")
    if not (mert / "config.json").is_file():
        parser.error(f"{mert} is not a MERT-v2-FullSong snapshot")
    if not args.audio.is_file():
        parser.error(f"{args.audio} is not a file")
    args.out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(sheet))
    from transformers import AutoModel

    # The released adapter over the released encoder: from_pretrained merges
    # the LoRA terms and keeps float32, exactly the reference the gufo HIP
    # port mirrors.
    model = AutoModel.from_pretrained(
        str(sheet), trust_remote_code=True, local_files_only=True,
        base_model_path=str(mert),
    ).eval()

    from audio_sheetsage2 import SAMPLE_RATE, load_audio, slice_audio
    from generation_sheetsage2 import FULL_TASK_PROMPTS

    audio = load_audio(str(args.audio))
    duration = len(audio) / SAMPLE_RATE
    window = float(model.hparams.input_audio_length)

    # The task prefix every window starts from.
    prompts = model.tokenizer.normalize_prompts(FULL_TASK_PROMPTS)
    prefix = model.tokenizer.prompt_prefix(prompts)
    np.save(args.out / "prefix.npy", np.asarray(prefix, dtype=np.int32))

    # The two encoder stages over the one padded window.
    waveform = slice_audio(audio, 0.0, window)[None]
    with torch.inference_mode():
        mel = model.encoder.feature_extractor(waveform)
        np.save(args.out / "mel.npy", mel[0].cpu().numpy())
        memory = model.get_audio_features(waveform).encoder_last_hidden_state
        np.save(args.out / "encoder.npy", memory[0].cpu().numpy())

    # The full official pipeline: windowing, grammar-constrained greedy
    # decoding and the notation export, as infer.py drives it.
    result = model.transcribe(str(args.audio), output_dir=str(args.out),
                              dtype="fp32")
    shutil.copy2(args.audio, args.out / "input.wav")

    (args.out / "meta.json").write_text(json.dumps(dict(
        audio=args.audio.name,
        duration_seconds=duration,
        n_samples=len(audio),
        sample_rate=SAMPLE_RATE,
        window_seconds=window,
        n_prefix=len(prefix),
        n_window_tokens=[len(tokens) for tokens in result["tokens"]],
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=platform.python_version(),
        sheet_snapshot=str(sheet),
        mert_snapshot=str(mert),
    ), indent=2) + "\n")
    print(f"wrote oracles to {args.out} "
          f"({len(result['tokens'][0])} tokens, {duration:.3f}s audio)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
