"""Step 03: model features for every sampled word token -> feats/<model>/<setting>/part_XXX.npz
One folder per model (hubert-large-ll60k, hubert-base-ls960, wavlm-large); inside it one setting
= slicing + pooling (+ "_authors" for the authors' frame formula), e.g. feats/wavlm-large/audio_mean.
Each part = a group of utterances: row_ids (n,) and feats (n, layers, dim) in float16.
Several poolings come from the same model pass, so asking for all three costs one run.
Finished parts are skipped, so after a disconnect just run the same command again.
Run: python scripts/03_extract_features.py --slicing audio --poolings mean center centroid
     python scripts/03_extract_features.py --slicing feature                    (fixed frame formula)
     python scripts/03_extract_features.py --slicing feature --formula authors  (authors' formula)
     add --limit 20 for a quick test on 20 utterances (saved under a separate "_limit20" setting)
     add --model hubert-base or --model wavlm-large for the other models (default hubert-large);
     a full Hugging Face id also works. Short names: config.MODELS.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

import config
import utils

parser = argparse.ArgumentParser()
parser.add_argument("--slicing", required=True, choices=["audio", "feature"])
parser.add_argument("--formula", default="fixed", choices=["fixed", "authors"], help="time -> frame (feature slicing only)")
parser.add_argument("--poolings", nargs="+", default=["mean"], choices=["mean", "center", "centroid"])
parser.add_argument("--model", default=config.MODEL,
                    help=f"short name ({', '.join(config.MODELS)}) or Hugging Face id")
parser.add_argument("--utts_per_part", type=int, default=250)
parser.add_argument("--limit", type=int, default=None, help="only the first N utterances (quick test)")
args = parser.parse_args()
args.model = config.model_id(args.model)
model_dir = config.FEATS_DIR / config.model_dir(args.model)

device = "cuda" if torch.cuda.is_available() else "cpu"

# one output folder per pooling
out_dirs = {}
for pooling in args.poolings:
    setting = f"{args.slicing}_{pooling}"
    if args.slicing == "feature" and args.formula == "authors":
        setting += "_authors"
    if args.limit:
        setting += f"_limit{args.limit}"
    out_dirs[pooling] = model_dir / setting
    out_dirs[pooling].mkdir(parents=True, exist_ok=True)

# every token any sample needs, each once, grouped by utterance
samples = [pd.read_csv(p, index_col="row_id") for p in sorted(config.TABLES_DIR.glob("sample_*.csv"))]
tokens = pd.concat(samples)
tokens = tokens[~tokens.index.duplicated()].sort_values(["utt_id", "start"])
utt_ids = list(tokens.utt_id.unique())
if args.limit:
    utt_ids = utt_ids[:args.limit]
    tokens = tokens[tokens.utt_id.isin(utt_ids)]
words_by_utt = dict(list(tokens.groupby("utt_id")))
parts = [utt_ids[i:i + args.utts_per_part] for i in range(0, len(utt_ids), args.utts_per_part)]
print(f"{args.model} -> {model_dir}")
print(f"{list(out_dirs.values())[0].name} (+{len(out_dirs) - 1} more poolings): "
      f"{len(tokens)} tokens, {len(utt_ids)} utterances, {len(parts)} parts, device {device}")

for pooling, out_dir in out_dirs.items():
    with open(out_dir / "info.txt", "w") as f:
        f.write(f"model={args.model}\nslicing={args.slicing}\npooling={pooling}\n"
                f"formula={args.formula if args.slicing == 'feature' else '-'}\ntokens={len(tokens)}\n")

extractor, model = utils.load_model(args.model, device)

for p, part_utts in enumerate(parts):
    name = f"part_{p:03d}.npz"
    if all((d / name).exists() for d in out_dirs.values()):
        print(f"part {p:03d} already done, skipping")
        continue

    start_time = time.time()
    row_ids = []
    feats = {pooling: [] for pooling in args.poolings}
    for utt_id in part_utts:
        words = words_by_utt[utt_id]
        audio = utils.load_audio(str(config.DATA_DIR / words.audio_path.iloc[0]))

        if args.slicing == "feature":
            # whole utterance once, then cut each word's frames out
            layers = utils.run_model(audio, extractor, model, device)
            for row in words.itertuples():
                start_f = utils.time_to_frame(row.start, layers.shape[1], args.formula)
                end_f = utils.time_to_frame(row.end, layers.shape[1], args.formula)
                for pooling in args.poolings:
                    feats[pooling].append(utils.word_features(layers, start_f, end_f, pooling))
                row_ids.append(row.Index)
        else:
            # each word's audio clip on its own
            for row in words.itertuples():
                clip = utils.cut_audio(audio, row.start, row.end)
                layers = utils.run_model(clip, extractor, model, device)
                for pooling in args.poolings:
                    feats[pooling].append(utils.word_features(layers, 0, layers.shape[1] - 1, pooling))
                row_ids.append(row.Index)

    for pooling, out_dir in out_dirs.items():
        np.savez(out_dir / name, row_ids=np.array(row_ids), feats=np.array(feats[pooling], dtype=np.float16))
    print(f"part {p:03d}: {len(row_ids)} tokens in {time.time() - start_time:.0f}s")

print("done:", *out_dirs.values(), sep="\n  ")
