"""Step 04: layer-wise cosine similarity of word pairs -> results/<model>/<setting>/ + figs/<model>/
For every run (seed0-4, spk*) and every layer:
  cosine of each token pair -> mean per word pair (so frequent words count once, as the authors do)
  -> mean over word pairs of each pair type.
Then mean and 95% confidence interval over the 5 seeds (or the 5 speakers), raw and normalized
(normalized = minus the random-pair similarity of the same run and layer).

Outputs (<model> = folder name, e.g. hubert-large-ll60k, hubert-base-ls960, wavlm-large):
  results/<model>/<setting>/similarity.csv        run, layer, pair_type, sim, word_pairs   (reused if present)
  results/<model>/<setting>/summary_<group>.csv   layer, pair_type, kind (raw/norm), mean, ci
  figs/<model>/<setting>_<group>.png              raw + normalized curves (group = seeds or speakers)
  figs/<model>/<name>.png                         with several settings: one row per setting (paper Fig 1 / 2)
Run: python scripts/04_similarity.py --settings audio_mean
     python scripts/04_similarity.py --settings audio_mean feature_mean --name fig1_slicing
     python scripts/04_similarity.py --model wavlm-large --settings audio_mean feature_mean --name fig1_slicing
"""
import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import config
import utils

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=config.MODEL,
                    help=f"short name ({', '.join(config.MODELS)}) or Hugging Face id")
parser.add_argument("--settings", nargs="+", required=True, help="folder names in feats/<model>/, e.g. audio_mean")
parser.add_argument("--name", default=None, help="file name of the comparison figure (several settings)")
parser.add_argument("--redo", action="store_true", help="recompute similarity.csv even if it exists")
args = parser.parse_args()
MODEL = config.model_dir(args.model)            # e.g. "wavlm-large"
FEATS = config.FEATS_DIR / MODEL
RESULTS = config.RESULTS_DIR / MODEL
FIGS = config.FIGS_DIR / MODEL

PAIR_TYPES = ["random", "synonym", "homophone", "same_speaker", "same_word"]
LABELS = {"random": "Random", "synonym": "Synonym", "homophone": "Near homophone",
          "same_speaker": "Same speaker", "same_word": "Same word"}
# fixed colour per pair type + a marker each, so the lines stay distinguishable without colour
STYLE = {"random": dict(color="#666666", ls=":", marker=None),
         "synonym": dict(color="#257de0", ls="-", marker="x"),
         "homophone": dict(color="#f47230", ls="-", marker="o"),
         "same_speaker": dict(color="#00b894", ls="-", marker="+"),
         "same_word": dict(color="#f2a600", ls="-", marker="^")}
GROUPS = {"seeds": "seed", "speakers": "spk"}   # group name -> run name prefix
CHUNK = 50_000
# two-sided 95% t quantiles by degrees of freedom (5 runs -> 4); avoids a scipy dependency
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ensure_pairs():
    # pairs_*.csv are gitignored; the committed tables/pairs.zip holds the same files
    if any(config.TABLES_DIR.glob("pairs_*.csv")):
        return
    with zipfile.ZipFile(config.TABLES_DIR / "pairs.zip") as z:
        for member in z.namelist():
            if member.endswith(".csv"):
                (config.TABLES_DIR / Path(member).name).write_bytes(z.read(member))
    print("unzipped tables/pairs.zip")


def load_runs(row_ids):
    # every pairs_<run>.csv -> token positions in the feature array + one code per word pair
    position = pd.Series(np.arange(len(row_ids)), index=row_ids)
    runs = {}
    for path in sorted(config.TABLES_DIR.glob("pairs_*.csv")):
        pairs = pd.read_csv(path)
        left = position.reindex(pairs.left_row).values
        right = position.reindex(pairs.right_row).values
        if np.isnan(left).any() or np.isnan(right).any():
            sys.exit(f"{path.name}: some tokens have no features (was step 03 run with --limit?)")
        word_pair = pairs.groupby(["pair_type", "left_word", "right_word"], sort=False).ngroup().values
        pair_type = pairs.groupby(word_pair).pair_type.first().values   # type of each word pair
        runs[path.stem.replace("pairs_", "")] = dict(
            left=left.astype(int), right=right.astype(int), word_pair=word_pair, pair_type=pair_type)
    return runs


def compute(setting):
    out = RESULTS / setting / "similarity.csv"
    if out.exists() and not args.redo:
        print(f"{setting}: using {out}")
        return pd.read_csv(out)

    row_ids, feats = utils.load_features(FEATS / setting)
    runs = load_runs(row_ids)
    print(f"{setting}: {feats.shape[0]} tokens, {feats.shape[1]} layers, {len(runs)} runs")

    rows = []
    for layer in range(feats.shape[1]):
        x = feats[:, layer].astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)        # unit vectors: dot product = cosine
        for run, r in runs.items():
            cos = np.empty(len(r["left"]), np.float32)
            for s in range(0, len(cos), CHUNK):
                cos[s:s + CHUNK] = np.einsum("ij,ij->i", x[r["left"][s:s + CHUNK]], x[r["right"][s:s + CHUNK]])
            per_word_pair = np.bincount(r["word_pair"], cos) / np.bincount(r["word_pair"])
            per_type = pd.Series(per_word_pair).groupby(r["pair_type"]).agg(["mean", "size"])
            for pair_type, (sim, n) in per_type.iterrows():
                rows.append(dict(run=run, layer=layer, pair_type=pair_type, sim=sim, word_pairs=int(n)))
        print(f"  layer {layer} done", end="\r")

    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n  saved {out}")
    return df


def summarize(df, prefix):
    # mean and 95% CI over runs, raw and normalized (minus random of the same run and layer)
    wide = df[df.run.str.startswith(prefix)].pivot_table(index=["run", "layer"], columns="pair_type", values="sim")
    if wide.empty:
        return None
    parts = []
    for kind, table in [("raw", wide), ("norm", wide.sub(wide["random"], axis=0))]:
        long = table.stack().rename("sim").reset_index()
        agg = long.groupby(["layer", "pair_type"]).sim.agg(["mean", "std", "count"]).reset_index()
        t = (agg["count"] - 1).map(lambda dof: T975.get(dof, 1.96))
        agg["ci"] = (t * agg["std"] / np.sqrt(agg["count"])).fillna(0)
        agg["kind"] = kind
        parts.append(agg.drop(columns="std"))
    return pd.concat(parts)


def draw(ax, summary, kind, title):
    s = summary[summary.kind == kind]
    for pair_type in PAIR_TYPES:
        p = s[s.pair_type == pair_type].sort_values("layer")
        if p.empty:
            continue
        st = STYLE[pair_type]
        ax.plot(p.layer, p["mean"], color=st["color"], ls=st["ls"], marker=st["marker"],
                lw=2 if st["marker"] else 1.5, ms=5, label=LABELS[pair_type])
        ax.fill_between(p.layer, p["mean"] - p.ci, p["mean"] + p.ci, color=st["color"], alpha=0.2, lw=0)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Norm. cos. sim." if kind == "norm" else "Cos. sim.")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(alpha=0.3, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def figure(rows, path):
    # rows: list of (label, summary); columns: raw, normalized
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 3.2 * len(rows)), squeeze=False)
    for i, (label, summary) in enumerate(rows):
        draw(axes[i, 0], summary, "raw", label)
        draw(axes[i, 1], summary, "norm", f"{label} (Norm.)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (3.2 * len(rows))))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  saved {path}")


def report(summary, label):
    # one-line check of the paper's main claim on the normalized seed curves
    norm = summary[summary.kind == "norm"].pivot(index="layer", columns="pair_type", values="mean")
    above = (norm["homophone"] > norm["synonym"]).sum()
    print(f"  {label}: near homophone > synonym in {above}/{len(norm)} layers "
          f"(mean norm. sim. {norm['homophone'].mean():.3f} vs {norm['synonym'].mean():.3f})")


ensure_pairs()
seed_summaries = []
for setting in args.settings:
    df = compute(setting)
    for group, prefix in GROUPS.items():
        summary = summarize(df, prefix)
        if summary is None:
            continue
        summary.to_csv(RESULTS / setting / f"summary_{group}.csv", index=False)
        report(summary, f"{MODEL} {setting} ({group})")
        figure([(f"{MODEL} {setting} ({group})", summary)], FIGS / f"{setting}_{group}.png")
        if group == "seeds":
            seed_summaries.append((f"{MODEL} {setting}", summary))

if len(seed_summaries) > 1:
    figure(seed_summaries, FIGS / f"{args.name or 'compare'}.png")
