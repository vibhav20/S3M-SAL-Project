"""Step 05: representational similarity analysis (RSA) -> results/<setting>/rsa*.csv + figs/

Question: does the model's notion of "which words are similar" follow SOUND or MEANING?

For a set of words, every word pair gets three similarity scores:
  speech   cosine of the two words' model vectors (tokens of a word averaged), per layer
  sound    1 - phone edit distance (CMUdict phones, as in step 02)
  meaning  cosine of the two words' GloVe vectors (text embeddings, no spelling information)
Per layer we report the rank (Spearman) correlation of speech with sound and with meaning,
and "partial" versions that hold the other one (and word-duration difference) fixed.
Ceiling = sqrt(split-half reliability) of the speech similarities: the highest correlation ANY
reference could reach, given how noisy the speech similarities are.
Repeated on 5 random word subsets (like the 5 seeds) -> mean and 95% CI.

Outputs:
  results/<setting>/rsa.csv          subset, layer, measure, rho
  results/<setting>/rsa_summary.csv  layer, measure, mean, ci
  figs/<setting>_rsa.png             plain (left) and partial (right) correlations per layer
  figs/<name>.png                    several settings: one row each
Run: python scripts/05_rsa.py --settings hubert-large-ll60k_audio_mean --glove data/glove/glove.6B.300d.txt
"""
import argparse
import sys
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
parser.add_argument("--settings", nargs="+", required=True, help="folder names in feats/")
parser.add_argument("--glove", required=True, help="GloVe .txt file (e.g. glove.6B.300d.txt)")
parser.add_argument("--min_tokens", type=int, default=2, help="only words with at least this many tokens")
parser.add_argument("--subset_size", type=int, default=1500, help="words per subset (1500 -> ~1.1M pairs)")
parser.add_argument("--subsets", type=int, default=5)
parser.add_argument("--name", default="rsa_compare", help="file name of the comparison figure")
parser.add_argument("--redo", action="store_true", help="recompute rsa.csv even if it exists")
args = parser.parse_args()

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
STYLE = {"sound": dict(color="#f47230", marker="o", label="Sound (phones)"),
         "meaning": dict(color="#257de0", marker="x", label="Meaning (GloVe)")}


# ---------------- small statistics helpers ----------------

def ranks(x):
    # Spearman = Pearson correlation of ranks; ties get their average rank
    return pd.Series(x).rank(method="average").values


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def residual(y, controls):
    # what is left of y after a straight-line fit on the controls (+ intercept)
    X = np.column_stack([np.ones(len(y))] + controls)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ coef


def partial_corr(x, y, controls):
    # correlation of x and y with the controls held fixed (all inputs are ranks)
    return corr(residual(x, controls), residual(y, controls))


def upper(matrix):
    # all word pairs (i < j) of a square matrix, as one long vector
    i, j = np.triu_indices(len(matrix), k=1)
    return matrix[i, j]


def cosine_matrix(vectors):
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return unit @ unit.T


# ---------------- inputs ----------------

def load_glove(path, wanted):
    # only the vectors of the words we need (the file has 400k words)
    vectors = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            word, rest = line.split(" ", 1)
            if word in wanted:
                vectors[word] = np.array(rest.split(), dtype=np.float32)
    return vectors


def word_tokens(row_ids):
    # word -> positions of its tokens in the feature array, plus phones and mean duration
    words = pd.read_csv(config.TABLES_DIR / "librispeech_words.csv", index_col="row_id").loc[row_ids]
    words["position"] = np.arange(len(words))
    words["duration"] = words.end - words.start
    return words.groupby("word").agg(positions=("position", list), phones=("phones", "first"),
                                     duration=("duration", "mean"))


def reference_scores(words):
    # sound, meaning and duration difference for all pairs of the given words (rows of `words`)
    phones = [p.split() for p in words.phones]
    n = len(phones)
    sound = np.array([1 - utils.phone_distance(phones[a], phones[b])
                      for a in range(n) for b in range(a + 1, n)], dtype=np.float32)
    meaning = upper(cosine_matrix(np.stack(words.glove.values)))
    duration = upper(np.abs(words.duration.values[:, None] - words.duration.values[None, :]))
    return ranks(sound), ranks(meaning), ranks(duration)


# ---------------- RSA for one setting ----------------

def compute(setting, glove_path):
    out = config.RESULTS_DIR / setting / "rsa.csv"
    if out.exists() and not args.redo:
        print(f"{setting}: using {out}")
        return pd.read_csv(out)

    row_ids, feats = utils.load_features(config.FEATS_DIR / setting)
    words = word_tokens(row_ids)
    words = words[words.positions.str.len() >= args.min_tokens]
    glove = load_glove(glove_path, set(words.index))
    print(f"{setting}: {len(words)} words with >= {args.min_tokens} tokens, "
          f"{len(glove)} in GloVe ({len(words) - len(glove)} dropped)")
    words = words[words.index.isin(glove)].copy()
    words["glove"] = [glove[w] for w in words.index]

    rows = []
    for subset in range(args.subsets):
        chosen = words.sample(n=min(args.subset_size, len(words)), random_state=subset)
        sound, meaning, duration = reference_scores(chosen)
        if subset == 0:
            print(f"  check: sound vs meaning correlation = {corr(sound, meaning):.3f} (should be near 0)")

        # split each word's tokens into two halves for the reliability ceiling
        rng = np.random.default_rng(subset)
        halves = [rng.permutation(p) for p in chosen.positions]
        half_a = [h[:len(h) // 2] for h in halves]
        half_b = [h[len(h) // 2:] for h in halves]

        for layer in range(feats.shape[1]):
            x = feats[:, layer].astype(np.float32)
            average = lambda groups: np.stack([x[g].mean(0) for g in groups])
            speech = ranks(upper(cosine_matrix(average(chosen.positions))))
            r_half = corr(ranks(upper(cosine_matrix(average(half_a)))),
                          ranks(upper(cosine_matrix(average(half_b)))))
            scores = {
                "sound": corr(speech, sound),
                "meaning": corr(speech, meaning),
                "sound_partial": partial_corr(speech, sound, [meaning, duration]),
                "meaning_partial": partial_corr(speech, meaning, [sound, duration]),
                # Spearman-Brown (halves -> all tokens), then sqrt: max correlation with any reference
                "ceiling": float(np.sqrt(max(2 * r_half / (1 + r_half), 0))),
            }
            rows += [dict(subset=subset, layer=layer, measure=m, rho=v) for m, v in scores.items()]
            print(f"  subset {subset} layer {layer}: sound {scores['sound']:.3f} "
                  f"meaning {scores['meaning']:.3f}", end="\r")
        print()

    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"  saved {out}")
    return df


def summarize(df):
    agg = df.groupby(["layer", "measure"]).rho.agg(["mean", "std", "count"]).reset_index()
    t = (agg["count"] - 1).map(lambda dof: T975.get(dof, 1.96))
    agg["ci"] = (t * agg["std"] / np.sqrt(agg["count"])).fillna(0)
    return agg.drop(columns="std")


# ---------------- figures ----------------

def draw(ax, summary, partial, title):
    s = summary.set_index("measure")
    ceiling = s.loc["ceiling"].sort_values("layer")
    ax.plot(ceiling.layer, ceiling["mean"], color="#666666", ls=":", lw=1.5, label="Ceiling (split-half)")
    for kind, st in STYLE.items():
        p = s.loc[kind + ("_partial" if partial else "")].sort_values("layer")
        ax.plot(p.layer, p["mean"], color=st["color"], marker=st["marker"], lw=2, ms=5, label=st["label"])
        ax.fill_between(p.layer, p["mean"] - p.ci, p["mean"] + p.ci, color=st["color"], alpha=0.2, lw=0)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Partial Spearman ρ" if partial else "Spearman ρ")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(alpha=0.3, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def figure(rows, path):
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 3.2 * len(rows)), squeeze=False)
    for i, (label, summary) in enumerate(rows):
        draw(axes[i, 0], summary, False, label)
        draw(axes[i, 1], summary, True, f"{label} (partial)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (3.2 * len(rows))))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  saved {path}")


summaries = []
for setting in args.settings:
    summary = summarize(compute(setting, args.glove))
    summary.to_csv(config.RESULTS_DIR / setting / "rsa_summary.csv", index=False)
    mean = summary.pivot(index="layer", columns="measure", values="mean")
    print(f"  {setting}: sound > meaning in {(mean.sound > mean.meaning).sum()}/{len(mean)} layers, "
          f"partial in {(mean.sound_partial > mean.meaning_partial).sum()}/{len(mean)}")
    figure([(setting, summary)], config.FIGS_DIR / f"{setting}_rsa.png")
    summaries.append((setting, summary))

if len(summaries) > 1:
    figure(summaries, config.FIGS_DIR / f"{args.name}.png")
