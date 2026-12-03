# S3M-SAL-Project

Reproduction of [*Self-Supervised Speech Representations are More Phonetic than Semantic*](https://arxiv.org/abs/2406.08619) (Interspeech 2024) for CL2.405 Speech Analysis and Linguistics.

We test whether self-supervised speech models (HuBERT-large, HuBERT-base, WavLM-large) place words that **sound alike** closer together than words that **mean the same**. We do this with layer-wise cosine similarity of word pairs and with Representational Similarity Analysis (RSA).

## 1. Environment setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download the data (LibriSpeech dev/test-clean, word alignments, WordNet) into `data/`:

```bash
bash scripts/00_download_data.sh
```

For RSA you also need GloVe vectors: download [glove.6B.zip](https://nlp.stanford.edu/data/glove.6B.zip) and put `glove.6B.300d.txt` in `data/glove/`.

## 2. Training

None. The models are pre-trained Hugging Face checkpoints, used frozen. We only extract their hidden states.

## 3. Inference (data + feature extraction)

```bash
python scripts/01_clean_data.py       # word table -> tables/librispeech_words.csv
python scripts/02_build_pairs.py      # 5 pair types for 5 seeds + 5 speakers -> tables/
python scripts/03_extract_features.py --slicing audio --poolings mean center centroid
python scripts/03_extract_features.py --slicing feature
```

- Step 02 is optional: its outputs are committed (`tables/pairs.zip`).
- Step 03 writes `feats/<model>/<setting>/`. It needs a GPU; [notebooks/colab_extract.ipynb](notebooks/colab_extract.ipynb) runs it on Colab.
- Add `--model hubert-base` or `--model wavlm-large` for the other models (default: HuBERT-large).
- Add `--formula authors` to reproduce the authors' frame indexing, and `--limit 20` for a quick test.

## 4. Evaluation

**Layer-wise similarity** (mean ± 95% CI over 5 seeds and over 5 speakers, raw and normalised):

```bash
python scripts/04_similarity.py --settings audio_mean feature_mean --name fig1_slicing
python scripts/04_similarity.py --settings audio_mean audio_center audio_centroid --name fig2_pooling
python scripts/04_similarity.py --model wavlm-large --settings audio_mean feature_mean --name fig1_slicing
```

**RSA** (Spearman ρ of the model's similarities with sound and with meaning, per layer):

```bash
python scripts/05_rsa.py --settings hubert-large-ll60k/audio_mean --glove data/glove/glove.6B.300d.txt
```

Results are saved as CSV files in `results/` and as figures in `figs/`.

## Project layout

```
config.py, utils.py   paths, settings and shared helpers
scripts/              pipeline steps 00-05
tables/               word table, samples, pairs
figs/                 all figures
```
