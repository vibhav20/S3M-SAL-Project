# Methods and caveats

How we build the word table and the word pairs (steps 01–02), what we copied from the
authors' code ([juice500ml/phonetic_semantic_probing](https://github.com/juice500ml/phonetic_semantic_probing)),
and the known weak spots. Numbers are from our run (seed 0 unless stated).

## 1. Data

| Source | Used for |
|---|---|
| LibriSpeech dev-clean + test-clean (80 speakers, ~10.8 h) | the spoken words |
| TextGrid alignments (Lugosch, Zenodo 2619474) | start/end time of every word |
| CMU Pronouncing Dictionary (`cmudict==1.0.15` pip package) | how a word sounds (phones) |
| WordNet (via NLTK 3.8.1) | what a word means (synonyms) |

CMUdict comes from the pip package (as in the authors' code), not the `cmudict-0.7b` file
linked in the proposal. It is the newer, maintained version of the same dictionary.

Sample of . trans . txt data in LibriSpeech:
	6241-66616-0000 BUT THIS POWER OF DISCERNMENT WAS DENIED THEM AND ONLY IN AFTER YEARS ...
	The ID 6241-66616-0000 means speaker 6241, chapter 66616, utterance 0000, and it matches the .flac audio file name.
BUT this is not directly used anywhere, we use the Textgrid files from the alignments folder itself to get the words used and their timestamps!

## 2. Word table (`scripts/01_clean_data.py`)

It keeps one row per spoken word from the `words` tier of every TextGrid. 
A word is kept only if:
1. it is in CMUdict, and
2. WordNet gives it at least one synonym.

Phones = the **first** CMUdict pronunciation with stress digits removed (`D AO1 G` → `D AO G`).

Result: tables/librispeech_words.csv where we have words from TextGrid along with their Phones and synonyms 
(and other metadata columns like start, end, file, speaker etc)

Statistics:
70,746 words in this csv file(9,788 distinct words, 80 speakers), 36,281 words were dropped . 
Dropped words include silences, `<unk>` (words the aligner did not know) and words with no WordNet entry (many names, and
function words like "the", "of", "and").

## 3. Phonetic distance Calcuation:

Edit distance (insertions, deletions, substitutions) between two phone sequences, divided by
the length of the longer one. 0 = identical pronunciation, 1 = nothing in common.

- dog `D AO G` vs dig `D IH G` → 1 substitution / 3 = **0.33**
- dog vs puppy `P AH P IY` → **1.00**

**Threshold 0.4.** Only 0.16% of *random word pairs* fall at or below 0.4; 0.4 is the 0.1th
percentile of random-pair distances (`notebooks/01_inspect_pairs.ipynb`). So ≤ 0.4 means "far more
alike than chance".

## 4. Word maps (`scripts/02_build_pairs.py`)
Input: tables/librispeech_words.csv and config file->phone_threshold, seed value, speaker id, sample size 

Workflow:
1) pick sample size worth random rows (seed value) from librispeech_words.csv
Samples picked, gets saved directly as sample_seed0.csv. Now,
2) build_synonym_map: word → its synonyms that are in the sample AND sound different (> 0.4)
3) build_homophone_map: word → sample words that sound alike (0 < d ≤ 0.4) AND aren't synonyms
Mapping done, these are stored as dictionaries: 
synonym_map   = {"one": {"i", "single"}, "ability": {"power", ...}, ...}   # word → set of words
homophone_map = {"broad": {"bread", ...}, "bound": {"drowned", ...}, ...}
then  wordmap_seed0.csv stores one rows of data with (word, other_word) as columns which makes this a one to one mapping.
word_map_seed file is only as a checkpoint, the code uses dictionary directly for any further usecase from here:

4) make token pairs: (A,B are pairs from wordmap_seed0)
	synonym_pairs(sample, synonym_map)       every token of A × every token of each synonym B
	homophone_pairs(sample, homophone_map)   every token of A × every token of each sound-alike B
	random_pairs(sample)                     shuffle all 10,000 tokens, pair each with its partner
	same_speaker_pairs(sample)               shuffle within each speaker, pair each with its partner
	same_word_pairs(sample)                  shuffle within each word, pair each with its partner

all these 5 lists combine repping one row per pair, with a pair_type column and gets saved as: pairs_seed0.csv;
(seed 0 → sample_seed0 → dictionaries for seed 0 → pairs_seed0)

Built per run, from a sample of word tokens:
- **seed runs (0–4):** 10,000 random tokens from the whole table (~3,300 distinct words);
- **speaker runs (5142, 2412, 6313, 1580, 2277):** all tokens of one speaker (~1,100 tokens).

for the distinct words in the sample:
- **Synonyms:** WordNet synonyms that are also in the sample **and sound different**
  (distance > 0.4). Example: poor – miserable (1.00).
- **Near-homophones:** words in the sample that **sound alike** (0 < distance ≤ 0.4) **and are not
  synonyms** (in either direction). Example: broad – bread (0.25).

## 5. The five pair types

Each pair is two word tokens (two separate audio clips).

| Pair type | Built how | Why we need it |
|---|---|---|
| random | shuffle all tokens, pair each with its shuffled partner | baseline: how similar any two words are |
| synonym | each token with every token of its synonyms | same meaning, different sound |
| near-homophone | each token with every token of its near-homophones | similar sound, different meaning |
| same speaker | shuffle within each speaker | how much the voice alone makes words look similar |
| same word | shuffle within each word | upper bound: the same word said twice |

Shuffles use a fixed seed (42), like the authors' code.

### Why the same-speaker data?

The speaker shows up in the experiments in two ways:

1. **Same-speaker pairs (in the seed runs).** Two *different* words from the *same* speaker.
   The model also encodes who is talking (voice, microphone, recording). If two words from the
   same person already look similar, a high similarity for synonyms or near-homophones could
   just be a speaker effect. This pair type tells us how big that effect is, so the
   phonetic/semantic comparison can be read relative to it.
2. **Single-speaker runs (paper Sec. 3.5).** Every word comes from one speaker, so the voice is
   held fixed and speaker differences cannot explain any result. If near-homophones are still
   closer than synonyms here, the finding is about sound vs. meaning, not about who spoke.
   These runs have no same-speaker pair type, since every pair is from the same speaker.

## 6. Output tables and how they connect

```
librispeech_words.csv     every usable spoken word (70,746 rows), with phones + synonyms
        │  seed picks 10,000 rows (or: all rows of one speaker)
        ▼
sample_{run}.csv          a subset of librispeech_words.csv, same columns, same row_ids
        │  compare the distinct words in the sample (no randomness here)
        ▼
wordmap_{run}.csv         which WORDS are related:  "ability ~ power"  (synonym)
        │  expand every related word pair into all its audio clips, add the other 3 types
        ▼
pairs_{run}.csv           which CLIPS to compare:   row 45168 ("i") vs row 42608 ("one")
```

`{run}` is `seed0` … `seed4` or `spk5142`, `spk2412`, ….

| Table | Step | One row is | Randomness | Example |
|---|---|---|---|---|
| `librispeech_words.csv` | 01 | one spoken word token (a word at one moment in one recording) | none | "i", speaker 237, 1.89–2.00 s of 237-126133-0022 |
| `sample_{run}.csv` | 02 | a token picked for this run | **the seed** chooses the 10,000 tokens | same columns and `row_id` as the word table |
| `wordmap_{run}.csv` | 02 | two related **words** | none: same sample → same word map | `ability, power, synonym`; `abashed, attached, homophone` |
| `pairs_{run}.csv` | 02 | two **audio clips** to compare (by `row_id`) | shuffles for random / same-speaker / same-word (seed 42) | `synonym, 45168, 42608, i, one` |

- **`row_id`** is the permanent ID of a token in `librispeech_words.csv`; every later table refers
  to tokens by it, so a pair can always be traced back to its audio file and start/end time.
- **Why sample?** Feature extraction runs on 10k clips instead of 70k, and 5 seeds give 5
  independent samples, so results are reported as a mean over seeds rather than one lucky draw.
- **Word map vs. pairs.** The word map only says which *words* are related. A word occurs many
  times in the sample (different sentences and speakers), so one word-map row expands into many
  clip pairs: "i ~ one" becomes every *i* clip × every *one* clip. Hence ~7k synonym word pairs
  but ~236k synonym clip pairs per seed.
- **Pair files in git.** The 10 `pairs_*.csv` (73 MB) are gitignored; a zipped copy,
  `tables/pairs.zip` (14 MB), is committed. Unzip from the project root with
  `unzip tables/pairs.zip`, or regenerate with `python scripts/02_build_pairs.py`. If the pairs
  are ever rebuilt, refresh the zip: `rm tables/pairs.zip && zip -9 tables/pairs.zip tables/pairs_*.csv`.
- **Pair types without a word map** come straight from the sample: random (shuffle all tokens),
  same speaker (shuffle within each speaker), same word (shuffle within each word).

How the next steps use them:

- **Features (step 03):** for every row of `sample_{run}.csv`, cut `audio_path` from `start` to
  `end`, run the model, save one vector per layer under its `row_id`.
- **Similarity (step 04):** for every row of `pairs_{run}.csv`, look up both vectors by `row_id`,
  compute cosine similarity per layer, average per word pair, then per pair type.

## 7. Features (`scripts/03_extract_features.py`, run on Colab)

Model: HuBERT-large (`facebook/hubert-large-ll60k`): CNN encoder (one frame per 20 ms) followed by
24 Transformer layers, 1024-dim. With `output_hidden_states=True` it returns 25 layers
(transformer input + each layer's output).

- **Which tokens:** the union of all sample files (40,333 tokens from 5,239 utterances). Each
  token is extracted once and every seed/speaker run looks its vectors up by `row_id`.
- **Audio slicing:** cut the word's samples (`start`–`end`) out of the recording and run the model
  on that clip alone; average all its frames, per layer.
- **Feature slicing:** run the model on the whole recording once; convert each word's start/end
  time to frame numbers and average those frames (inclusive), per layer.
- **Output:** `feats/<setting>/part_XXX.npz`, one part per 250 utterances, holding `row_ids` and
  `feats` of shape (n, 25, 1024) in float16. Parts are skipped if they exist, so a run resumes
  after a disconnect.
- Audio is loaded with `librosa` at 16 kHz mono (as in the authors' code); the model's own
  feature extractor normalizes each input (each word clip separately for audio slicing).
  One input at a time, no padding.

**Both slicings use the same forced-alignment timestamps**; they differ only in what the timestamp
indexes into:

| | Input to the model | How the timestamp is used |
|---|---|---|
| **Audio slicing** | only the word's clip | seconds → **audio samples**: `t × 16000` (16,000 samples/s). Cut those samples, run the model, keep all output frames. |
| **Feature slicing** | the whole utterance | run the model once, then seconds → **output frames**: `t × 50` (one frame per 320 samples = 20 ms). Keep the frames between the word's start and end. |

The seconds → frames conversion is the only extra step in feature slicing, and it is where the
authors' formula differs (see "Frame formula" below and section 9). Two details:

- Frame boundaries are approximate: each frame summarizes ~25 ms of audio, spaced 20 ms apart, and
  we round down at both ends, so a word may be off by up to one frame (20 ms), small compared with
  alignment error and a typical word (~330 ms, ~16 frames).
- In feature slicing the word's frames are not "only the word": through self-attention each frame
  also carries context from the rest of the utterance. That context is exactly what the
  audio-vs-feature comparison is about.

| Setting folder | Slicing | Pooling | Frame formula |
|---|---|---|---|
| `hubert-large-ll60k_audio_{mean,center,centroid}` | audio | each | (not used) |
| `hubert-large-ll60k_feature_{mean,center,centroid}` | feature | each | fixed: `int(t × 16000) // 320` (50 frames/s) |
| `hubert-large-ll60k_feature_mean_authors` | feature | mean | authors': `int(t / 2 × 16000) // 320` (25 frames/s) |

All poolings of one slicing come from the same model pass (`--poolings mean center centroid`):
pooling is cheap arithmetic on the layer outputs, so asking for three costs one run.

**Frame formula (`--formula`).** HuBERT produces 50 frames per second, but the authors'
`extract_features.py` divides the time by 2 before converting, so a word at 4.0 s is read from
frames around 2.0 s. This looks like a bug that affects only feature slicing (audio slicing uses
all frames of the clip). We run both: `fixed` as our main version, `authors` to reproduce their
Figure 1 and see whether the "squashing" of feature-sliced representations survives the fix.

**Normalized vs. unnormalized** (paper Fig. 1) is not a feature setting: the same similarities
are plotted raw and with the random-pair similarity of the same layer subtracted.

## 8. Similarity (`scripts/04_similarity.py`)

For every run (seed0–4, spk×5) and every layer, as in the authors'
`generate_layerwise_figures_seeds.py`:

1. cosine similarity of each token pair;
2. mean per **word pair** (`pair_type`, `left_word`, `right_word`), so as–a counts once (caveat 6);
3. mean over the word pairs of each pair type → one number per run, layer and pair type
   (`results/<setting>/similarity.csv`);
4. mean and 95% t-interval over the 5 seed runs (and, separately, the 5 speaker runs)
   → `summary_seeds.csv` / `summary_speakers.csv`;
5. **normalized** = minus the random-pair value of the same run and layer, then step 4.

**Seed vs. speaker figures** (`<setting>_seeds.png` / `<setting>_speakers.png`): same features and
method, different tokens per run, so the 5 runs and the shaded band mean different things.

| | Seeds (main result) | Speakers (paper Fig. 5) |
|---|---|---|
| One run | 10,000 random tokens from all 80 speakers | all ~1,100 tokens of one speaker (5142, 2412, 6313, 1580, 2277) |
| Pairs | usually two different voices | always the same voice |
| Band shows | variation from which words are sampled | variation from speaker to speaker (wider) |
| Question | are near homophones closer than synonyms? | is that caused by voice? (voice is held constant) |

Expected: the same ordering in both (the paper: "nearly identical, although the variance is
higher"). In the speaker runs the raw random line is higher (shared voice; normalization removes
it) and the same-speaker line is not meaningful, since every pair is from one speaker.
In short: *seeds test robustness to which words are sampled; speaker runs test whether the effect is
driven by speaker voice.*

## 9. Finding: the feature-slicing "squash" comes from the frame formula

Figure: `figs/fig1b_frame_formula.png` (top: our formula, bottom: the authors').

**What the paper says (Sec. 3.1, Fig. 1 bottom).** With feature slicing all five pair types get
nearly the same similarity ("squashed"); the paper attributes this to the transformer mixing in
context from the whole utterance, and uses audio slicing for everything after that.

**What we see.**

| | Raw curves | Normalized range | Near homophone vs. synonym (norm., mid layers) |
|---|---|---|---|
| Authors' formula | five lines on top of each other | 0 – 0.04 | ≈ 0.035 vs ≈ 0.027 |
| Fixed formula | clearly separated | 0 – 0.53 | ≈ 0.10 vs ≈ 0.04 |

The authors' formula reproduces their Figure 1 (bottom) almost exactly; with the fixed formula the
squash disappears. Model, audio, words and pairs are identical: only the pooled frames differ.

**Why halving the time squashes the curves.** HuBERT gives one frame per 20 ms (frame = 50·t).
The authors' code reads frame 25·t, i.e. the frames at *half* the word's time, and over half its
duration. A word at 4.0–4.3 s is read from 2.0–2.15 s, which is some earlier word.
Measured on our 40,333 tokens:

- only **2.2%** of tokens have *any* overlap between the halved span and their own word
  (overlap needs `end > 2·start`, i.e. essentially the first word of an utterance);
- on average **0.7%** of the pooled frames belong to the word itself;
- the median shift is **1.7 s** back (> 1 s for 68% of tokens), several words earlier.

So almost every "word vector" encodes a *different, unrelated* word. A synonym pair, a
near-homophone pair and a same-word pair then all compare two arbitrary chunks of speech, i.e.
they behave like random pairs, and every curve collapses onto the random baseline. This is label
noise, not representations becoming alike: the random line itself is at a similar level in both
versions (raw ≈ 0.5–0.85), only the *gaps* between pair types vanish.

The small gaps that remain (0.02–0.04) come from what still leaks through: the ~2% of tokens that
overlap their own word, and context, since each transformer frame carries some information about
the rest of the utterance (including the true word). **Same speaker** starts high and drops after
layer 6 because two words of one speaker often come from the same utterance, so their halved
spans fall in the same stretch of audio, and early layers mostly encode voice and recording
conditions.

**Is it really a bug?** We believe so but cannot be certain it was not intended: the authors'
own code comment says frames are 20 ms, HuBERT (and Whisper's encoder) output 50 frames/s, and in
our runs the number of frames equals duration × 50. We call it "an apparent bug in the frame
indexing".

**What changes.**

- The paper's Sec. 3.1 conclusion does not hold: with correct indexing, feature-sliced
  representations separate the pair types *more* clearly than audio-sliced ones (normalized gaps
  ~3–10× larger). A plausible reason: HuBERT is trained on whole utterances, so a 0.3 s isolated
  clip is unusual input, while in-context frames are what the model normally produces.
- The paper's **main claim gets stronger**: in corrected feature slicing near homophones (≈ 0.1)
  are far above synonyms (≈ 0.04), which are barely above random.
- Audio slicing (used for the paper's Figs. 2, 3, 5) never uses the formula, so those results are
  unaffected; ours match them.

## 10. Representational similarity analysis (`scripts/05_rsa.py`)

### What RSA is

Representational similarity analysis (RSA; Kriegeskorte et al., 2008, from neuroscience; used for
speech and text models e.g. by Chrupała & Alishahi, ACL 2019) compares two representation spaces
by **which items each one treats as similar**, instead of comparing the vectors themselves:

1. take a set of items (here: words);
2. in each space, compute the similarity of every pair of items;
3. correlate the two lists of pair similarities with a **rank (Spearman) correlation**.

A high correlation means the two spaces *order* the pairs the same way. Because only ranks matter,
the spaces may have different dimensions (HuBERT 1024, GloVe 300) and completely different cosine
scales (HuBERT random pairs ≈ 0.95, GloVe ≈ 0.1–0.3, see anisotropy), which is why raw cosines
from two models must not be compared directly. Like the paper's own analysis, RSA needs no
training (unlike probing or CCA).

**Why add it to the paper's analysis.** Step 04 tests two hand-picked groups (near homophones,
synonyms) defined by a 0.4 threshold and a WordNet list. RSA asks the same question (sound or
meaning?) on **all** word pairs with **continuous** scores, so it does not depend on our
thresholds, on WordNet's odd senses, or on picking extreme pairs.

### How it is implemented

| Item | Choice |
|---|---|
| Words | the 7,440 distinct words among the 40,333 extracted tokens; only the **3,716 with ≥ 2 tokens** (cleaner average + needed for the ceiling) that are also in GloVe |
| Word vector (speech) | mean of the word's token vectors, per layer (audio slicing, mean pooling) |
| Pairs | **not** `pairs_*.csv`: 5 random subsets of 1,500 words (like the 5 seeds), all pairs within a subset (~1.1M pairs) |
| Speech similarity | cosine of the two word vectors, per layer |
| Sound similarity | 1 − phone edit distance (same CMUdict phones and distance as step 02) |
| Meaning similarity | cosine of **GloVe** (`glove.6B.300d`) vectors. GloVe treats each word as one unit, so it has no spelling information; fastText (built from letter n-grams) would leak spelling ≈ sound into "meaning" |
| Main numbers | per layer: Spearman ρ(speech, sound) and ρ(speech, meaning) |
| Partial ρ | the same with the other reference **and** the word-duration difference held fixed (ranks regressed on the controls, residuals correlated) |
| Ceiling | split each word's tokens into two halves, correlate the two halves' speech similarities, Spearman-Brown correction, then √: the highest ρ any reference could reach given the noise in the speech similarities |
| Uncertainty | mean and 95% t-interval over the 5 word subsets |

Checks printed by the script: number of words dropped (not in GloVe) and ρ(sound, meaning) between
the two references. HuBERT-large run: **ρ(sound, meaning) = −0.007**, so the two references are
independent and measure different things.

Outputs: `results/<setting>/rsa.csv`, `rsa_summary.csv`; figure `figs/RSA.png`
(script name: `figs/<setting>_rsa.png`). Tested beforehand on synthetic features that encode only
phones: it recovered ρ(sound) ≈ 0.43 and ρ(meaning) ≈ 0.

### Results (HuBERT-large, audio slicing, mean pooling)

| | Layer 0 | Middle layers (≈ 9–12) | Layers 16–19 | Layer 24 |
|---|---|---|---|---|
| ρ(speech, sound) | ≈ 0.19 | ≈ 0.25 (peak) | ≈ 0.18 (dip) | ≈ 0.26 |
| ρ(speech, meaning) | ≈ 0.09 | ≈ 0.02 | ≈ −0.02 | ≈ 0 |
| Ceiling | ≈ 0.85 | ≈ 0.90 | ≈ 0.80 | ≈ 0.87 |

The partial correlations are almost identical to the plain ones. The 5 word subsets agree closely,
e.g. at layer 24 ρ(sound) = 0.255–0.264 and ρ(meaning) = −0.012 to 0.007 across subsets.

### What the results mean

1. **Sound is above meaning in every layer; meaning is essentially absent.** From the middle layers
   on, ρ(meaning) is ≈ 0, also in the late layers where one might expect semantics to emerge. This is
   the paper's conclusion, reached independently of its pair selection.
2. **The two factors do not overlap.** ρ(sound, meaning) = −0.007 and partial ≈ plain, so sound
   and meaning are independent in our word set, and word duration is not what drives the sound correlation.
3. **Sound explains part, not all, of the structure.** ρ ≈ 0.25 against a ceiling ≈ 0.85: HuBERT's
   similarities are very consistent, and phone overlap captures a real but partial share of them.
   The rest is acoustic detail that a crude phone edit distance cannot see (p vs. b counted as fully
   different, position of the shared sounds, stress and syllable shape, residual speaker/recording
   effects). So 0.25 *understates* how phonetic the model is; it is agreement with one rough
   measure of sound.
4. **The small "meaning" value in early layers is not meaning.** Layer 0 is the CNN output (a few
   ms of acoustics, no transformer), which cannot encode meaning, yet it has the *highest* ρ(meaning)
   (0.09), fading with depth. The likely cause is word frequency / word class: frequent function
   words (a, in, at, on, he) sit close together in GloVe and are also short, unstressed and reduced
   in speech; duration is controlled, reduction and stress are not. Reading: the true semantic
   agreement is ≈ 0 in all layers. (Check to confirm: add word frequency as a control, or exclude
   very frequent / short words, and see whether layer 0 drops to ≈ 0.)
5. **Consistency with step 04.** Step 04 found synonyms slightly above random (most at layer ~18).
   That is a hand-picked extreme group, partly sharing form (morphology, odd WordNet senses like
   as–a). RSA shows there is no *broad* semantic organization across the vocabulary; the small
   synonym effect is likely partly non-semantic.

**Limits.** Correlation shows what the geometry agrees with, not how the model computes it; results
depend on the word set (random subsets, sizes reported); one choice of meaning space (GloVe,
co-occurrence-based); only words with ≥ 2 tokens, which favours frequent words.

## 11. Caveats

**Choices copied from the authors (kept so our results are comparable):**

1. **True homophones (distance 0) are excluded.** night/knight, two/too, son/sun have identical
   CMUdict phones and are never near-homophone pairs; 48 such groups in seed 0. The authors' code
   requires `0 < distance`, but the paper's text does not explain why. Our reading: words with
   identical canonical pronunciation are, acoustically, the same word, so they would behave like
   same-word pairs rather than "similar-sounding" ones. Some are also just spelling variants
   (honorable/honourable).
2. **Only the first pronunciation is used.** 1,407 of 9,788 words have more than one. E.g. "read"
   is always `R EH D`, so read/red count as identical even when the speaker said "reed".
3. **Pronunciations come from the dictionary, not the audio.** The distance uses canonical
   CMUdict phones, not what the speaker actually said (accent, reduction, fast speech).
4. **Synonyms ignore word sense and context.** All WordNet senses count, so we get odd pairs from
   rare senses: as–a (arsenic / the letter A), one–i (Roman numeral), dog–cad. Single letters
   (a, b, c, …) stay in the table because WordNet has entries for them.
5. **Synonyms that sound alike are dropped from both groups.** gave/give, got/get, carrying/carry
   (730 pairs in seed 0) are too close in sound to be synonyms (> 0.4) and, being synonyms, are
   excluded from near-homophones too, so they are in neither group.
6. **Frequent words dominate token pairs.** Every token is paired with every token of the other
   word, so as–a alone gives 40k synonym token pairs; the top 5 word pairs cover 36% of synonym
   token pairs. The similarity step must therefore average per word pair first, then across word
   pairs (as the authors do), so as–a counts once.
7. **Random and same-speaker pairs can be the same word** (0.4% and 0.7% of pairs). Too few to matter.
8. **Sampling is by token, not by word.** Frequent words appear more often in the 10,000-token
   sample, which shapes which synonym/homophone pairs exist.

**Our own implementation choices:**

9. **Own edit distance instead of `jiwer`.** Same number as the authors' `jiwer.wer` on phone
   strings; one less package.
10. **CSV instead of pickle/parquet**, so files open anywhere. The samples are committed because
    `pandas.sample` can change between pandas versions; the pair files (`tables/pairs_*.csv`,
    73 MB) are gitignored and can be regenerated in ~6 minutes.
11. **Alignment quality.** Word boundaries come from forced alignment, which can be off by a few
    tens of milliseconds; very short words (median 0.26 s) are the most affected when we cut the
    audio in the next step.
12. **Centroid pooling (Sec. 3.2).** We pick the frame with the highest average
    cosine similarity to all frames, as the paper describes. The authors' code divides frames by
    their *squared* norm and then picks the frame closest (Euclidean) to the mean, which is not
    exactly cosine.
13. **Features stored in float16** to halve storage (~2 GB per setting); the model itself runs in
    float32. Precision loss is far below the differences we compare.
