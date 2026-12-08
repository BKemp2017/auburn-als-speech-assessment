# How Much Speech Is Enough?

Selecting a minimal set of smartphone voice tasks for ALS dysarthria assessment. This is my final project for COMP 5630/6630 Machine Learning at Auburn University.

## Summary

VOC-ALS asks each participant to record eight speech tasks: five sustained vowels (A, E, I, O, U) and three repeated syllables (PA, TA, KA). I tested whether a smaller subset of those tasks keeps most of the information about documented speech impairment in people already diagnosed with ALS. The target is the ALSFRS-R speech item: a score of 4 is normal speech and a score below 4 is documented impairment. This is a remote-monitoring question; the project does not diagnose or screen for ALS.

The main analysis uses the 102 ALS participants and the 40 published acoustic predictors (mean F0, F0 standard deviation, HNR, local jitter and local shimmer for each task). All recordings from a participant stay in the same fold, and Macro F1 is the primary metric. On top of that I ran the full eight-task baseline, all 255 nonempty task subsets, nested task selection, participant-resampled stability, duplicate-recording sensitivity checks, frozen WavLM embeddings and a recording-duration analysis. The report is in `paper/final_report/`.

I started this project because of my aunt, who lived with ALS and died of it. Her experience led me to build EyeSpeak-Assist, a Raspberry Pi blink-to-speech system, and then to look for a shorter way to track speech earlier in the disease.

## Scope

- The exhaustive 255-subset search is a discovery analysis. The nested task selection is the leakage-safe estimate.
- Preprocessing, model selection and task selection happen only on training data at the matching level of the nested cross-validation.
- Task count and recording duration are burden proxies. Neither measures fatigue or effort directly.
- Results come from one cohort and are not a substitute for clinical assessment.

## Layout

| Folder | Contents |
|---|---|
| `data/` | Local VOC-ALS metadata, audio and processed features (not tracked) |
| `src/` | The analysis pipeline; `src/run_all.py` runs every stage |
| `experiments/` | Small tracked records of each experiment; see `experiments/README.md` |
| `results/` | Tracked metadata and fold audits; per-participant outputs go to `results/generated/` (not tracked) |
| `figures/` | Paper figures written by `src/figures.py` |
| `paper/` | Course proposal; final report source and PDF in `paper/final_report/` |

## Reproducing the results

Place the VOC-ALS metadata at `data/raw/VOC-ALS.xlsx` and the audio under `data/raw/VOC-ALS/`, create the environment from `environment.yml`, and run from the repository root:

```bash
python src/run_all.py
```

Each stage is also a standalone script, and `--start <stage>` resumes from one. The stages, in order:

| Stage | What it does |
|---|---|
| `prepare_data.py` | Metadata audit, 102-participant feature table, frozen 5x4 nested folds (seed 2026) |
| `audit_raw_audio.py` | WAV inventory, signal quality, durations, exact-duplicate detection |
| `baseline.py` | Majority baseline; full eight-task baseline tuned over 70 configurations, frozen per outer fold |
| `discovery.py` | Exhaustive 255-subset search and paired bootstrap of TA, E+TA+KA, and the full set |
| `nested_selection.py` | Leakage-safe nested task selection (primary handcrafted result) and delta sensitivity |
| `protocol_stability.py` | 50,000 participant-resampled selections and fixed-protocol robustness |
| `duplicate_sensitivity.py` | Nested selection under three policies for the duplicated ALS recording |
| `wavlm_embeddings.py` | Frozen WavLM embeddings for the duplicate-filtered cohort (skipped if present) |
| `wavlm_selection.py` | WavLM nested selection, PCA sensitivity, and the two stability-aware follow-up rules |
| `recording_burden.py` | Recording count and duration of the WavLM-selected protocols |
| `figures.py` | Paper figures in `figures/` |

WavLM embeddings are reused when `results/generated/raw_audio_wavlm_embeddings.npz` exists; `--extract-embeddings` recomputes them. Extraction takes a few minutes on a CUDA GPU. Re-extracting on CUDA gives embeddings within 1e-6 of the saved ones, which leaves every reported result unchanged.

Raw audio, participant-level metadata, fold assignments, feature rows and predictions are not committed.
