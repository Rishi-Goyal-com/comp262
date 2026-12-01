# COMP 262 Project, Phase 2: Machine Learning, Recommender and LLM (Team 2)

Phase 2 of the Amazon **All Beauty** sentiment project. It builds on Phase 1 (`../project_phase1`), which must sit next to this folder.

Team 2: Manav Chaudhary, Harsh Eary, Steven Hao Gong, Rishi Goyal, Parth Kishorbhai Kevadiya, Jasdish Singh

## Setup (one time)

```bash
pip install pandas numpy matplotlib seaborn nltk scikit-learn scipy joblib vaderSentiment
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers accelerate sentencepiece
```

## Run (in this order)

| Script | Steps | Time | What it does |
|---|---|---|---|
| `team2_phase2_eda.py` | 9 | ~2 min | 10 exploration charts of the full data and the subset (`figures/eda/`) |
| `team2_phase2_ml_sentiment.py` | 9-14 | ~6 min | 10,000-review subset of the full data, TF-IDF, Logistic Regression and Linear SVM, 70/30 test, lexicon vs ML on the Phase 1 sample |
| `team2_phase2_recommender.py` | 15 | ~10 min | Virtual ratings from review sentiment, fused with stars, tested in two recommenders, including a missing-stars scenario |
| `team2_phase2_llm.py` | 16-17 | ~15 min | Local Hugging Face models: 10 review summaries, 1 customer service reply (`--reply-only` reruns step 17 in ~3 min) |

**Write-ups:** `Phase2_Report.md` (full Phase 2 report) and `EDA_findings.md` (one-page summary of the exploration charts).

`phase2_common.py` holds the shared settings and the Phase 1 cleaning rules.

The first run downloads the full review file (47 MB) into `data/` and the two Hugging Face models (about 4.7 GB) into the Hugging Face cache. Everything uses seed 42.

## Outputs
- `figures/`: charts 17-25 (Phase 1 used 01-16)
- `results/`: tables 13-23 and one run log per script
- `models/`: the two trained sentiment models (`.joblib`)

## Data source
Ni, J., Li, J., & McAuley, J. (2019). Justifying recommendations using distantly-labeled reviews and fine-grained aspects. EMNLP-IJCNLP 2019. https://nijianmo.github.io/amazon/index.html
