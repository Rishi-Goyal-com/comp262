# COMP 262 Team 2 · Amazon All Beauty

We tested how well review text identifies sentiment, helps estimate missing star ratings, and supports short summaries and customer replies.

- [Combined project report](COMP262_Team2_Report.pdf)
- [Editable tldraw presentation](https://www.tldraw.com/f/ujYbeDiB3GcRKiZEHoeLZ)

## Setup

Use Python 3.13 in a virtual environment. From the repository root in PowerShell, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first run downloads the two All Beauty review files and the necessary NLTK resources. For the LLM step, extract the Windows x64 CPU build of [llama.cpp b13045](https://github.com/ggml-org/llama.cpp/releases/tag/b13045) and download the [Qwen Q4_K_M GGUF file](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf). Keep the executable and weights outside this repository.

## Run the project

Run the scripts in this order. The sentiment comparison reads the Phase 1 sample and predictions produced by the first script.

```powershell
.\.venv\Scripts\python.exe project_phase1/team2_phase1_lexicon_sentiment.py
.\.venv\Scripts\python.exe project_phase2/team2_phase2_eda.py
.\.venv\Scripts\python.exe project_phase2/team2_phase2_ml_sentiment.py
.\.venv\Scripts\python.exe project_phase2/team2_phase2_recommender.py
.\.venv\Scripts\python.exe project_phase2/team2_phase2_llm.py --server "C:\path\llama-server.exe" --model-path "C:\path\qwen2.5-1.5b-instruct-q4_k_m.gguf"
```

- **Phase 1** explores the 5-core file and compares VADER and TextBlob.
- **Phase 2** compares TF-IDF and Word2Vec features, trains weighted Logistic Regression and MLP models, tests the checkpoint sentences, and estimates missing stars from review text.
- **Qwen** runs locally through llama.cpp. Reruns save to `22_llm_drafts.csv` and `23_llm_reply_draft.json`. The report shows the first two original drafts beside the reviewed 50-word versions in `22_llm_summaries.csv` and quotes the reply in `23_llm_service_reply.json`. Use `--exact-drafts` to repeat the length experiment or `--reply-only` to draft just the reply.

Both Phase 2 sentiment models expose `predict_proba()` with classes listed in `classes_`. The held-out probability table and checkpoint sentence results are in `project_phase2/results/`. Full runs also regenerate the supporting figures, intermediate results, and local model files.

## Data

Ni, J., Li, J., & McAuley, J. (2019). *Justifying recommendations using distantly-labeled reviews and fine-grained aspects*. [Amazon Review Data (2018)](https://nijianmo.github.io/amazon/index.html)
