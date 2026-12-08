# -*- coding: utf-8 -*-
"""
COMP 262 - Project Phase 2, Team 2
Shared settings and helpers used by the three Phase 2 scripts:

    team2_phase2_ml_sentiment.py   steps 9-14   machine learning sentiment models
    team2_phase2_recommender.py    step 15      rating enhancement from reviews
    team2_phase2_llm.py            steps 16-17  local Hugging Face LLM tasks

The text cleaning and labelling rules are the same as in Phase 1, so the
lexicon and machine learning models see the same text.
"""

import html
import os
import re
import urllib.request

import matplotlib
matplotlib.use("Agg")  # write figures to disk; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ----------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------
RANDOM_SEED = 42
LABELS = ["Negative", "Neutral", "Positive"]
CLASS_COLORS = {"Negative": "#d1495b", "Neutral": "#edae49", "Positive": "#00798c"}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
RES_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PHASE1_RES = os.path.join(BASE_DIR, "..", "project_phase1", "results")

# Phase 2 uses the FULL All Beauty review file (Phase 1 used the 5-core subset)
FULL_FILE = os.path.join(DATA_DIR, "All_Beauty.json.gz")
FULL_URL = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/"
            "categoryFiles/All_Beauty.json.gz")

# Phase 1 outputs reused here: the 1,000-review lexicon test sample (with the
# VADER / TextBlob predictions) and the 378-review development set
PHASE1_SAMPLE = os.path.join(PHASE1_RES, "08_sample_predictions.csv")
PHASE1_SAMPLE_IDS = os.path.join(PHASE1_RES, "06_random_sample_1000.csv")
PHASE1_5CORE = os.path.join(BASE_DIR, "..", "project_phase1", "data", "All_Beauty_5.json.gz")

# same de-duplication key as Phase 1: one review copied under several
# size / colour variants keeps the reviewer, text and timestamp
DUP_KEY = ["reviewerID", "reviewText", "unixReviewTime"]

for d in (DATA_DIR, FIG_DIR, RES_DIR, MODEL_DIR):
    os.makedirs(d, exist_ok=True)

np.random.seed(RANDOM_SEED)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})


# ----------------------------------------------------------------------------
# Logging and saving
# ----------------------------------------------------------------------------
class RunLog:
    """Print to the console and keep a copy that is written to results/<name>."""

    def __init__(self, filename):
        self.filename = filename
        self.lines = []

    def __call__(self, *args):
        text = " ".join(str(a) for a in args)
        print(text, flush=True)
        self.lines.append(text)

    def section(self, title):
        self("\n" + "=" * 78)
        self(title)
        self("=" * 78)

    def fig(self, name):
        """Save the current matplotlib figure into ./figures and close it."""
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, name))
        plt.close()
        self(f"  [figure] figures/{name}")

    def table(self, df, name, index=False):
        """Save a DataFrame as CSV into ./results."""
        df.to_csv(os.path.join(RES_DIR, name), index=index, lineterminator="\n")
        self(f"  [table]  results/{name}")

    def save(self):
        with open(os.path.join(RES_DIR, self.filename), "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines))


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_full_reviews(log=print):
    """Download (first run only) and load the full All Beauty review file."""
    if not os.path.exists(FULL_FILE):
        log("Downloading", FULL_URL, "(about 47 MB)")
        urllib.request.urlretrieve(FULL_URL, FULL_FILE)
    raw = pd.read_json(FULL_FILE, lines=True, compression="gzip")
    raw["reviewText"] = raw["reviewText"].fillna("")
    raw["summary"] = raw["summary"].fillna("")
    return raw


def phase1_review_keys():
    """(reviewerID, reviewText) of every unique review used in Phase 1 (5-core)."""
    core = pd.read_json(PHASE1_5CORE, lines=True, compression="gzip")
    core["reviewText"] = core["reviewText"].fillna("")
    return set(zip(core["reviewerID"], core["reviewText"]))


def load_phase1_test_sample():
    """
    The 1,000 reviews the Phase 1 lexicon models were tested on, with their
    VADER and TextBlob predictions. Rows of 06 and 08 are in the same order.
    """
    preds = pd.read_csv(PHASE1_SAMPLE)
    ids = pd.read_csv(PHASE1_SAMPLE_IDS, usecols=["reviewerID", "asin"])
    preds["text"] = preds["text"].fillna("")
    return pd.concat([ids, preds], axis=1)


# ----------------------------------------------------------------------------
# Labelling and text building (identical rules to Phase 1)
# ----------------------------------------------------------------------------
AUTO_SUMMARY = re.compile(r"^(one|two|three|four|five) stars?$", re.I)


def to_label(rating):
    """Ratings 4-5 Positive, 3 Neutral, 1-2 Negative."""
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


def combine(summary, body):
    """
    Summary + body as one text. Auto-generated summaries such as "Five Stars"
    restate the rating (label leakage), so they are dropped, as in Phase 1.
    """
    summary = "" if AUTO_SUMMARY.match(summary.strip()) else summary.strip()
    if summary and summary[-1] not in ".!?":
        summary += "."
    return (summary + " " + body.strip()).strip()


URL_RE = re.compile(r"https?://\S+|www\.\S+")
TAG_RE = re.compile(r"<[^>]+>")


def base_clean(text):
    """Shared noise removal: HTML entities and tags, URLs, extra whitespace."""
    text = html.unescape(text)
    text = TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()
