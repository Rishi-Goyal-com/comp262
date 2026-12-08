# -*- coding: utf-8 -*-
"""
COMP 262 - Project Phase 2, step 9: data exploration charts
Team 2

Exploration of the FULL All Beauty review file and of the 10,000-review
subset used for the machine learning models (same selection rules as
team2_phase2_ml_sentiment.py). Charts go to figures/eda/, the key numbers to
results/eda_phase2_summary.json.

How to run
----------
    python team2_phase2_eda.py          (about 2 minutes)
"""

import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud

from phase2_common import (CLASS_COLORS, DUP_KEY, FIG_DIR, LABELS, RANDOM_SEED, RES_DIR, RunLog,
                           base_clean, combine, load_full_reviews, phase1_review_keys, to_label)

EDA_DIR = os.path.join(FIG_DIR, "eda")
# display-only word filters: English stop words, plus words that appear in every
# class and say nothing about sentiment (used for the word charts, not for modelling)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
STOP_DISPLAY = set(ENGLISH_STOP_WORDS) | {"i'm", "i've", "it's", "i'll", "i'd", "that's", "there's", "you'll"}
GENERIC = {"product", "use", "used", "using", "one", "will", "would", "get", "got", "also", "bought", "item"}
os.makedirs(EDA_DIR, exist_ok=True)
log = RunLog("run_log_eda.txt")
summary = {}


def save(name):
    """Save the current figure into figures/eda/."""
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, name))
    plt.close()
    log(f"  [figure] figures/eda/{name}")


# ----------------------------------------------------------------------------
# Data: full file, unique reviews, and the same 10,000-review subset as the
# ML script (Phase 1 reviews excluded, seed 42)
# ----------------------------------------------------------------------------
log.section("LOAD")
raw = load_full_reviews(log)
raw["votes"] = pd.to_numeric(raw["vote"].astype(str).str.replace(",", ""), errors="coerce").fillna(0).astype(int)
raw["year"] = pd.to_datetime(raw["unixReviewTime"], unit="s").dt.year
full = raw.drop_duplicates(subset=DUP_KEY).copy()
unique_count = len(full)
full["text"] = [combine(s, b) for s, b in zip(full["summary"], full["reviewText"])]
full = full[full["text"].str.contains(r"[A-Za-z]", regex=True)].copy()
full["label"] = full["overall"].apply(to_label)
p1_keys = phase1_review_keys()
pool = full.loc[[k not in p1_keys for k in zip(full["reviewerID"], full["reviewText"])]]
subset = pool.sample(n=10_000, random_state=RANDOM_SEED).reset_index(drop=True)

for df in (full, subset):
    body = df["reviewText"].apply(base_clean)
    df["n_words"] = body.str.split().str.len()
    df["summary_words"] = df["summary"].str.split().str.len()
    df["exclaims"] = body.str.count("!")
    df["questions"] = body.str.count(r"\?")
    df["caps_words"] = body.apply(lambda t: len(re.findall(r"\b[A-Z]{3,}\b", t)))
    df["has_image"] = df["image"].notna()
    df["auto_summary"] = df["summary"].str.strip().str.match(r"(?i)^(one|two|three|four|five) stars?$")

summary.update({
    "full_rows": len(raw), "full_unique_reviews": unique_count, "reviews_with_usable_text": len(full),
    "variant_copies_share": round(1 - unique_count / len(raw), 4),
    "full_products": int(raw["asin"].nunique()), "full_reviewers": int(raw["reviewerID"].nunique()),
    "full_mean_rating": round(full["overall"].mean(), 3), "subset_mean_rating": round(subset["overall"].mean(), 3),
    "subset_labels": subset["label"].value_counts().reindex(LABELS).to_dict(),
})
log(json.dumps(summary, indent=1))

# ----------------------------------------------------------------------------
# E01 Rating and label distribution: full data vs subset
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
mix = pd.DataFrame({"Full data (346k unique reviews)": full["overall"].value_counts(normalize=True),
                    "Phase 2 subset (10,000)": subset["overall"].value_counts(normalize=True)}).sort_index() * 100
mix.plot(kind="bar", ax=axes[0], color=["#8d99ae", "#00798c"], width=0.75)
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.1f%%", fontsize=8)
axes[0].set(title="Star ratings: the subset mirrors the full data", xlabel="Star rating", ylabel="% of reviews")
axes[0].tick_params(axis="x", rotation=0)
lab = subset["label"].value_counts().reindex(LABELS)
axes[1].bar(LABELS, lab.values, color=[CLASS_COLORS[l] for l in LABELS])
for i, v in enumerate(lab.values):
    axes[1].text(i, v, f"{v:,}\n({v / len(subset):.1%})", ha="center", va="bottom")
axes[1].set(title="Sentiment labels in the subset (4-5 Pos, 3 Neu, 1-2 Neg)", ylabel="Reviews", ylim=(0, lab.max() * 1.2))
save("E01_rating_and_label_distribution.png")

# ----------------------------------------------------------------------------
# E02 Data quality: missing values and duplicate copies (full data)
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
missing = (raw.drop(columns=["votes", "year"]).replace("", np.nan).isna().mean() * 100).sort_values()
axes[0].barh(missing.index, missing.values, color="#457b9d")
for y, v in enumerate(missing.values):
    axes[0].text(v + 0.5, y, f"{v:.1f}%", va="center", fontsize=8)
axes[0].set(title="Missing values per column (full data)", xlabel="% missing", xlim=(0, 110))
copies = raw.groupby(DUP_KEY)["asin"].nunique().value_counts().sort_index()
copies = copies[copies.index <= 8]
axes[1].bar(copies.index.astype(str), copies.values, color="#d1495b")
axes[1].set_yscale("log")
axes[1].set(title=f"Same review listed under several variants\n{len(raw):,} rows -> {unique_count:,} unique reviews "
                  f"({summary['variant_copies_share']:.1%} copies)",
            xlabel="Number of product variants (asins) per review", ylabel="Unique reviews (log scale)")
save("E02_missing_values_and_duplicates.png")

# ----------------------------------------------------------------------------
# E03 Time: review volume and average rating per year
# ----------------------------------------------------------------------------
yearly = full.groupby("year").agg(reviews=("overall", "size"), mean_rating=("overall", "mean"),
                                  share_negative=("label", lambda s: (s == "Negative").mean() * 100))
yearly = yearly[yearly.index >= 2005]
fig, ax1 = plt.subplots(figsize=(12, 4.2))
ax1.bar(yearly.index, yearly["reviews"], color="#a8dadc", label="Reviews per year")
ax1.set(xlabel="Year", ylabel="Reviews per year", title="Review volume and average rating over time (full data)")
ax2 = ax1.twinx()
ax2.plot(yearly.index, yearly["mean_rating"], color="#d1495b", marker="o", label="Average rating")
ax2.set(ylabel="Average rating", ylim=(3, 5))
ax2.grid(False)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left")
save("E03_reviews_over_time.png")
summary["peak_year"] = int(yearly["reviews"].idxmax())

# ----------------------------------------------------------------------------
# E04 Long tail: reviews per product and per reviewer (full data)
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, col, name, color in [(axes[0], "asin", "product", "#00798c"), (axes[1], "reviewerID", "reviewer", "#6a4c93")]:
    counts = full[col].value_counts()
    freq = counts.value_counts().sort_index()
    ax.scatter(freq.index, freq.values, s=12, color=color)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(title=f"Reviews per {name}: median {counts.median():.0f}, max {counts.max():,}",
           xlabel=f"Reviews per {name} (log)", ylabel=f"Number of {name}s (log)")
    summary[f"{name}s_with_one_review_share"] = round((counts == 1).mean(), 4)
save("E04_long_tail_products_and_users.png")

# ----------------------------------------------------------------------------
# E05 Review length by label and by star (subset)
# ----------------------------------------------------------------------------
q1, q3 = subset["n_words"].quantile([0.25, 0.75])
fence = q3 + 1.5 * (q3 - q1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
# whole-number bin edges, so short reviews do not fall into empty sub-integer bins
bins = np.unique(np.round(np.logspace(0, np.log10(subset["n_words"].max() + 1), 30)).astype(int))
for lab_name in LABELS:
    axes[0].hist(subset.loc[subset["label"] == lab_name, "n_words"].clip(lower=1), bins=bins, alpha=0.55,
                 density=True, color=CLASS_COLORS[lab_name], label=lab_name)
axes[0].axvline(fence, color="black", ls="--", lw=1, label=f"IQR fence = {fence:.0f} words")
axes[0].set_xscale("log")
axes[0].set(title="Review length by label (subset)", xlabel="Words in review (log)", ylabel="Density")
axes[0].legend()
sns.boxplot(data=subset, x="overall", y="n_words", showfliers=False, color="#a8dadc", ax=axes[1])
axes[1].set(title=f"Length by star rating ({(subset['n_words'] > fence).sum()} long outliers kept)",
            xlabel="Star rating", ylabel="Words in review")
save("E05_review_length.png")
summary["subset_median_words"] = float(subset["n_words"].median())
summary["subset_long_outliers"] = int((subset["n_words"] > fence).sum())

# ----------------------------------------------------------------------------
# E06 Other attributes vs rating: verified, helpful votes, images, auto titles
# ----------------------------------------------------------------------------
by_star = subset.groupby("overall").agg(
    verified=("verified", "mean"), with_votes=("votes", lambda v: (v > 0).mean()),
    with_image=("has_image", "mean"), auto_title=("auto_summary", "mean")) * 100
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
for ax, col, title, color in [(axes[0], "verified", "Verified purchase", "#2a9d8f"),
                              (axes[1], "with_votes", "Got helpful votes", "#f4a261"),
                              (axes[2], "with_image", "Has a photo", "#457b9d"),
                              (axes[3], "auto_title", "Title is just 'N Stars'", "#d1495b")]:
    ax.bar(by_star.index.astype(str), by_star[col], color=color)
    for x, v in enumerate(by_star[col]):
        ax.text(x, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set(title=f"{title}, by rating", xlabel="Star rating", ylabel="% of reviews", ylim=(0, by_star[col].max() * 1.2))
save("E06_attributes_by_rating.png")

# ----------------------------------------------------------------------------
# E07 Writing style by label: exclamation marks, questions, CAPS words
# ----------------------------------------------------------------------------
style = subset.groupby("label")[["exclaims", "questions", "caps_words"]].apply(lambda d: (d > 0).mean() * 100).reindex(LABELS)
ax = style.T.plot(kind="bar", figsize=(9, 4), color=[CLASS_COLORS[l] for l in LABELS], width=0.75)
for c in ax.containers:
    ax.bar_label(c, fmt="%.0f%%", fontsize=8)
ax.set(title="Writing style by label: share of reviews using ...", ylabel="% of reviews", xlabel="")
ax.set_xticklabels(["'!'", "'?'", "CAPS words"], rotation=0)
save("E07_writing_style_by_label.png")

# ----------------------------------------------------------------------------
# E08 Top words and bigrams per label (subset, stop words removed for display)
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(17, 8))
for row, ngram in enumerate([(1, 1), (2, 2)]):
    for col, lab_name in enumerate(LABELS):
        texts = subset.loc[subset["label"] == lab_name, "text"].apply(lambda t: base_clean(t).lower())
        # keep apostrophes so "don't waste" stays one readable phrase instead of "don waste"
        vec = CountVectorizer(stop_words=list(STOP_DISPLAY), ngram_range=ngram, min_df=3,
                              token_pattern=r"(?u)\b[a-z][a-z']+\b")
        counts = np.asarray(vec.fit_transform(texts).sum(axis=0)).ravel()
        top = pd.Series(counts, index=vec.get_feature_names_out()).nlargest(12)[::-1]
        axes[row, col].barh(top.index, top.values, color=CLASS_COLORS[lab_name])
        axes[row, col].set(title=f"{lab_name}: top {'words' if ngram == (1, 1) else 'word pairs'}", xlabel="Count")
save("E08_top_words_and_bigrams.png")

# ----------------------------------------------------------------------------
# E09 Word clouds per label
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
cmaps = {"Negative": "Reds", "Neutral": "YlOrBr", "Positive": "GnBu"}
for ax, lab_name in zip(axes, LABELS):
    text = " ".join(subset.loc[subset["label"] == lab_name, "text"].apply(lambda t: base_clean(t).lower()))
    wc = WordCloud(width=700, height=420, background_color="white", colormap=cmaps[lab_name],
                   max_words=80, random_state=RANDOM_SEED, collocations=False,
                   stopwords=STOP_DISPLAY | GENERIC).generate(text)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(lab_name, fontsize=14, color=CLASS_COLORS[lab_name])
save("E09_word_clouds.png")

# ----------------------------------------------------------------------------
# E10 Correlations between numeric attributes (subset)
# ----------------------------------------------------------------------------
num = subset[["overall", "n_words", "summary_words", "votes", "verified", "has_image",
              "exclaims", "questions", "caps_words", "year"]].astype(float)
num.columns = ["rating", "review words", "title words", "helpful votes", "verified", "has photo",
               "'!' count", "'?' count", "CAPS words", "year"]
fig, ax = plt.subplots(figsize=(8.5, 6.8))
sns.heatmap(num.corr(method="spearman"), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.7}, ax=ax)
ax.set_title("Spearman correlation between attributes (subset)")
save("E10_correlation_heatmap.png")
corr_rating = num.corr(method="spearman")["rating"].drop("rating").round(3)
summary["corr_with_rating"] = corr_rating.to_dict()
summary["style_share_pct"] = style.round(1).to_dict()
summary["by_star_pct"] = by_star.round(1).to_dict()

with open(os.path.join(RES_DIR, "eda_phase2_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=str)
log(json.dumps(summary, indent=1, default=str))
log.save()
