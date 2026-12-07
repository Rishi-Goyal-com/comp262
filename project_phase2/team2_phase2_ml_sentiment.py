# -*- coding: utf-8 -*-
"""
COMP 262 - NLP and Recommender Systems
Project Phase 2: Machine learning sentiment analysis of Amazon "All Beauty" reviews
Team 2

What this script does (mapped to the Phase 2 deliverables)
----------------------------------------------------------
 Step 9   Select a subset of 10,000 reviews from the FULL All Beauty file. Every
          review used in Phase 1 is excluded, so the Phase 1 lexicon test
          sample can later be used as an unseen test set (step 14).
          Data exploration of the subset.
 Step 10  Pre-processing, TF-IDF baselines, and Word2Vec with negation scopes,
          compared by cross-validation on the training data only.
 Step 11  70 % / 30 % split, stratified on the rating value.
 Step 12  Probability models: Logistic Regression and MLP, tuned for macro-F1.
 Step 13  Testing on the 30 % split: accuracy, precision, recall, F1, confusion matrix.
 Step 14  Lexicon vs machine learning on the SAME 1,000 reviews used to test
          VADER and TextBlob in Phase 1, with McNemar significance tests.

How to run
----------
    pip install pandas numpy matplotlib seaborn nltk scikit-learn scipy joblib gensim
    python team2_phase2_ml_sentiment.py

Needs the Phase 1 folder next to this one (../project_phase1) for the Phase 1
test sample and its lexicon predictions.
"""

import os
import string
from tempfile import TemporaryDirectory
import time

import joblib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from phase2_common import (CLASS_COLORS, DUP_KEY, LABELS, MODEL_DIR, RANDOM_SEED, RunLog,
                           base_clean, combine, load_full_reviews, load_phase1_test_sample,
                           phase1_review_keys, to_label)

from review_features import ReviewWord2Vec, WeightedMLP, review_representation

SUBSET_SIZE = 10_000
log = RunLog("run_log_ml.txt")

for resource in ["stopwords", "wordnet"]:
    try:
        nltk.data.find(f"corpora/{resource}/")
    except LookupError:
        nltk.download(resource, quiet=True, raise_on_error=True)


# ============================================================================
# STEP 9 - SUBSET SELECTION AND EXPLORATION
# ============================================================================
log.section("STEP 9 - SUBSET OF THE FULL DATASET AND EXPLORATION")

raw = load_full_reviews(log)
log(f"Full All Beauty file: {len(raw):,} rows, {raw['asin'].nunique():,} products, "
    f"{raw['reviewerID'].nunique():,} reviewers")

# 9a. remove copies of the same review under several product variants (Phase 1 rule)
full = raw.drop_duplicates(subset=DUP_KEY).copy()
log(f"After removing variant copies: {len(full):,} unique reviews "
    f"({1 - len(full) / len(raw):.1%} of rows were copies)")

# 9b. build the model text exactly as in Phase 1 and drop reviews with no text
full["text"] = [combine(s, b) for s, b in zip(full["summary"], full["reviewText"])]
full = full[full["text"].str.contains(r"[A-Za-z]", regex=True)]
full["label"] = full["overall"].apply(to_label)

# 9c. exclude every review that appeared in Phase 1 (the 1,379 unique 5-core
# reviews: the 1,000 lexicon test sample and the 378 development reviews).
# This is what makes the step 14 comparison fair: the ML models never see them.
p1_keys = phase1_review_keys()
in_phase1 = [k in p1_keys for k in zip(full["reviewerID"], full["reviewText"])]
pool = full.loc[~np.array(in_phase1)]
log(f"Removed {sum(in_phase1):,} reviews that were used in Phase 1 -> pool of {len(pool):,}")

# 9d. simple random sample of 10,000 (keeps the natural class balance of the
# full data; minimum required is 2,000, more data gives the minority classes
# more training examples: about 1,500 negative and 800 neutral)
subset = pool.sample(n=SUBSET_SIZE, random_state=RANDOM_SEED).reset_index(drop=True)
subset["n_words"] = subset["text"].str.split().str.len()

# exploration of the subset
log(f"\nSubset: {len(subset):,} reviews, {subset['asin'].nunique():,} products, "
    f"{subset['reviewerID'].nunique():,} reviewers")
log(f"Average rating {subset['overall'].mean():.2f} (full data {full['overall'].mean():.2f}, "
    f"Phase 1 5-core 4.77)")
rating_tbl = pd.DataFrame({
    "full_unique_%": full["overall"].value_counts(normalize=True).sort_index() * 100,
    "subset_n": subset["overall"].value_counts().sort_index(),
    "subset_%": subset["overall"].value_counts(normalize=True).sort_index() * 100,
}).round(1)
log("Rating distribution:\n" + rating_tbl.to_string())
label_tbl = subset["label"].value_counts().reindex(LABELS)
log("Labels: " + ", ".join(f"{l} {n:,} ({n / len(subset):.1%})" for l, n in label_tbl.items()))
log(f"Verified purchases: {subset['verified'].mean():.1%}")
log(f"Duplicate texts left in subset: {subset.duplicated(subset=['reviewerID', 'text']).sum()}")
log(f"Auto 'N Stars' summaries removed from text: "
    f"{subset['summary'].str.strip().str.match(r'(?i)^(one|two|three|four|five) stars?$').sum():,}")

len_by_label = subset.groupby("label")["n_words"].describe()[["mean", "50%", "max"]].reindex(LABELS).round(1)
log("Words per review by label:\n" + len_by_label.to_string())
q1, q3 = subset["n_words"].quantile([0.25, 0.75])
fence = q3 + 1.5 * (q3 - q1)
log(f"Length: median {subset['n_words'].median():.0f} words, IQR fence {fence:.0f}, "
    f"{(subset['n_words'] > fence).sum()} long outliers kept (real reviews; representations normalize document length)")
log.table(rating_tbl.reset_index(names="rating"), "13_subset_rating_distribution.csv")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
# (a) rating mix: full data vs subset vs Phase 1 5-core sample
p1 = load_phase1_test_sample()
mix = pd.DataFrame({
    "Full data": full["overall"].value_counts(normalize=True),
    "Phase 2 subset": subset["overall"].value_counts(normalize=True),
    "Phase 1 sample": p1["overall"].value_counts(normalize=True),
}).sort_index() * 100
mix.plot(kind="bar", ax=axes[0], color=["#8d99ae", "#00798c", "#edae49"], width=0.8)
axes[0].set(title="Rating mix: subset matches the full data", xlabel="Star rating", ylabel="% of reviews")
axes[0].tick_params(axis="x", rotation=0)
# (b) labels in the subset
axes[1].bar(LABELS, label_tbl.values, color=[CLASS_COLORS[l] for l in LABELS])
for i, v in enumerate(label_tbl.values):
    axes[1].text(i, v, f"{v:,}\n({v / len(subset):.1%})", ha="center", va="bottom")
axes[1].set(title="Sentiment labels in the 10,000-review subset", ylabel="Reviews",
            ylim=(0, label_tbl.max() * 1.2))
# (c) length by label
sns.boxplot(data=subset, x="label", y="n_words", order=LABELS, hue="label", palette=CLASS_COLORS,
            showfliers=False, legend=False, ax=axes[2])
axes[2].set(title="Review length by label (outliers hidden)", xlabel="", ylabel="Words")
log.fig("17_subset_exploration.png")


# ============================================================================
# STEP 10 + 11 - SPLIT, PRE-PROCESSING AND TEXT REPRESENTATION
# ============================================================================
log.section("STEP 10/11 - 70/30 STRATIFIED SPLIT, PRE-PROCESSING, REPRESENTATION")

# Split FIRST, so every pre-processing / representation choice below is made
# on the training data only. Stratified on the rating value, as required.
train_df, test_df = train_test_split(subset, test_size=0.30, stratify=subset["overall"],
                                     random_state=RANDOM_SEED)
log(f"Train: {len(train_df):,}   Test: {len(test_df):,}")
log("Train ratings %: " + str((train_df["overall"].value_counts(normalize=True).sort_index() * 100).round(1).to_dict()))
log("Test ratings %:  " + str((test_df["overall"].value_counts(normalize=True).sort_index() * 100).round(1).to_dict()))

STOP = set(stopwords.words("english"))
# negations and contrast words carry sentiment ("not good", "but"), so they are kept
KEEP = {"no", "not", "nor", "never", "but", "very", "too", "against", "only", "few", "more", "most"}
CONTRACTIONS = {"n't": " not", "'re": " are", "'ve": " have", "'ll": " will", "'m": " am", "'d": " would"}
lemmatizer = WordNetLemmatizer()
PUNCT = str.maketrans({c: " " for c in string.punctuation + string.digits})


def prep_light(text):
    """P1: noise removal + lower-case only."""
    return base_clean(text).lower()


def prep_normalised(text):
    """P2: P1 + expand contractions (isn't -> is not) + drop punctuation and digits."""
    text = prep_light(text).replace("’", "'")
    for c, full_form in CONTRACTIONS.items():
        text = text.replace(c, full_form)
    return " ".join(text.translate(PUNCT).split())


def prep_keep_negations(text):
    """P3: P2 + remove stop words EXCEPT negations / intensifiers + lemmatise."""
    return " ".join(lemmatizer.lemmatize(t) for t in prep_normalised(text).split()
                    if t not in STOP or t in KEEP)


def prep_drop_all_stop(text):
    """P4: P2 + remove ALL stop words (including 'not') + lemmatise. The classic recipe."""
    return " ".join(lemmatizer.lemmatize(t) for t in prep_normalised(text).split() if t not in STOP)


PREPS = {"P1 light clean + lower-case": prep_light,
         "P2 P1 + contractions + no punctuation": prep_normalised,
         "P3 P2 + stop words out (negations kept) + lemma": prep_keep_negations,
         "P4 P2 + ALL stop words out + lemma": prep_drop_all_stop}

t0 = time.time()
prepped_train = {name: train_df["text"].apply(f) for name, f in PREPS.items()}
log(f"Pre-processed the training text 4 ways in {time.time() - t0:.0f}s")

example = train_df.loc[train_df["text"].str.contains("n't") & train_df["n_words"].between(12, 25), "text"].iloc[0]
log("\nExample:\n  original: " + example)
for name, f in PREPS.items():
    log(f"  {name[:2]}: {f(example)}")

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
y_train = train_df["label"].values


def cv_macro_f1(texts, vectorizer):
    """Compare features with the same balanced classifier and folds."""
    pipe = Pipeline([("vec", vectorizer),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    with threadpool_limits(limits=2):
        scores = cross_validate(pipe, texts, y_train, cv=cv, scoring=["f1_macro", "accuracy"], error_score="raise")
    return scores["test_f1_macro"].mean(), scores["test_f1_macro"].std(), scores["test_accuracy"].mean()


# 10a. pre-processing ablation (representation fixed: TF-IDF uni+bigrams)
rows = []
for name in PREPS:
    f1, sd, acc = cv_macro_f1(prepped_train[name], TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True))
    rows.append({"experiment": "pre-processing", "variant": name, "cv_macro_F1": f1, "sd": sd, "cv_accuracy": acc})
prep_ablation = pd.DataFrame(rows)

# Keep a shared light-cleaned stream for the comparison and the production models.
# It preserves the punctuation and contrast words used to end negation scopes.
PREP_FN = prep_light
X_train = prepped_train["P1 light clean + lower-case"]
X_test = test_df["text"].apply(PREP_FN)
REPRESENTATION = "TF-IDF phrases + negation-aware Word2Vec"
REPRS = {
    "TF-IDF unigrams": TfidfVectorizer(min_df=2, sublinear_tf=True, max_features=8000),
    "TF-IDF uni + bigrams": TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=8000),
    "Word2Vec mean pooling": ReviewWord2Vec(),
    "Word2Vec with negation scopes": ReviewWord2Vec(use_negation=True),
    REPRESENTATION: review_representation(),
}
rows = []
for name, vec in REPRS.items():
    f1, sd, acc = cv_macro_f1(X_train, vec)
    rows.append({"experiment": "representation", "variant": name, "cv_macro_F1": f1, "sd": sd, "cv_accuracy": acc})
    log(f"{name}: CV macro-F1 {f1:.3f}")
repr_ablation = pd.DataFrame(rows)
ablation = pd.concat([prep_ablation, repr_ablation]).round(4)
ablation["chosen"] = np.where(ablation["variant"].isin(["P1 light clean + lower-case", REPRESENTATION]), "yes", "")
log("Design choices, three-fold CV on training data only:")
log(ablation.to_string(index=False))
log.table(ablation, "14_preprocessing_representation_cv.csv")

fig, axes = plt.subplots(1, 2, figsize=(17, 4.2))
for ax, tbl, title, best in [(axes[0], prep_ablation, "Pre-processing (TF-IDF 1-2 grams)", "P1 light clean + lower-case"),
                             (axes[1], repr_ablation, "Text representation", REPRESENTATION)]:
    colors = ["#00798c" if v == best else "#8d99ae" for v in tbl["variant"]]
    ax.barh(tbl["variant"], tbl["cv_macro_F1"], xerr=tbl["sd"], color=colors)
    for y, v in enumerate(tbl["cv_macro_F1"]):
        ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set(title=f"{title}: 3-fold CV macro-F1", xlim=(tbl["cv_macro_F1"].min() - 0.06, tbl["cv_macro_F1"].max() + 0.03))
    ax.invert_yaxis()
log.fig("18_preprocessing_representation_cv.png")


# ============================================================================
# STEP 12 - TRAINING AND TUNING TWO MODELS
# ============================================================================
log.section("STEP 12 - TRAINING THE TWO PROBABILITY MODELS")

# The representation is fitted inside each CV fold. Both classifiers use
# inverse-frequency weights so a neutral review counts more than a common
# positive example when fitting the model.
MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=1500, class_weight="balanced"),
                            {"clf__C": [0.5, 2, 8]}),
    "MLP": (WeightedMLP(hidden_layer_sizes=(32,), batch_size=256, max_iter=80,
                        tol=0.0003, n_iter_no_change=8, random_state=RANDOM_SEED),
            {"clf__alpha": [0.001, 0.01]}),
}

fitted, train_rows, cv_curves = {}, [], {}
# Both searches reuse the same training-fold features. The cache is temporary.
with TemporaryDirectory(prefix="comp262-ml-") as cache:
    for name, (classifier, grid) in MODELS.items():
        pipe = Pipeline([("vec", review_representation()), ("clf", classifier)], memory=cache)
        search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, return_train_score=True, error_score="raise")
        t0 = time.time()
        with threadpool_limits(limits=2):
            search.fit(X_train, y_train)
        best = search.best_estimator_
        best.memory = None
        fitted[name] = best
        results = pd.DataFrame(search.cv_results_)
        cv_curves[name] = results
        train_pred = best.predict(X_train)
        train_rows.append({
            "model": name,
            "best_params": ", ".join(f"{k.split('__')[1]}={v}" for k, v in search.best_params_.items()),
            "cv_macro_F1": search.best_score_,
            "cv_sd": results.loc[search.best_index_, "std_test_score"],
            "cv_train_macro_F1": results.loc[search.best_index_, "mean_train_score"],
            "train_accuracy": accuracy_score(y_train, train_pred),
            "train_macro_F1": precision_recall_fscore_support(y_train, train_pred, average="macro", zero_division=0)[2],
        })
        log(f"{name}: {search.best_params_}; CV macro-F1 {search.best_score_:.3f}; {time.time() - t0:.0f}s")
        joblib.dump(best, os.path.join(MODEL_DIR, f"{name.lower().replace(' ', '_')}.joblib"), compress=3)

train_tbl = pd.DataFrame(train_rows).round(4)
log(train_tbl.to_string(index=False))
log.table(train_tbl, "15_training_results.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, (name, results) in zip(axes, cv_curves.items()):
    parameter = "C" if name == "Logistic Regression" else "alpha"
    ax.bar(results[f"param_clf__{parameter}"].astype(str), results["mean_test_score"],
           yerr=results["std_test_score"], color="#00798c", capsize=3)
    ax.set(title=name, xlabel=parameter, ylabel="CV macro-F1", ylim=(0, 1))
log.fig("19_tuning_curves.png")


# ============================================================================
# STEP 13 - TESTING ON THE 30 % SPLIT
# ============================================================================
log.section("STEP 13 - TESTING ON THE 30% TEST SPLIT")


def metrics_row(name, y, p):
    """Accuracy, macro / weighted scores and per-class F1 for one model."""
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    per_class = precision_recall_fscore_support(y, p, labels=LABELS, average=None, zero_division=0)
    row = {"model": name, "accuracy": accuracy_score(y, p), "macro_precision": pr,
           "macro_recall": rc, "macro_F1": f1,
           "weighted_F1": precision_recall_fscore_support(y, p, average="weighted", zero_division=0)[2]}
    for i, lab in enumerate(LABELS):
        row[f"P_{lab}"] = per_class[0][i]
        row[f"R_{lab}"] = per_class[1][i]
        row[f"F1_{lab}"] = per_class[2][i]
    return row


y_test = test_df["label"].values
test_preds = {name: m.predict(X_test) for name, m in fitted.items()}
probability_rows = test_df[["overall", "label"]].rename_axis("subset_row").reset_index()
for name, model in fitted.items():
    prefix = "lr" if name == "Logistic Regression" else "mlp"
    estimates = model.predict_proba(X_test)
    if set(model.classes_) != set(LABELS) or not np.all((estimates >= 0) & (estimates <= 1)):
        raise ValueError(f"{name} did not return valid probabilities for all three classes.")
    if not np.allclose(estimates.sum(axis=1), 1):
        raise ValueError(f"{name} probabilities must sum to one.")
    for label, probabilities in zip(model.classes_, estimates.T):
        probability_rows[f"{prefix}_p_{label.lower()}"] = probabilities
log.table(probability_rows.round(6), "25_test_probabilities.csv")
rows = [metrics_row("Majority baseline (always Positive)", y_test, np.full(len(y_test), "Positive"))]
for name, p in test_preds.items():
    rows.append(metrics_row(name, y_test, p))
    log(f"\n{name} - classification report (test set):")
    log(classification_report(y_test, p, labels=LABELS, digits=3, zero_division=0))
test_tbl = pd.DataFrame(rows).round(3)
log("Test results:\n" + test_tbl[["model", "accuracy", "macro_precision", "macro_recall", "macro_F1",
                                    "F1_Negative", "F1_Neutral", "F1_Positive"]].to_string(index=False))
log.table(test_tbl, "16_test_results.csv")

fig, axes = plt.subplots(1, len(test_preds), figsize=(11, 4.2))
for ax, (name, p) in zip(axes, test_preds.items()):
    cm = confusion_matrix(y_test, p, labels=LABELS)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    annot = np.array([[f"{n}\n({q:.0f}%)" for n, q in zip(r1, r2)] for r1, r2 in zip(cm, pct)])
    sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    f1 = test_tbl.loc[test_tbl["model"] == name, "macro_F1"].iloc[0]
    ax.set(title=f"{name} (macro-F1 {f1:.3f})", xlabel="Predicted", ylabel="True")
log.fig("20_test_confusion_matrices.png")

# what the Logistic Regression learned: strongest words per class
lr = fitted["Logistic Regression"]
vocab = lr.named_steps["vec"].named_transformers["phrases"].get_feature_names_out()
coefs = lr.named_steps["clf"].coef_[:, :len(vocab)]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
top_terms = {}
for ax, lab, coef in zip(axes, lr.named_steps["clf"].classes_, coefs):
    idx = np.argsort(coef)[-12:]
    top_terms[lab] = list(vocab[idx][::-1])
    ax.barh(vocab[idx], coef[idx], color=CLASS_COLORS[lab])
    ax.set(title=f"Top terms for {lab}", xlabel="LR coefficient")
log.fig("21_lr_top_terms.png")
for lab, terms in top_terms.items():
    log(f"Top {lab} terms: {', '.join(terms)}")


# ============================================================================
# STEP 14 - LEXICON vs MACHINE LEARNING ON THE SAME 1,000 REVIEWS
# ============================================================================
log.section("STEP 14 - EXPERIMENT: LEXICON vs ML ON THE PHASE 1 TEST SAMPLE")

# Design (apples to apples):
#  * test data   = the exact 1,000 reviews VADER and TextBlob were scored on in Phase 1
#  * same labels = same rating -> label rule
#  * same input  = the same summary + body text; each model applies its own
#                  pre-processing, as it would in production
#  * no leakage  = all 1,379 Phase 1 reviews were removed before the ML subset
#                  was drawn (step 9c), so the ML models never trained on them
#  * same metrics, plus McNemar's test on paired predictions
sample = p1
y_s = sample["label"].values
X_s = sample["text"].apply(PREP_FN)
ml_preds = {name: m.predict(X_s) for name, m in fitted.items()}
pred_table = {
    "Majority baseline (always Positive)": np.full(len(y_s), "Positive"),
    "VADER (lexicon, Phase 1)": sample["vader_pred"].values,
    "TextBlob (lexicon, Phase 1)": sample["textblob_pred"].values,
    "Logistic Regression (ML)": ml_preds["Logistic Regression"],
    "MLP (ML)": ml_preds["MLP"],
}
cmp_tbl = pd.DataFrame([metrics_row(n, y_s, p) for n, p in pred_table.items()]).round(3)
log(f"Phase 1 sample: {len(sample)} reviews, labels {pd.Series(y_s).value_counts().reindex(LABELS).to_dict()}")
log(cmp_tbl[["model", "accuracy", "macro_precision", "macro_recall", "macro_F1", "weighted_F1",
             "F1_Negative", "F1_Neutral", "F1_Positive"]].to_string(index=False))
log.table(cmp_tbl, "17_lexicon_vs_ml_comparison.csv")


def mcnemar(y, a, b):
    """Exact McNemar test: do models a and b make errors on different reviews?"""
    a_right, b_right = (a == y), (b == y)
    only_a, only_b = int((a_right & ~b_right).sum()), int((~a_right & b_right).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


pairs = [("Logistic Regression (ML)", "VADER (lexicon, Phase 1)"),
         ("MLP (ML)", "VADER (lexicon, Phase 1)"),
         ("Logistic Regression (ML)", "TextBlob (lexicon, Phase 1)"),
         ("Logistic Regression (ML)", "MLP (ML)")]
mc_rows = []
for a, b in pairs:
    only_a, only_b, p = mcnemar(y_s, pred_table[a], pred_table[b])
    mc_rows.append({"model_A": a, "model_B": b, "A_right_B_wrong": only_a, "B_right_A_wrong": only_b,
                    "p_value": round(p, 5), "significant_at_0.05": "yes" if p < 0.05 else "no"})
mc_tbl = pd.DataFrame(mc_rows)
log("\nMcNemar tests (paired, same 1,000 reviews):\n" + mc_tbl.to_string(index=False))
log.table(mc_tbl, "18_mcnemar_tests.csv")

# which reviews does ML fix? per true label, accuracy of each model
by_label = pd.DataFrame({n: [(p[y_s == lab] == lab).mean() for lab in LABELS]
                         for n, p in pred_table.items() if "baseline" not in n}, index=LABELS).round(3)
log("\nRecall per true label on the Phase 1 sample:\n" + by_label.to_string())

out = sample[["overall", "label", "text", "vader_pred", "textblob_pred"]].copy()
out["lr_pred"] = ml_preds["Logistic Regression"]
out["mlp_pred"] = ml_preds["MLP"]
log.table(out, "19_phase1_sample_all_predictions.csv")
fixed = out[(out["lr_pred"] == out["label"]) & (out["vader_pred"] != out["label"])]
log(f"\nReviews LR gets right but VADER gets wrong: {len(fixed)}; the reverse: "
    f"{((out['lr_pred'] != out['label']) & (out['vader_pred'] == out['label'])).sum()}")
for _, r in fixed[fixed["label"] != "Positive"].head(3).iterrows():
    log(f"  [{r['label']}] VADER={r['vader_pred']}, LR={r['lr_pred']}: {r['text'][:160]}")

# Figure: comparison bars and a confusion matrix for each fitted classifier.
fig = plt.figure(figsize=(16, 8))
gs = fig.add_gridspec(2, len(pred_table) - 1, height_ratios=[1, 1.05])
ax = fig.add_subplot(gs[0, :])
plot_tbl = cmp_tbl.set_index("model")[["accuracy", "macro_F1", "F1_Negative", "F1_Neutral", "F1_Positive"]]
plot_tbl.T.plot(kind="bar", ax=ax, width=0.82, color=["#d9d9d9", "#edae49", "#f4a261", "#00798c", "#264653", "#7a8c51"])
ax.set(title="Same 1,000 reviews: lexicon (Phase 1) vs machine learning (Phase 2)", ylabel="Score", ylim=(0, 1.0))
ax.tick_params(axis="x", rotation=0)
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9, frameon=False)
for i, name in enumerate([n for n in pred_table if "baseline" not in n]):
    a = fig.add_subplot(gs[1, i])
    cm = confusion_matrix(y_s, pred_table[name], labels=LABELS)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=LABELS, yticklabels=LABELS, ax=a)
    a.set(title=name.replace(" (", "\n("), xlabel="Predicted", ylabel="True" if i == 0 else "")
log.fig("22_lexicon_vs_ml.png")


# The checkpoint examples are evaluation only. They are never added to training.
log.section("CHECKPOINT - NEGATION AND CLASS PROBABILITIES")
probe_text = ["This product is good.", "This product is not good."]
probe_labels = ["Positive", "Negative"]
probe_inputs = [PREP_FN(text) for text in probe_text]
probe_models = {
    "LR + TF-IDF unigrams": Pipeline([("vec", TfidfVectorizer(min_df=2, sublinear_tf=True, max_features=8000)),
                                     ("clf", LogisticRegression(max_iter=1500, class_weight="balanced"))]),
    "LR + TF-IDF bigrams": Pipeline([("vec", REPRS["TF-IDF uni + bigrams"]),
                                   ("clf", LogisticRegression(max_iter=1500, class_weight="balanced"))]),
}
for model in probe_models.values():
    with threadpool_limits(limits=2):
        model.fit(X_train, y_train)
probe_models.update(fitted)
probe_rows = []
for name, model in probe_models.items():
    for text, expected, probability in zip(probe_text, probe_labels, model.predict_proba(probe_inputs)):
        row = {"model": name, "text": text, "expected": expected,
               "predicted": model.classes_[probability.argmax()]}
        row.update({f"p_{label.lower()}": value for label, value in zip(model.classes_, probability)})
        probe_rows.append(row)
probe_tbl = pd.DataFrame(probe_rows).round(4)
log(probe_tbl.to_string(index=False))
log.table(probe_tbl, "26_negation_probabilities.csv")

log.save()
print("\nDone. Figures in ./figures, tables in ./results, models in ./models")
