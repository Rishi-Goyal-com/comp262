# -*- coding: utf-8 -*-
"""Estimate missing star ratings from review text for the Phase 2 recommender.

We compare a bias model and matrix factorization. Logistic Regression and
VADER supply estimated ratings. We fit the text-to-rating steps on visible
ratings, then check the recommenders on the same held-out reviews.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from phase2_common import (DUP_KEY, RANDOM_SEED, RunLog, base_clean, combine,
                           load_full_reviews, to_label)
from review_features import review_representation

log = RunLog("run_log_recommender.txt")
rng = np.random.default_rng(RANDOM_SEED)
ALPHAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.0]


# ============================================================================
# 15a. DATA: product families, one rating per user and family, 2-core
# ============================================================================
log.section("STEP 15a - RECOMMENDER DATA")
raw = load_full_reviews(log)

# merge size / colour variants: asins that carry the same copied review are
# one product, found with union-find over the copy groups
parent = {}


def find(a):
    parent.setdefault(a, a)
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


copy_groups = raw.groupby(DUP_KEY)["asin"].unique()
for asins in copy_groups[copy_groups.str.len() > 1]:
    for other in asins[1:]:
        ra, rb = find(asins[0]), find(other)
        if ra != rb:
            parent[rb] = ra
raw["item"] = raw["asin"].map(find)
log(f"{raw['asin'].nunique():,} asins -> {raw['item'].nunique():,} product families")

# one rating per (user, family): keep the latest review
ratings = (raw.sort_values("unixReviewTime")
              .drop_duplicates(subset=["reviewerID", "item"], keep="last")
              [["reviewerID", "item", "overall", "unixReviewTime", "summary", "reviewText"]])

# 2-core: repeat until every user and every item has >= 2 ratings
while True:
    u_cnt = ratings["reviewerID"].map(ratings["reviewerID"].value_counts())
    i_cnt = ratings["item"].map(ratings["item"].value_counts())
    keep = (u_cnt >= 2) & (i_cnt >= 2)
    if keep.all():
        break
    ratings = ratings[keep]
ratings = ratings.reset_index(drop=True)
n_users, n_items = ratings["reviewerID"].nunique(), ratings["item"].nunique()
log(f"2-core: {len(ratings):,} ratings, {n_users:,} users, {n_items:,} items, "
    f"density {len(ratings) / (n_users * n_items):.4%}, mean star {ratings['overall'].mean():.2f}")
log("Star mix %: " + str((ratings["overall"].value_counts(normalize=True).sort_index() * 100).round(1).to_dict()))

# integer ids for the matrix models
ratings["u"] = ratings["reviewerID"].astype("category").cat.codes
ratings["i"] = ratings["item"].astype("category").cat.codes

# temporal leave-last-out split: latest rating per user = test,
# second latest (users with >= 3 ratings) = validation, the rest = train
ratings = ratings.sort_values(["u", "unixReviewTime"]).reset_index(drop=True)
rank_from_end = ratings.groupby("u").cumcount(ascending=False)
n_per_user = ratings["u"].map(ratings["u"].value_counts())
ratings["split"] = np.where(rank_from_end == 0, "test",
                   np.where((rank_from_end == 1) & (n_per_user >= 3), "val", "train"))
log("Split sizes: " + str(ratings["split"].value_counts().to_dict()))


# ============================================================================
# 15b. VIRTUAL RATINGS FROM REVIEW TEXT
# ============================================================================
log.section("STEP 15b - VIRTUAL RATINGS FROM REVIEW SENTIMENT")
ratings["text"] = [base_clean(combine(s, b)) for s, b in zip(ratings["summary"], ratings["reviewText"])]
ratings["has_text"] = ratings["text"].str.contains(r"[A-Za-z]", regex=True)
vader = SentimentIntensityAnalyzer()
ratings["virtual_vader"] = [3 + 2 * vader.polarity_scores(text)["compound"] for text in ratings["text"]]


def fit_virtual_ratings(known, candidates):
    """Fit sentiment and class-mean stars using only visible training ratings."""
    usable = known.loc[known["has_text"]]
    labels = usable["overall"].map(to_label)
    class_stars = usable.groupby(labels)["overall"].mean()
    model = Pipeline([("vec", review_representation()),
                      ("clf", LogisticRegression(C=2, max_iter=1500, class_weight="balanced"))])
    with threadpool_limits(limits=2):
        model.fit(usable["text"].str.lower(), labels)
        result = candidates.copy()
        probability = model.predict_proba(result["text"].str.lower())
        result["virtual_lr"] = probability @ class_stars.loc[model.classes_].to_numpy()
    return result


# ============================================================================
# 15c. RECOMMENDERS
# ============================================================================
def fit_biases(df, value_col, n_u, n_i, reg=5.0, iters=15):
    """Baseline predictor: r = mu + b_u + b_i, regularised, fitted by alternating least squares."""
    mu = df[value_col].mean()
    bu, bi = np.zeros(n_u), np.zeros(n_i)
    u, i, r = df["u"].values, df["i"].values, df[value_col].values
    for _ in range(iters):
        bi = np.bincount(i, r - mu - bu[u], n_i) / (np.bincount(i, minlength=n_i) + reg)
        bu = np.bincount(u, r - mu - bi[i], n_u) / (np.bincount(u, minlength=n_u) + reg)
    return {"mu": mu, "bu": bu, "bi": bi}


def fit_mf(df, value_col, n_u, n_i, k=16, lr=0.01, reg=0.05, epochs=30, seed=RANDOM_SEED):
    """Biased matrix factorisation (Funk SVD) trained with stochastic gradient descent."""
    g = np.random.default_rng(seed)
    mu = df[value_col].mean()
    bu, bi = np.zeros(n_u), np.zeros(n_i)
    P, Q = g.normal(0, 0.05, (n_u, k)), g.normal(0, 0.05, (n_i, k))
    u_all, i_all, r_all = df["u"].values, df["i"].values, df[value_col].values
    for _ in range(epochs):
        for idx in g.permutation(len(r_all)):
            u, i = u_all[idx], i_all[idx]
            err = r_all[idx] - (mu + bu[u] + bi[i] + P[u] @ Q[i])
            bu[u] += lr * (err - reg * bu[u])
            bi[i] += lr * (err - reg * bi[i])
            P[u], Q[i] = P[u] + lr * (err * Q[i] - reg * P[u]), Q[i] + lr * (err * P[u] - reg * Q[i])
    return {"mu": mu, "bu": bu, "bi": bi, "P": P, "Q": Q}


def predict(model, u, i):
    """Predicted rating for arrays of user and item ids, clipped to the 1-5 star scale."""
    pred = model["mu"] + model["bu"][u] + model["bi"][i]
    if "P" in model:
        pred = pred + np.sum(model["P"][u] * model["Q"][i], axis=1)
    return np.clip(pred, 1, 5)


def rating_errors(model, df):
    """RMSE and MAE against the REAL star ratings."""
    err = predict(model, df["u"].values, df["i"].values) - df["overall"].values
    return np.sqrt(np.mean(err ** 2)), np.mean(np.abs(err))


# ranking: each test item the user liked (4-5 stars) is ranked against 99
# random items the user never rated; hit = it lands in the top 10
rated_by_user = ratings.groupby("u")["i"].apply(set).to_dict()


def make_candidates(df):
    cands = []
    for u, i in zip(df["u"].values, df["i"].values):
        excluded = rated_by_user[u]
        eligible = [j for j in range(n_items) if j not in excluded]
        cands.append([i, *rng.choice(eligible, size=99, replace=False)])
    return np.array(cands)


def ranking_metrics(scores, k=10):
    """Measure how often the held-out liked item ranks in the top k."""
    # rank of the true item (column 0); ties are broken at random
    greater = (scores[:, 1:] > scores[:, [0]]).sum(axis=1)
    ties = (scores[:, 1:] == scores[:, [0]]).sum(axis=1)
    tie_fraction = np.random.default_rng(RANDOM_SEED).random(len(ties))
    rank = greater + (tie_fraction * (ties + 1)).astype(int)
    hit = rank < k
    ndcg = np.where(hit, 1 / np.log2(rank + 2), 0)
    return hit.mean(), ndcg.mean()


TRAINERS = {"Bias baseline": fit_biases, "Matrix factorisation": fit_mf}
SOURCES = {"LR virtual rating": "virtual_lr", "VADER virtual rating": "virtual_vader"}

train = ratings[ratings["split"] == "train"].copy()
train = fit_virtual_ratings(train, train)
val = ratings[ratings["split"] == "val"].copy()
test = ratings[ratings["split"] == "test"].copy()
train_full = ratings[ratings["split"] != "test"].copy()
train_full = fit_virtual_ratings(train_full, train_full)
log(f"Sentiment fit used {train['has_text'].sum():,} training reviews for tuning and "
    f"{train_full['has_text'].sum():,} train/validation reviews for the final recommender.")


def calibrate(fit_df, source_col):
    """Fit a linear mapping to visible stars from reviews with usable text."""
    usable = fit_df.loc[fit_df["has_text"]]
    slope, intercept = np.polyfit(usable[source_col], usable["overall"], 1)
    return lambda x: np.clip(intercept + slope * x, 1, 5)


def enhance(df, source_col, alpha, fit_df):
    """enhanced = alpha * star + (1 - alpha) * calibrated virtual rating."""
    df = df.copy()
    cal = calibrate(fit_df, source_col)
    virtual = np.where(df["has_text"], cal(df[source_col]), df["overall"])
    df["value"] = alpha * df["overall"] + (1 - alpha) * virtual
    return df


# ============================================================================
# 15d. TUNE alpha ON THE VALIDATION SET
# ============================================================================
log.section("STEP 15d - CHOOSING alpha ON THE VALIDATION SET")
t0 = time.time()
val_rows = []
for model_name, trainer in TRAINERS.items():
    for src_name, src_col in SOURCES.items():
        for alpha in ALPHAS:
            m = trainer(enhance(train, src_col, alpha, train), "value", ratings["u"].max() + 1, n_items)
            rmse, mae = rating_errors(m, val)
            val_rows.append({"model": model_name, "virtual_source": src_name, "alpha": alpha,
                             "val_RMSE": rmse, "val_MAE": mae})
val_tbl = pd.DataFrame(val_rows).round(4)
log(f"{len(val_tbl)} fits in {time.time() - t0:.0f}s")
log(val_tbl.pivot_table(index=["model", "virtual_source"], columns="alpha", values="val_RMSE").round(4).to_string())
log.table(val_tbl, "20_recommender_alpha_validation.csv")

best = (val_tbl.sort_values("val_RMSE").groupby(["model", "virtual_source"]).head(1)
        .set_index(["model", "virtual_source"])["alpha"].to_dict())
log("Best alpha per model and source: " + str(best))

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, model_name in zip(axes, TRAINERS):
    for src_name, color in zip(SOURCES, ["#00798c", "#edae49"]):
        part = val_tbl[(val_tbl["model"] == model_name) & (val_tbl["virtual_source"] == src_name)]
        ax.plot(part["alpha"], part["val_RMSE"], marker="o", color=color, label=src_name)
    ax.set(title=f"{model_name}: validation RMSE vs alpha", xlabel="alpha (1 = stars only, 0 = text only)",
           ylabel="RMSE vs real stars")
    ax.invert_xaxis()
    ax.legend()
log.fig("23_recommender_alpha_validation.png")


# ============================================================================
# 15e. FINAL TEST: original vs enhanced ratings
# ============================================================================
log.section("STEP 15e - TEST RESULTS: ORIGINAL vs ENHANCED RATINGS")
liked_test = test[test["overall"] >= 4]
cands = make_candidates(liked_test)
ranking_users = np.repeat(liked_test["u"].values, cands.shape[1])
ranking_items = cands.ravel()
test_rows = []
for model_name, trainer in TRAINERS.items():
    settings = [("Original stars", "virtual_lr", 1.0)]
    settings += [(f"Enhanced: {src} (alpha={best[(model_name, src)]})", col, best[(model_name, src)])
                 for src, col in SOURCES.items()]
    for label, col, alpha in settings:
        m = trainer(enhance(train_full, col, alpha, train_full), "value", ratings["u"].max() + 1, n_items)
        rmse, mae = rating_errors(m, test)
        scores = predict(m, ranking_users, ranking_items).reshape(cands.shape)
        hr, ndcg = ranking_metrics(scores)
        test_rows.append({"model": model_name, "ratings": label, "alpha": alpha, "test_RMSE": rmse,
                          "test_MAE": mae, "HR@10": hr, "NDCG@10": ndcg})
# Use raw training counts so popular products retain their order above five ratings.
popularity = np.bincount(train_full["i"], minlength=n_items)
hr, ndcg = ranking_metrics(popularity[cands])
test_rows.append({"model": "Popularity (reference)", "ratings": "-", "alpha": np.nan,
                  "test_RMSE": np.nan, "test_MAE": np.nan, "HR@10": hr, "NDCG@10": ndcg})
gm = train_full["overall"].mean()
test_rows.append({"model": "Global mean (reference)", "ratings": "-", "alpha": np.nan,
                  "test_RMSE": np.sqrt(np.mean((test["overall"] - gm) ** 2)),
                  "test_MAE": np.mean(np.abs(test["overall"] - gm)), "HR@10": np.nan, "NDCG@10": np.nan})
test_tbl = pd.DataFrame(test_rows).round(4)
log(f"Test: {len(test):,} held-out ratings for RMSE/MAE; {len(liked_test):,} liked items for HR/NDCG")
log(test_tbl.to_string(index=False))
log.table(test_tbl, "21_recommender_test_results.csv")

# how much did the enhancement change the ratings?
best_lr_alpha = best[("Matrix factorisation", "LR virtual rating")]
enh = enhance(train_full, "virtual_lr", best_lr_alpha, train_full)["value"]
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].hist([train_full["overall"], enh], bins=np.arange(0.75, 5.5, 0.25), label=["Original stars", f"Enhanced (alpha={best_lr_alpha})"],
             color=["#8d99ae", "#00798c"])
axes[0].set(title="Rating values before and after enhancement", xlabel="Rating", ylabel="Ratings")
axes[0].legend()
plot_tbl = test_tbl[test_tbl["model"].isin(TRAINERS)].copy()
plot_tbl["setting"] = plot_tbl["model"].str.replace("Matrix factorisation", "MF") + "\n" + \
    plot_tbl["ratings"].str.replace("Enhanced: ", "+").str.replace(" virtual rating", "").str.replace(r" \(alpha=.*\)", "", regex=True)
axes[1].bar(plot_tbl["setting"], plot_tbl["test_RMSE"], color=["#8d99ae", "#00798c", "#edae49"] * 2)
for x, v in enumerate(plot_tbl["test_RMSE"]):
    axes[1].text(x, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
axes[1].set(title="Test RMSE against real stars (lower is better)", ylabel="RMSE",
            ylim=(plot_tbl["test_RMSE"].min() * 0.95, plot_tbl["test_RMSE"].max() * 1.03))
axes[1].tick_params(axis="x", labelsize=8)
log.fig("24_recommender_results.png")



# ============================================================================
# 15g. WHEN STARS ARE MISSING: virtual ratings fill the gaps
# ============================================================================
# The surveyed work (Leung et al. 2006; Zhang et al. 2013) uses virtual ratings
# mainly where a review has text but no usable rating. We simulate that: hide
# the stars of a share of the training reviews and compare three options.
log.section("STEP 15g - SPARSITY SCENARIO: SOME TRAINING REVIEWS HAVE NO STAR")
sparse_rows = []
for hide in [0.25, 0.5, 0.75]:
    hidden = np.random.default_rng(RANDOM_SEED).random(len(train_full)) < hide
    visible = train_full.loc[~hidden]
    candidates = train_full.drop(columns="overall")
    scored = fit_virtual_ratings(visible, candidates)
    rated = scored.loc[~hidden].assign(overall=visible["overall"])
    unrated = scored.loc[hidden]
    log(f"{hide:.0%} hidden: refit sentiment and calibration using {len(rated):,} visible stars")
    options = {
        "Drop reviews without a star": rated.assign(value=rated["overall"]),
        "Fill with the global mean": pd.concat([rated.assign(value=rated["overall"]),
                                               unrated.assign(value=rated["overall"].mean())]),
    }
    for src_name, col in SOURCES.items():
        cal = calibrate(rated, col)  # calibration may only use the reviews that still have stars
        imputed = np.where(unrated["has_text"], cal(unrated[col]), rated["overall"].mean())
        options[f"Fill with {src_name}"] = pd.concat([rated.assign(value=rated["overall"]),
                                                     unrated.assign(value=imputed)])
    for model_name, trainer in TRAINERS.items():
        for opt_name, df_opt in options.items():
            m = trainer(df_opt, "value", ratings["u"].max() + 1, n_items)
            rmse, mae = rating_errors(m, test)
            scores = predict(m, ranking_users, ranking_items).reshape(cands.shape)
            hr, ndcg = ranking_metrics(scores)
            sparse_rows.append({"hidden_share": hide, "model": model_name, "option": opt_name,
                                "test_RMSE": rmse, "test_MAE": mae, "HR@10": hr, "NDCG@10": ndcg})
sparse_tbl = pd.DataFrame(sparse_rows).round(4)
log(sparse_tbl.pivot_table(index=["model", "option"], columns="hidden_share", values="test_RMSE").round(4).to_string())
log.table(sparse_tbl, "24_recommender_missing_stars.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
opt_colors = {"Drop reviews without a star": "#8d99ae", "Fill with the global mean": "#d1495b",
              "Fill with LR virtual rating": "#00798c", "Fill with VADER virtual rating": "#edae49"}
for ax, model_name in zip(axes, TRAINERS):
    for opt, color in opt_colors.items():
        part = sparse_tbl[(sparse_tbl["model"] == model_name) & (sparse_tbl["option"] == opt)]
        ax.plot(part["hidden_share"] * 100, part["test_RMSE"], marker="o", color=color, label=opt)
    ax.set(title=f"{model_name}: stars missing for part of the training data",
           xlabel="% of training reviews without a star", ylabel="Test RMSE vs real stars")
    ax.legend(fontsize=8)
log.fig("26_recommender_missing_stars.png")

# ============================================================================
# 15f. PIPELINE DIAGRAM (for the report)
# ============================================================================
fig, ax = plt.subplots(figsize=(13, 3.4))
ax.set_xlim(0, 13)
ax.set_ylim(0, 3.4)
ax.axis("off")
boxes = [
    (0.2, 1.9, "Review text\n(summary + body)"),
    (0.2, 0.3, "Star rating\n(1-5)"),
    (3.0, 1.9, "Sentiment model\nLR (Phase 2) / VADER"),
    (5.8, 1.9, "Virtual rating\nsum p(c) x mean star(c)\n+ calibration"),
    (5.8, 0.3, "Fusion\nalpha x star +\n(1 - alpha) x virtual"),
    (8.6, 0.3, "Enhanced\nuser x item matrix"),
    (8.6, 1.9, "Recommender\nbiases / MF (SGD)"),
    (11.0, 1.1, "Evaluate on real\nheld-out stars\nRMSE, HR@10"),
]
for x, y, text in boxes:
    ax.add_patch(FancyBboxPatch((x, y), 1.9 if x < 11 else 1.8, 1.1, boxstyle="round,pad=0.05",
                                facecolor="#e6f2f4", edgecolor="#00798c"))
    ax.text(x + (0.95 if x < 11 else 0.9), y + 0.55, text, ha="center", va="center", fontsize=9)
arrows = [((2.1, 2.45), (3.0, 2.45)), ((4.9, 2.45), (5.8, 2.45)), ((6.75, 1.9), (6.75, 1.4)),
          ((2.1, 0.85), (5.8, 0.85)), ((7.7, 0.85), (8.6, 0.85)), ((9.55, 1.4), (9.55, 1.9)),
          ((10.5, 2.3), (11.0, 1.9))]
for a, b in arrows:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color="#264653"))
ax.text(6.75, 3.25, "alpha is chosen on the validation ratings; alpha = 1 reproduces the original data",
        ha="center", fontsize=9, style="italic")
log.fig("25_rating_enhancement_pipeline.png")

log.save()
print("\nDone.")
