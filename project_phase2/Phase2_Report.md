# COMP 262 Project, Phase 2: Machine Learning Sentiment, Review-Enhanced Ratings and LLMs

**Team 2:** Manav Chaudhary, Harsh Eary, Steven Hao Gong, Rishi Goyal, Parth Kishorbhai Kevadiya, Jasdish Singh
**Dataset:** Amazon Review Data (2018), *All Beauty*, full file (Ni, Li and McAuley, 2019)
**Code:** `team2_phase2_eda.py`, `team2_phase2_ml_sentiment.py`, `team2_phase2_recommender.py`, `team2_phase2_llm.py` (shared rules in `phase2_common.py`). Seed 42 throughout.

---

## 1. Subset selection (step 9)

| | Full file | Unique reviews | Phase 2 subset |
|---|---|---|---|
| Reviews | 371,345 | 346,309 | **10,000** |
| Products / reviewers | 32,586 / 324,038 | | 4,439 / 9,977 |
| Average rating | 4.09 | 4.09 | 4.07 |
| Positive / Neutral / Negative | | | 74.5% / 8.6% / 16.9% |

- **Full file, not the 5-core:** Phase 1's 5-core had only 1,379 unique reviews (below the 2,000 minimum) and 91% were positive.
- **Duplicates removed first:** 6.9% of rows are one review copied to several product variants. We used the same rule as Phase 1 (same reviewer, text and time).
- **All 1,377 Phase 1 reviews excluded** before sampling. This makes the Phase 1 test set unseen for the step 14 comparison.
- **Simple random sample of 10,000**, which keeps the real class mix. That still gives 1,691 negative and 855 neutral reviews to learn from.

## 2. Data exploration of the subset

Full chart set: `figures/eda/E01-E10` (see `EDA_findings.md`).

![Ratings and labels](figures/eda/E01_rating_and_label_distribution.png)

- **Ratings:** the subset matches the full data (61% five-star in both).
- **Length:** median 22 words. 772 long outliers were kept, because TF-IDF normalises for length. 3-4 star reviews are the longest.
- **Wording:** Negative reviews say "waste money" and "doesn't work"; Neutral reviews say "pretty good", "does job" and "just okay".
- **Metadata:** "verified", votes and photos barely relate to the rating (|Spearman| ≤ 0.04). Only "!" relates (0.20). The models therefore use the **text only**.
- **"Five Stars" titles:** 2,786 auto-generated titles restate the rating, so they are removed (label leakage).

![Top words](figures/eda/E08_top_words_and_bigrams.png)

## 3. Pre-processing and text representation (step 10)

The data was **split before any choice was made** (step 11). Every option below was scored by 5-fold cross-validation on the **training set only**, with a balanced Logistic Regression.

| Variant | CV macro-F1 |
|---|---|
| **P1 clean HTML / URLs + lower-case** | **0.671** (chosen) |
| P2 = P1 + expand contractions + remove punctuation | 0.664 |
| P3 = P2 + remove stop words (keep negations) + lemmatise | 0.657 |
| P4 = P2 + remove ALL stop words + lemmatise | 0.618 |
| Bag of words (counts), unigrams | 0.635 |
| TF-IDF unigrams | 0.651 |
| **TF-IDF unigrams + bigrams** | **0.671** (chosen) |
| TF-IDF uni + bi + trigrams | 0.668 |

- **Light cleaning wins.** Stop-word removal deletes "not", "but" and "very", and bigrams such as "not good" need those words. P4 loses 5 points.
- **Why TF-IDF:** it down-weights words that appear everywhere ("product", "use") and up-weights distinctive ones. With `sublinear_tf` and L2 normalisation, long reviews do not dominate. It is sparse, fast, and works very well with linear models.
- **Why bigrams:** they capture negation and phrases ("doesn't work", "not bad", "waste money"). Trigrams add nothing.
- **Why not word embeddings:** averaged embeddings blur negation and word order, and transformer embeddings cost far more compute for a 3-class task that linear models already handle well.

![Pre-processing CV](figures/18_preprocessing_representation_cv.png)

## 4. Models and training (steps 11-12)

- **Split:** 70% train (7,000) / 30% test (3,000), **stratified on the rating value**. Rating shares match to 0.1%.
- **Pipeline:** TF-IDF and the classifier are inside one scikit-learn `Pipeline`, so in every CV fold the vocabulary is learned from that fold's training part only (no leakage).
- **Tuning:** `GridSearchCV` with 5 stratified folds, scored on **macro-F1**, because the classes are imbalanced.

| | Logistic Regression | Linear SVM |
|---|---|---|
| How it works | Learns one weight per word / bigram per class and turns the weighted sum into class probabilities (softmax) | Finds the boundary between classes with the widest margin (one-vs-rest, hinge loss) |
| Grid | C ∈ {0.3, 1, 3, 10, 30}, class_weight ∈ {None, balanced}, min_df ∈ {1, 2} | C ∈ {0.03, 0.1, 0.3, 1, 3}, same others |
| **Best** | C = 1, balanced, min_df = 2 | C = 0.3, balanced, min_df = 2 |
| CV macro-F1 | **0.671 ± 0.015** | 0.647 ± 0.028 |
| Training macro-F1 / accuracy | 0.914 / 0.949 | 0.979 / 0.988 |

- **Balanced class weights win in both models.** Without them, the minority classes are ignored.
- **Overfitting:** the training scores are much higher than CV. The SVM overfits more, which is why it scores lower on CV.
- **Packages:** scikit-learn 1.9, NLTK (stop words, lemmatiser), pandas, matplotlib / seaborn.

![Tuning](figures/19_tuning_curves.png)

## 5. Testing on the 30% split (step 13)

| Model | Accuracy | Macro P | Macro R | **Macro-F1** | F1 Neg | F1 Neu | F1 Pos |
|---|---|---|---|---|---|---|---|
| Always "Positive" baseline | 0.746 | 0.249 | 0.333 | 0.285 | 0.000 | 0.000 | 0.854 |
| **Logistic Regression** | 0.823 | 0.646 | 0.674 | **0.658** | 0.728 | 0.335 | 0.910 |
| Linear SVM | 0.849 | 0.677 | 0.630 | 0.647 | 0.727 | 0.289 | 0.925 |

![Confusion matrices](figures/20_test_confusion_matrices.png)

- **LR is the better sentiment model:** its macro-F1 is higher and it finds more neutral reviews (recall 0.38 vs 0.23).
- **The SVM has higher accuracy** because it predicts "Positive" more often.
- **Neutral is the hardest class.** Neutral reviews mix praise and complaints ("nice but", "okay", "however").
- **What LR learned:** top Negative terms include *not, disappointed, broke, waste*; Neutral, *but, however, okay, not bad, nothing special*; Positive, *great, love, perfect, amazing, love it*.

## 6. Experiment: lexicon vs machine learning on the same data (step 14)

**Design (apples to apples):**
- **Same test reviews:** the exact 1,000 reviews VADER and TextBlob were tested on in Phase 1.
- **Same labels and input text:** same rating-to-label rule and same summary + body text. Each model applies its own pre-processing.
- **No leakage:** none of these reviews were in the ML training data (excluded in step 9).
- **Same metrics,** plus McNemar's test on paired predictions.

| Model | Accuracy | **Macro-F1** | F1 Neg | F1 Neu | F1 Pos | Recall Neu |
|---|---|---|---|---|---|---|
| Always "Positive" | 0.911 | 0.318 | 0.000 | 0.000 | 0.953 | 0.00 |
| VADER (Phase 1) | 0.891 | 0.469 | 0.432 | 0.023 | 0.951 | 0.02 |
| TextBlob (Phase 1) | 0.866 | 0.404 | 0.234 | 0.044 | 0.933 | 0.04 |
| **Logistic Regression** | 0.898 | **0.597** | 0.488 | **0.347** | 0.955 | **0.41** |
| Linear SVM | **0.922** | 0.585 | **0.526** | 0.263 | **0.965** | 0.20 |

![Lexicon vs ML](figures/22_lexicon_vs_ml.png)

| McNemar test (same 1,000 reviews) | Only A right | Only B right | p | Significant? |
|---|---|---|---|---|
| LR vs VADER | 63 | 56 | 0.58 | no |
| SVM vs VADER | 52 | 21 | 0.0004 | yes |
| LR vs TextBlob | 82 | 50 | 0.007 | yes |
| LR vs SVM | 12 | 36 | 0.0007 | yes (SVM) |

- **Both ML models beat both lexicons on macro-F1** (+0.13 for LR over VADER). The gain comes from the minority classes: VADER found 1 of 51 neutral reviews, LR found 21.
- **The SVM is also significantly more accurate than VADER.** LR's accuracy is not significantly different from VADER's: McNemar counts every review equally, and 91% of this sample is positive, where both do well.
- **Domain shift:** the ML models were trained on the full data (75% positive) and tested on the 5-core sample (91% positive), and they still won.

## 7. Enhancing ratings with review text (step 15)

### 7.1 Options from the paper
Chen, Chen and Wang (2015) survey how review text improves recommenders. We considered four options from it.

| Option | Idea | Fit for our data |
|---|---|---|
| **Rating inference / virtual ratings** (Leung et al. 2006; Zhang et al. 2013) | Infer a rating from each review's sentiment and combine it with, or substitute it for, the star rating | **Chosen.** We already have strong sentiment models from Phase 1 and Phase 2 |
| Aspect / feature opinions (multi-criteria ratings) | Rate aspects such as scent, price and packaging separately | Needs aspect extraction; too few reviews per product |
| Review helpfulness / quality weighting (Raghavan et al. 2012) | Trust ratings from helpful reviews more | 86% of reviews have no votes |
| Term-based profiles | Build user / item profiles from words | Content-based; does not improve the rating values themselves |

**Why rating inference:**
- **Stars are coarse and inflated:** 61% are 5 stars, and *"5 stars, but it broke in a week"* looks the same as *"5 stars, best ever"*. The text holds more.
- **Our data showed it:** 2,103 five-star ratings have text that reads clearly lower.

### 7.2 Method

![Pipeline](figures/25_rating_enhancement_pipeline.png)

```
for each training review (user u, item i, star s, text t):
    p = LR.predict_proba(clean(t))                      # Phase 2 sentiment model
    v = p[Neg]*1.34 + p[Neu]*3.0 + p[Pos]*4.81          # expected stars = virtual rating
    (alternative: v = 3 + 2 * VADER_compound(t))        # Phase 1 lexicon
    v = a + b*v      # linear calibration fitted on training stars only
    enhanced[u,i] = alpha*s + (1 - alpha)*v

for alpha in {1.0, 0.9, ..., 0.0}:                      # alpha = 1 is the original data
    train recommender on enhanced ratings; RMSE on validation REAL stars
pick best alpha; retrain on train + validation; evaluate on test REAL stars
```

- **Data:**
  - Full All Beauty file, with product variants merged into 31,770 product families.
  - One rating per user and family, then a 2-core (every user and item has ≥ 2 ratings): **25,988 ratings, 11,679 users, 3,466 products**, density 0.064%.
- **Split:** each user's **latest** rating is the test set (11,679); their previous one is validation (1,723); the rest is training.
- **Recommenders:**
  - Bias baseline (global mean + user bias + item bias).
  - Matrix factorisation (Funk SVD, 16 factors, SGD).
  - Both are implemented in NumPy.
- **Metrics:**
  - RMSE / MAE against the **real** held-out stars.
  - HR@10 / NDCG@10: each liked test item is ranked against 99 random unrated items.
- **Calibration:** with balanced class weights, LR's raw virtual ratings averaged 3.71 vs 4.20 for stars. A linear fit on training stars puts them on the right scale.

### 7.3 Results

| Model | Ratings used | Test RMSE | MAE | HR@10 | NDCG@10 |
|---|---|---|---|---|---|
| Global mean | | 1.260 | 0.998 | | |
| Bias baseline | Original stars | 1.2128 | 0.936 | 0.231 | 0.121 |
| Bias baseline | Enhanced (best α = 1.0, i.e. unchanged) | 1.2128 | 0.936 | 0.231 | 0.120 |
| Matrix factorisation | Original stars | 1.2171 | 0.925 | 0.143 | 0.077 |
| **Matrix factorisation** | **Enhanced, LR virtual (α = 0.7)** | **1.2119** | 0.933 | **0.145** | **0.078** |
| Matrix factorisation | Enhanced, VADER virtual (α = 0.7) | 1.2138 | 0.937 | 0.148 | 0.075 |
| Popularity | | | | 0.352 | 0.160 |

**Scenario 2, stars missing for part of the training reviews** (the main use case in the paper). Test RMSE for matrix factorisation:

| Training reviews without a star | 25% | 50% | 75% |
|---|---|---|---|
| Drop those reviews | 1.2274 | 1.2399 | 1.2544 |
| Fill with the global mean | 1.2232 | 1.2347 | 1.2472 |
| Fill with VADER virtual rating | 1.2198 | 1.2264 | 1.2348 |
| **Fill with LR virtual rating** | **1.2173** | **1.2187** | **1.2201** |

![Missing stars](figures/26_recommender_missing_stars.png)

- **When every review has stars:** text adds a small gain for matrix factorisation (RMSE −0.4%, HR@10 +1.4%) and none for the bias model. Stars and text mostly agree (r = 0.74).
- **When stars are missing:** virtual ratings clearly help. With 75% of stars hidden, LR virtual ratings keep RMSE at 1.220, almost the full-data 1.217, while dropping those reviews gives 1.254. The bias model shows the same pattern.
- **LR beats VADER as a rating source:** correlation with stars is 0.74 vs 0.57.
- **Honest limits:**
  - The data is extremely sparse: 95% of users wrote one review.
  - Popularity ranks better than both personalised models.
  - Gains in this setting are modest.

## 8. LLM tasks with local Hugging Face models (steps 16-17)

| | facebook/bart-large-cnn | Qwen/Qwen2.5-1.5B-Instruct |
|---|---|---|
| Type | Encoder-decoder summariser (fine-tuned on news) | Instruction-tuned chat LLM |
| Why | Standard dedicated summariser | Follows a prompt (length, style, rules); small enough for a laptop CPU |
| Settings | 4-beam search, 60-85 tokens, no_repeat_ngram = 3 | Greedy decoding for summaries; temperature 0.3, top_p 0.9 for the reply; repetition_penalty 1.05 |
| Runs | Locally on CPU, no API | Locally on CPU, no API |

### 8.1 Summaries of 10 reviews over 100 words
- **Selection:** 2 random reviews per star rating (101-400 words), so happy, mixed and unhappy reviews are all covered.
- **Prompt design:**
  - System role.
  - Explicit length range (40-60 words).
  - What to keep (verdict, reasons, problems).
  - Third person, one paragraph.
  - "Do not add information."
  - Review fenced in `"""`.
  - Star rating given as context.
  - One self-correction turn if the length is off.

| | BART | Qwen |
|---|---|---|
| Within 40-60 words | 7 / 10 | **9 / 10** |
| Average length | 54.9 words | 53.0 words |
| Style | Copies the first sentences (extractive, first person) | Rewrites in its own words (abstractive, third person) |
| Average time per summary (CPU) | 15 s | 34 s |

**Review 1** (5 stars, 146 words: a Waterpik water flosser)
- **BART (44 words):** *Very happy with this unit - waterpik water flosser ultra wp100. I replaced a Conair interplak which was wonderful while it lasted...but very short lived, just a little over a year and on the hunt again for another. I love the pressure it has.*
- **Qwen (46 words):** *The reviewer is very satisfied with their WaterPik Ultra WP100 water flosser, replacing an old Conair Interplak. They appreciate its consistent performance, comfortable pressure settings, and convenient design. While they hope it lasts longer, they express love for the product and have purchased an extended warranty.*

**Review 2** (1 star, 120 words: herbal hormone supplements)
- **BART (40 words):** *Transladies, I highly recommend avoiding this and similar products. Phytoestrogens and herbal supplements are NOT nearly as effective as prescription strength, bioidentical medications. I took pueraria mirifica and other herbals for over six months and saw virtually no effects whatsoever.*
- **Qwen (46 words):** *The reviewer strongly advises against using phytoestrogen and herbal supplements due to their ineffectiveness compared to prescription bioidentical hormones. The reviewer experienced significant delays in starting hormone replacement therapy after discontinuing these products, which contrasts sharply with the rapid benefits seen when switching to prescription medication.*

- **Verdict:** Qwen gives the better summaries. It covers the whole review (BART misses the warranty and the delay) and keeps the length.
- **Limits:**
  - One Qwen summary (review 3) stayed at 75 words even after the retry.
  - One (review 8) calls a lash-growth serum a "mascara". Small LLMs can still add wrong details, so summaries should be checked.

### 8.2 Customer service reply to a question
**Selected review** (4 stars; 2 question sentences found by a question-pattern search over 49 candidates):
> Love the face wash. It really does make your skin feel tingly-fresh and clean. HOWEVER... what is with the pricing? The price is "$9.65 ($4.82/count)". What does this mean? ...

**Prompt iterations (prompt-engineering record):**

| Version | Change | Result |
|---|---|---|
| v1 | Role + rules ("do not invent facts"), temperature 0.7 | Contradicted itself ("one bottle at $9.65 ... includes both bottles") and invented facts |
| v2 | Stricter rules ("you do not know the pack size"), tested greedy / 0.3 / 0.7 | Still made up reasons ("bulk discounts are offered") |
| **v3** | **Grounding:** a "known facts" block the reply may use (taken from the review itself), temperature 0.3, shorten-if-too-long turn | Correct, consistent answer |

**Final reply (v3, 67 words).** The first draft was 130 words, so one "rewrite in 70 to 90 words" turn shortened it.
> Dear customer,
> Thank you for your positive feedback and understanding. We appreciate the clarification on the price. The listing shows "$9.65 ($4.82/count)" for one bottle, which is correct. We've reviewed the pricing and will work to improve clarity in the future.
> If you have any other questions or concerns, please don't hesitate to reach out.
> Thank you again for choosing us!
> Best regards,
> The Customer Care Team

- **Good:** the facts are correct (one bottle for $9.65), there is no invented policy, it offers a next step, and it stays within the word limit.
- **Weaker:** the longer first draft explained "/count" better and mentioned what the customer liked. Shortening traded some warmth for length. Both versions are in `results/23_llm_service_reply.json`.

**Lesson:** a 1.5B model will not reliably admit what it does not know. Grounding it with facts, the way a support agent would read them from the product listing, is what makes the reply trustworthy.

## 9. Conclusions (Phase 2)
- **ML beats the lexicons** on the same 1,000 reviews: macro-F1 0.597 (LR) vs 0.469 (VADER). The gain comes from neutral and negative reviews.
- **Light pre-processing + TF-IDF bigrams + balanced Logistic Regression** is the best setup. Removing stop words hurts sentiment models.
- **Review text can stand in for missing ratings:** with 75% of stars missing, LR virtual ratings almost match the full-data recommender. With all stars present the gain is small.
- **Local LLMs work for summaries,** with an instruction-tuned model better than a news summariser. Replies need grounding to avoid invented facts.

## 10. Assumptions
- The star rating is the true sentiment (4-5 Positive, 3 Neutral, 1-2 Negative).
- Same reviewer + text + timestamp = the same review (variant copy).
- Asins that share copied reviews are variants of one product.
- A user's latest rating is the right test case (temporal split).
- The facts given to the reply model are true (they come from the review itself).

## 11. References
1. Ni, J., Li, J., & McAuley, J. (2019). Justifying recommendations using distantly-labeled reviews and fine-grained aspects. *EMNLP-IJCNLP 2019.* https://nijianmo.github.io/amazon/index.html
2. Chen, L., Chen, G., & Wang, F. (2015). Recommender systems based on user reviews: the state of the art. *User Modeling and User-Adapted Interaction, 25*(2), 99-154.
3. Leung, C. W. K., Chan, S. C. F., & Chung, F. L. (2006). Integrating collaborative filtering and sentiment analysis: A rating inference approach. *ECAI 2006 Workshop on Recommender Systems.*
4. Zhang, W., Ding, G., Chen, L., Li, C., & Zhang, C. (2013). Generating virtual ratings from Chinese reviews to augment online recommendations. *ACM TIST, 4*(1).
5. Raghavan, S., Gunasekar, S., & Ghosh, J. (2012). Review quality aware collaborative filtering. *RecSys 2012.*
6. Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *IEEE Computer, 42*(8).
7. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12.*
8. Lewis, M. et al. (2020). BART: Denoising sequence-to-sequence pre-training. *ACL 2020.*
9. Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
10. Hutto, C. J., & Gilbert, E. (2014). VADER. *ICWSM-14.*
11. McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions. *Psychometrika, 12*(2).

## Appendix: Phase 2 project plan (owners to confirm)

| Week | Task | Owner |
|---|---|---|
| 9-10 | Subset, exploration, pre-processing | Manav Chaudhary, Rishi Goyal |
| 10-11 | ML models, tuning, lexicon vs ML experiment | Steven Hao Gong, Harsh Eary |
| 11-12 | Recommender (rating enhancement) and LLM tasks | Parth Kishorbhai Kevadiya, Jasdish Singh |
| 13-14 | Report and presentation | All |
