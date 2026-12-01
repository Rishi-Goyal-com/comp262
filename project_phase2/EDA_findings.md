# Phase 2 Data Exploration: Key Findings (Team 2, All Beauty)

Charts are in `figures/eda/`. They are produced by `team2_phase2_eda.py`, and the numbers are in `results/eda_phase2_summary.json`.

**Data:** the full All Beauty file has 371,345 rows, 32,586 products and 324,038 reviewers. The **ML subset** is 10,000 random unique reviews, with every Phase 1 review excluded (seed 42).

| Chart | What it shows | Key finding |
|---|---|---|
| E01 | Ratings and labels | Subset matches the full data (61% five-star in both). Labels: 74.5% Positive, 16.9% Negative, 8.6% Neutral, so it is far less skewed than the Phase 1 5-core (91% Positive). |
| E02 | Missing values, duplicates | `image` 98%, `vote` 86% and `style` 66% missing; text fields under 0.1%. 6.9% of rows are the same review copied to other variants (74% in the 5-core). |
| E03 | Reviews over time | Volume peaks in 2016; average rating stays between about 3.9 and 4.2 every year. |
| E04 | Long tail | 95% of reviewers wrote one review and 42% of products have one review, so collaborative filtering on this data is very sparse. |
| E05 | Review length | Median 22 words; IQR fence 103 words (772 long outliers kept). 3-4 star reviews are the longest, 1 and 5 star the shortest. |
| E06 | Attributes by rating | Verified share is flat (85-89%), so it does not predict sentiment. 1-star reviews get helpful votes most often (19%). About a quarter of titles are just "Five Stars" etc. at every rating. |
| E07 | Writing style | 30% of Positive reviews use "!", vs 14% Negative and 9% Neutral. Questions are rare (2-3%). |
| E08 | Top words and pairs | Negative: "waste money", "doesn't work", "didn't work". Neutral: "pretty good", "does job", "just okay". Positive: "great product", "works great", "highly recommend". |
| E09 | Word clouds | Same story visually; Neutral shares many words with Positive, which is why Neutral is the hardest class. |
| E10 | Correlations | Only "!" count correlates with rating (0.20); length, votes, photos and verified are near zero, so the text itself carries the signal. |

## What this means for modelling
- Use **macro-F1**, because classes are imbalanced (Neutral is only 8.6%).
- Use **class weights** so the minority classes are not ignored.
- Use **word pairs (bigrams)**: phrases like "doesn't work" and "not bad" flip the meaning of single words.
- **Keep negation words**: removing all stop words, including "not", lowered cross-validated macro-F1 from 0.671 to 0.618. Drop the "N Stars" titles because they leak the label.
- Metadata columns (verified, votes, image) add almost nothing, so the models use text only.
