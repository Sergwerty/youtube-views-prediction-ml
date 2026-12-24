# What Makes a YouTube Video Popular?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sergwerty/youtube-views-prediction-ml/blob/main/youtube_engagement_project.ipynb)

An end-to-end machine learning project on YouTube data that I scraped myself. It covers data collection (web scraping without the official API), cleaning, exploratory data analysis, regression, classification, clustering and PCA.

**Author:** Seryozha Hayrapetyan
**Supervisor:** Varazdat Avetisyan
**Repository:** [github.com/Sergwerty/youtube-views-prediction-ml](https://github.com/Sergwerty/youtube-views-prediction-ml) 
**Website:** [youtube-views-prediction-ml.vercel.app](https://youtube-views-prediction-ml.vercel.app/) 
**Course:** Algorithms and Programming Systems (Machine Learning), French University in Armenia (UFAR), 2026–2027 
**Data collected:** 30 November and 15 December 2026

---

## Problem

> Given the characteristics of a YouTube video and its channel, can we predict how many views it will get, and whether it will be popular?

| Task | Type | Target |
|---|---|---|
| 1 | Regression | `log_views` = log(1 + views) |
| 2 | Binary classification | `popular` = 1 if views per day are in the top 20% of the training set (90,298 views per day) |
| 3 | Clustering + PCA | none: find types of videos |

---

## Key Findings

- **The channel explains 83% of the variation in views**, and the subscriber count works almost like a channel ID. A random train/test split therefore lets a model "recognise" channels, and its scores look better than they really are.
- **Models were therefore tuned and tested on channels they had never seen** (channel-grouped cross-validation and a channel-grouped train/validation/test split).
- On a random split, Random Forest looks best (CV R² 0.76). On new channels it drops to 0.41. **The regularised Lasso and Logistic Regression are the most reliable models on new channels.**
- **Realistic performance on a new channel (average over 20 channel splits):** Lasso R² **0.41**, Logistic Regression F1 **0.50** and ROC-AUC **0.81**.
- **Fixed test set (24 unseen channels, 461 videos):** the hardest of those 20 splits, because only 10% of its videos are popular (20% in training).
  - **Lasso regression:** R² **0.292**, RMSE **2.438**, MAE **1.961** (baseline: R² -0.321, RMSE 3.330).
  - **Logistic Regression** (threshold 0.56): accuracy 0.711, F1 **0.231**, ROC-AUC **0.685**, PR-AUC 0.204 (random guessing: 0.100).
- **More channels made the models better.** Going from 1,200 videos (47 channels) to 2,400 videos (117 channels) raised the average channel-split R² from 0.30 to 0.41 and ROC-AUC from 0.77 to 0.81, with a smaller spread.
- **Channel size and video age drive most of the views.** Longer videos and shorter titles add smaller effects. These are associations, not causes.

| Split | Lasso R² | Logistic Regression F1 | ROC-AUC |
|---|---|---|---|
| Random (5-fold) | 0.522 | 0.558 | 0.844 |
| New channels (20 repeats, mean) | 0.407 | 0.503 | 0.806 |
| Time (newest 20%) | 0.340 | 0.519 | 0.683 |

---

## Dataset

- Scraped with `requests` and `BeautifulSoup` in two rounds: the pages of 40 channels and the "related videos" shown next to their videos (1,200 videos, 30 November 2026), then 1,200 videos from about 70 new channels, at most 18 per channel (15 December 2026). `robots.txt` is respected: channel and video pages are allowed, search pages are not.
- **2,400** raw videos, **22** raw columns.
- **2,395** videos from **117** channels after cleaning, in **15** categories.
- **15** model features: `log_duration`, `log_age_days`, `log_subscribers`, `title_length`, `title_word_count`, `title_upper_ratio`, `title_has_number`, `title_has_question`, `title_has_exclaim`, `n_tags`, `description_length`, `n_hashtags`, `publish_weekday`, `publish_month`, `category` (one-hot encoded).
- **Not used as features (data leakage):** `views`, `likes`, `views_per_day`, `popular`.
- About 83% of the videos were published in 2026.

**Scraping ethics:** YouTube's terms restrict automated collection. The scraper follows `robots.txt`, sends a clear User-Agent, pauses 2 to 4 seconds between requests, collects only public data and was used only for this course project. The saved snapshot (`data/youtube_raw.csv`) means the analysis never needs to scrape again.

---

## Workflow

**Part I: Data**
Data source → Collection → Understanding → Cleaning → Feature engineering → EDA → Findings

**Part II: Machine learning**
Problem definition → Channel-grouped train/validation/test split → Preprocessing pipeline → Model training and tuning → Evaluation → Comparison → Best model → Final test → Interpretation → Clustering and PCA → Robustness checks

---

## Data Cleaning

- 0 duplicates.
- Text converted to numbers and dates (`"67 million views"`, `"1d ago"`, `"49:40"`).
- 5 invalid rows removed: 1 live stream, 1 video without a valid duration, 3 videos without views.
- `comments_text` (100% empty) and `is_family_safe` (False for only 3 videos) dropped. Likes (0.5% missing) are flagged and never used as a feature. The one missing subscriber count is imputed inside the pipeline.
- Outliers kept on purpose: 22 videos with extreme views (hits of up to 989,653,444 views and news clips or lectures with fewer than 1,000) and 12 videos longer than 332 minutes. They're real, and log transforms limit their influence.

## Preprocessing (inside a scikit-learn pipeline)

- `SimpleImputer(strategy="median")` and `StandardScaler` for numeric features.
- `OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist")` for the category, so rare categories are grouped using the training data only.
- The popularity threshold is computed on the training set only.

---

## Models

| Regression | Classification |
|---|---|
| Baseline (mean) | Baseline (most frequent class) |
| Linear Regression | Logistic Regression |
| Ridge, Lasso | Decision Tree |
| Decision Tree | KNN |
| KNN | Naive Bayes |
| SVR | SVC |
| Random Forest | Random Forest |
| Gradient Boosting | Gradient Boosting |

Every model is tuned with `GridSearchCV` and 5-fold **channel-grouped** cross-validation (`GroupKFold`). Regression is selected by RMSE, classification by PR-AUC (average precision), and the decision threshold of the classifier is tuned on the validation set. The final models are chosen by their mean rank over four criteria (two from cross-validation, two from the validation channels).

### Regression (cross-validation on the training channels, and validation channels)

| Model | CV R² (random split) | CV R² (new channels) | CV RMSE (new channels) | Validation RMSE | Validation R² |
|---|---|---|---|---|---|
| Baseline (mean) | -0.004 | -0.193 | 2.502 | 1.838 | -0.012 |
| Linear Regression | 0.641 | 0.421 | 1.711 | 1.850 | -0.025 |
| Ridge (alpha 100) | 0.628 | **0.465** | **1.647** | 1.743 | 0.090 |
| **Lasso (alpha 0.05)** | 0.618 | 0.462 | 1.652 | 1.697 | 0.138 |
| Decision Tree | 0.659 | 0.309 | 1.877 | 2.010 | -0.211 |
| KNN | 0.597 | 0.292 | 1.898 | **1.679** | **0.156** |
| SVR | 0.644 | 0.434 | 1.690 | 1.740 | 0.093 |
| Random Forest | **0.763** | 0.407 | 1.733 | 1.769 | 0.063 |
| Gradient Boosting | 0.755 | 0.425 | 1.704 | 1.697 | 0.137 |

Lasso is 2nd on all four selection criteria and has the best mean rank.

### Classification

| Model | CV PR-AUC (random split) | CV PR-AUC (new channels) | Validation PR-AUC | Validation ROC-AUC | Validation F1 |
|---|---|---|---|---|---|
| Baseline | 0.200 | 0.200 | 0.185 | 0.500 | 0.000 |
| **Logistic Regression (C 1)** | 0.645 | 0.499 | 0.433 | **0.799** | **0.503** |
| Decision Tree | 0.564 | 0.416 | 0.387 | 0.697 | 0.394 |
| KNN | 0.607 | 0.368 | 0.401 | 0.743 | 0.020 |
| Naive Bayes | 0.435 | 0.296 | 0.379 | 0.711 | 0.436 |
| SVC | 0.609 | 0.492 | 0.430 | 0.798 | 0.303 |
| Random Forest | 0.683 | **0.509** | 0.387 | 0.742 | 0.448 |
| Gradient Boosting | **0.720** | 0.506 | **0.472** | 0.793 | 0.437 |

Logistic Regression has the best mean rank: 1st on validation ROC-AUC and F1, and much faster and easier to interpret than the ensembles.

---

## Interpretation

- **Permutation importance** (test set): `log_subscribers` and `log_age_days` dominate both models. Duration and category add a little for regression. Shuffling the category even improves the classifier on the test channels, so the category effects don't carry over to new channels.
- **Lasso coefficients** (per +1 standard deviation): subscribers +0.92, age +0.85, duration +0.27, title length -0.34. Lasso (trained on the training channels) sets 13 of its 25 coefficients to 0.
- **Logistic Regression:** age -1.80 (popularity is measured per day, and recent videos earn views fastest), subscribers +1.25.
- **Error analysis:** errors are grouped by channel. MIT OpenCourseWare and Khan Academy are strongly over-predicted, LastWeekTonight and AdeleVEVO under-predicted, because the model knows the size of a channel but not how engaged its audience is.

## Clustering and PCA

K-means with k = 4 on 5 scaled features (`log_subscribers`, `log_age_days`, `log_duration`, `title_length`, `n_tags`). The elbow is smooth and the silhouette score is low for every k (0.181 to 0.212), so the clusters summarise a continuum rather than separate groups.

| Cluster | Videos | Description | Popular |
|---|---|---|---|
| 0 | 720 | Smaller channels, longer videos, few tags | 13% |
| 1 | 517 | Biggest channels, older videos, short titles, highest views | 23% |
| 2 | 524 | Brand-new short videos with long titles | 22% |
| 3 | 634 | Videos with many tags | 15% |

**PCA:** PC1 28.9% and PC2 23.3% (52.2% together). PC1 = old videos with short titles, PC2 = big channels with many tags.

---

## Limitations

- Non-random sample (chosen channels and YouTube's recommendations), mostly recent videos.
- 117 channels (69 in training); the scores still depend a lot on which channels are tested.
- Two scraping dates; subscribers were measured on the scraping day, not the publishing day.
- No thumbnails, title meaning or recommendation data.
- The share of popular videos differs between channel splits (10% in the test set, 20% in training).

## Future Work

- Add a channel engagement feature (average views of the channel's earlier videos).
- Collect more channels, especially small and Armenian ones.
- Add text features from titles (TF-IDF).
- Track views over time and record subscribers at publishing time.
- Host the website (see below) online, so it works without installing Python, and retrain its models automatically when new videos are scraped.

---

## Website

`webapp/` is the website of the project, built on the final models of the notebook (Lasso for views, Logistic Regression for popularity).

- **Test your video:** describe a video and see it as a video card with the predicted views, the likely range, views per day, the chance of being popular, where it lands among the 2,395 videos, and the factors that raised or lowered the prediction. Up to 3 versions can be compared side by side.
- **How it works:** the project as a short story with the real results: data, steps, comparison of all models, final test, choice of models and limitations.
- **Explore data:** filter the 2,395 videos by category, duration and channel size, on a chart and in a searchable table.

```bash
pip install -r webapp/requirements.txt
python -m webapp
```

Then open `http://127.0.0.1:8000`. Install, test and deploy steps (including Docker) are in [`webapp/README.md`](webapp/README.md).

## Repository Structure

```
├── youtube_engagement_project.ipynb   # full analysis with explanations (main deliverable)
├── youtube_engagement_project.py      # the same code as a script, with shorter comments
├── webapp/                            # website: FastAPI backend + React frontend (see webapp/README.md)
├── Dockerfile                         # one image with the whole website
├── requirements.txt                   # Python packages and versions
├── data/
│   ├── youtube_raw.csv                # scraped snapshot (2,400 videos), exactly as collected
│   ├── youtube_raw_first_1200.csv     # the first scraping round, kept as a backup
│   ├── youtube_cleaned.csv            # after cleaning
│   ├── youtube_features.csv           # after feature engineering
│   ├── youtube_train.csv              # training set (channel split)
│   ├── youtube_validation.csv         # validation set (channel split)
│   ├── youtube_test.csv               # test set (channel split)
│   ├── regression_results.csv         # regression model comparison
│   ├── classification_results.csv     # classifier comparison
│   ├── final_test_results.csv         # final test scores
│   ├── robustness_results.csv         # random, channel and time splits
│   ├── youtube_test_predictions.csv   # predictions for every test video
│   └── youtube_clusters.csv           # K-means cluster of every video
└── figures/                           # the 24 figures of the notebook, numbered in order
```

## How to Run

**In Google Colab:** click the **Open in Colab** button at the top. The first code cell downloads the project and installs any missing library, so you can run the notebook with *Runtime → Run all*.

**On your computer:** requires Python 3.12 or newer. Download the project and open a terminal in its folder:

```bash
git clone https://github.com/Sergwerty/youtube-views-prediction-ml.git
cd youtube-views-prediction-ml
pip install -r requirements.txt
jupyter notebook youtube_engagement_project.ipynb
```

Or run the script version:

```bash
python youtube_engagement_project.py
```

The notebook and the script reuse `data/youtube_raw.csv`, so nothing is scraped again. To scrape a fresh snapshot of the 40 original channels instead (1,200 videos, more than one hour), set `FORCE_SCRAPING = True` in the settings cell. With `random_state = 42` everywhere, a run reproduces the numbers above.

Main libraries: `requests`, `beautifulsoup4`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`. The website uses `fastapi` and React (see `webapp/README.md`).
