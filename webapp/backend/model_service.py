"""
Loads the two final models of the project and turns a visitor's video into the 15 model features.

The models are the ones selected in the notebook (youtube_engagement_project.py, sections 10 to 13):
  * Lasso (alpha 0.05) predicting log_views = log(1 + views)
  * Logistic Regression (C 1, class_weight "balanced") predicting popular, decision threshold 0.56
Both are fitted on the training + validation channels with the notebook's preprocessing pipeline.

The project never saved fitted models to disk, so `scripts/build_models.py` performs that exact fit once
(the same pipeline as the notebook) and stores it in webapp/models/. The API only loads those files.
If they are missing, or were saved with another scikit-learn version, they are rebuilt once with the same code.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

log = logging.getLogger("views_predictor")

WEBAPP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.dirname(WEBAPP_DIR)
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(PROJECT_DIR, "data"))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(WEBAPP_DIR, "models"))

# ---------------------------------------------------------------- settings of the notebook (do not change)
RANDOM_STATE = 42
NUMERIC_FEATURES = ["log_duration", "log_age_days", "log_subscribers", "title_length", "title_word_count",
                    "title_upper_ratio", "title_has_number", "title_has_question", "title_has_exclaim",
                    "n_tags", "description_length", "n_hashtags", "publish_weekday", "publish_month"]
CATEGORICAL_FEATURES = ["category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LASSO_ALPHA = 0.05          # selected in section 12 of the notebook
LOGREG_C = 1                # selected in section 12 of the notebook
DECISION_THRESHOLD = 0.56   # tuned on the validation set (section 12.4)

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def make_pipeline_for(model):
    """The notebook's preprocessing: median imputation + scaling for numbers, one-hot encoding for the category."""
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
         CATEGORICAL_FEATURES)])
    return Pipeline([("prep", preprocessor), ("model", model)])


def load_splits() -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(os.path.join(DATA_DIR, f"youtube_{name}.csv")) for name in ("train", "validation", "test")}


def build_models() -> tuple[Pipeline, Pipeline, dict]:
    """Fit the final models exactly as the notebook did (train + validation channels)."""
    splits = load_splits()
    dev = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    reg = make_pipeline_for(Lasso(alpha=LASSO_ALPHA, max_iter=50000)).fit(dev[FEATURES], dev["log_views"])
    clf = make_pipeline_for(LogisticRegression(C=LOGREG_C, class_weight="balanced", max_iter=5000)
                            ).fit(dev[FEATURES], dev["popular"])
    # typical error on channels the model has not seen: out-of-fold predictions with channel-grouped folds
    oof = cross_val_predict(make_pipeline_for(Lasso(alpha=LASSO_ALPHA, max_iter=50000)), dev[FEATURES],
                            dev["log_views"], groups=dev["channel_id"],
                            cv=GroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE))
    features = pd.read_csv(os.path.join(DATA_DIR, "youtube_features.csv"))
    train_ids = set(splits["train"]["video_id"])
    meta = {
        "sklearn_version": sklearn.__version__,
        "typical_error_log": float(mean_absolute_error(dev["log_views"], oof)),
        "popular_threshold_views_per_day": float(
            features.loc[features["video_id"].isin(train_ids), "views_per_day"].quantile(0.8)),
        "decision_threshold": DECISION_THRESHOLD,
        "lasso_alpha": LASSO_ALPHA,
        "logreg_C": LOGREG_C,
        "training_videos": int(len(dev)),
        "training_channels": int(dev["channel_id"].nunique()),
    }
    return reg, clf, meta


def save_models(reg, clf, meta, model_dir: str = MODEL_DIR) -> None:
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(reg, os.path.join(model_dir, "lasso_views.joblib"))
    joblib.dump(clf, os.path.join(model_dir, "logreg_popular.joblib"))
    with open(os.path.join(model_dir, "model_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


def load_models(model_dir: str = MODEL_DIR) -> tuple[Pipeline, Pipeline, dict]:
    paths = [os.path.join(model_dir, f) for f in ("lasso_views.joblib", "logreg_popular.joblib", "model_meta.json")]
    if all(os.path.exists(p) for p in paths):
        with open(paths[2], encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta.get("sklearn_version") == sklearn.__version__:
            return joblib.load(paths[0]), joblib.load(paths[1]), meta
        log.warning("Saved models were made with scikit-learn %s, this is %s: rebuilding them with the notebook's code.",
                    meta.get("sklearn_version"), sklearn.__version__)
    else:
        log.warning("No saved models in %s: building them once with the notebook's code.", model_dir)
    reg, clf, meta = build_models()
    try:
        save_models(reg, clf, meta, model_dir)
    except OSError as exc:  # read-only file system: keep them in memory
        log.warning("Could not save the models: %s", exc)
    return reg, clf, meta


# ---------------------------------------------------------------- the visitor's video -> model features
@dataclass
class VideoInput:
    title: str
    category: str
    duration_seconds: float
    subscribers: float
    days_after_upload: int
    upload_weekday: int          # 0 = Monday ... 6 = Sunday (as pandas day_of_week in the notebook)
    upload_month: int            # 1 ... 12
    n_tags: int
    description: str


def resolve_upload(days_after_upload: int, upload_weekday: int | None, upload_month: int | None,
                   upload_date: date | None, today: date | None = None) -> tuple[int, int]:
    """Weekday and month of the upload. An explicit date wins; otherwise the month is the one of today - age."""
    if upload_date is not None:
        return upload_date.weekday(), upload_date.month
    today = today or date.today()
    implied = today - timedelta(days=int(days_after_upload))
    weekday = implied.weekday() if upload_weekday is None else int(upload_weekday)
    month = implied.month if upload_month is None else int(upload_month)
    return weekday, month


def prepare_features(v: VideoInput) -> pd.DataFrame:
    """Same feature engineering as section 6 of the notebook."""
    title, description = v.title, v.description
    duration_min = v.duration_seconds / 60
    return pd.DataFrame([{
        "log_duration": np.log1p(duration_min),
        "log_age_days": np.log1p(max(1, int(v.days_after_upload))),
        "log_subscribers": np.log1p(v.subscribers),
        "title_length": len(title),
        "title_word_count": len(title.split()),
        "title_upper_ratio": sum(ch.isupper() for ch in title) / max(1, sum(ch.isalpha() for ch in title)),  # as the notebook
        "title_has_number": int(re.search(r"\d", title) is not None),   # same regex as the notebook
        "title_has_question": int("?" in title),
        "title_has_exclaim": int("!" in title),
        "n_tags": int(v.n_tags),
        "description_length": len(description),
        "n_hashtags": (title + " " + description).count("#"),
        "publish_weekday": int(v.upload_weekday),
        "publish_month": int(v.upload_month),
        "category": v.category,
    }])


# ---------------------------------------------------------------- explanations
def fmt_count(x: float) -> str:
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= limit:
            s = f"{x / limit:.1f}".rstrip("0").rstrip(".")
            return f"{s}{suffix}"
    return f"{x:.0f}"


def fmt_duration(seconds: float) -> str:
    s = int(round(seconds))
    h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def contributions(pipe: Pipeline, row: pd.DataFrame, coef: np.ndarray) -> list[dict]:
    """Contribution of every original feature = coefficient x transformed value (scaled numbers, one-hot category)."""
    prep = pipe.named_steps["prep"]
    values = prep.transform(row)[0]
    names = prep.get_feature_names_out()
    out: dict[str, dict] = {}
    for name, value, c in zip(names, values, coef):
        original = "category" if name.startswith("cat__") else name.split("__", 1)[1]
        item = out.setdefault(original, {"feature": original, "contribution": 0.0, "coefficient": 0.0,
                                         "scaled_value": None, "used": False})
        item["contribution"] += float(value * c)
        if original == "category":
            if value == 1:
                item["coefficient"] = float(c)
                item["scaled_value"] = 1.0
                item["encoded_as"] = name.replace("cat__category_", "").replace("infrequent_sklearn", "other (rare)")
            item["used"] = bool(item["used"] or abs(c) > 0)
        else:
            item["coefficient"] = float(c)
            item["scaled_value"] = float(value)
            item["used"] = bool(abs(c) > 0)
    return list(out.values())


LABELS = {
    "log_subscribers": "Channel subscribers", "log_age_days": "Days after upload", "log_duration": "Duration",
    "title_length": "Title length", "title_word_count": "Words in title", "title_upper_ratio": "Capital letters",
    "title_has_number": "Number in title", "title_has_question": "Question mark", "title_has_exclaim": "Exclamation mark",
    "n_tags": "Number of tags", "description_length": "Description length", "n_hashtags": "Hashtags",
    "publish_weekday": "Upload day", "publish_month": "Upload month", "category": "Category",
}


def describe(feature: str, v: VideoInput, row: pd.Series, category_note: str | None) -> tuple[str, str, bool]:
    """(subject of the sentence, value shown in the details view, compare with the data?)."""
    t = v.title
    if feature == "category":
        subject = f"Category: {v.category}"
        if category_note:
            subject += " (grouped with other rare categories)"
        return subject, v.category, False
    if feature == "log_subscribers":
        return f"{fmt_count(v.subscribers)} subscribers", f"{v.subscribers:,.0f}", True
    if feature == "log_age_days":
        return f"Measuring {plural(int(v.days_after_upload), 'day')} after upload", f"{int(v.days_after_upload)} days", True
    if feature == "log_duration":
        return f"A {fmt_duration(v.duration_seconds)} duration", fmt_duration(v.duration_seconds), True
    if feature == "title_length":
        return f"A {len(t)}-character title", f"{len(t)} characters", True
    if feature == "title_word_count":
        return f"{plural(len(t.split()), 'word')} in the title", str(len(t.split())), True
    if feature == "title_upper_ratio":
        pct = row["title_upper_ratio"] * 100
        return f"{pct:.0f}% capital letters in the title", f"{pct:.0f}%", True
    if feature == "title_has_number":
        has = bool(row["title_has_number"])
        return ("A number in the title" if has else "No number in the title"), ("yes" if has else "no"), False
    if feature == "title_has_question":
        has = bool(row["title_has_question"])
        return ("A question mark in the title" if has else "No question mark in the title"), ("yes" if has else "no"), False
    if feature == "title_has_exclaim":
        has = bool(row["title_has_exclaim"])
        return ("An exclamation mark in the title" if has else "No exclamation mark in the title"), ("yes" if has else "no"), False
    if feature == "n_tags":
        return plural(int(v.n_tags), "tag"), str(int(v.n_tags)), True
    if feature == "description_length":
        n = int(row["description_length"])
        return (f"A {n:,}-character description" if n else "An empty description"), f"{n:,} characters", True
    if feature == "n_hashtags":
        return plural(int(row["n_hashtags"]), "hashtag"), str(int(row["n_hashtags"])), True
    if feature == "publish_weekday":
        return f"Uploading on a {WEEKDAYS[v.upload_weekday]}", WEEKDAYS[v.upload_weekday], False
    if feature == "publish_month":
        return f"Uploading in {MONTHS[v.upload_month - 1]}", MONTHS[v.upload_month - 1], False
    return LABELS.get(feature, feature), "", False


def explain(pipe: Pipeline, coef: np.ndarray, intercept: float, v: VideoInput, row_df: pd.DataFrame,
            target: str) -> dict:
    """Plain-language factors. Both models are linear in a log scale, so a contribution c multiplies the
    quantity by e^c: (1 + views) for Lasso, the odds of being popular for Logistic Regression."""
    row = row_df.iloc[0]
    raw = contributions(pipe, row_df, coef)
    what = "the estimate" if target == "views" else "the chance of being popular"
    factors = []
    for item in raw:
        f = item["feature"]
        category_note = item.get("encoded_as") if f == "category" and item.get("encoded_as", "").startswith("other") else None
        subject, value_display, compare = describe(f, v, row, category_note)
        c = item["contribution"]
        if not item["used"]:
            direction, text = "unused", f"{subject}: not used by this model"
        elif abs(c) < 0.005:
            direction, text = "neutral", f"{subject} made almost no difference"
        else:
            direction = "raises" if c > 0 else "lowers"
            verb = "raised" if c > 0 else "lowered"
            text = f"{subject} {verb} {what}"
            if compare:
                text += " compared with the " + ("channels" if f == "log_subscribers" else "videos") + " in our data"
        factors.append({
            "feature": f, "label": LABELS[f], "text": text, "direction": direction, "value": value_display,
            "contribution": c, "effect": math.exp(c), "coefficient": item["coefficient"],
            "scaled_value": item["scaled_value"], "used": item["used"],
        })
    factors.sort(key=lambda d: (not d["used"], -abs(d["contribution"])))
    return {
        "target": target,
        "scale": "log(1 + views)" if target == "views" else "log-odds of being popular",
        "effect_unit": "× views" if target == "views" else "× odds",
        "intercept": float(intercept),
        "factors": factors,
    }


class Predictor:
    def __init__(self):
        self.reg, self.clf, self.meta = load_models()
        self.features = pd.read_csv(os.path.join(DATA_DIR, "youtube_features.csv"))
        self.categories = sorted(self.features["category"].unique().tolist())
        self.views_per_day = np.sort(self.features["views_per_day"].to_numpy())
        self.durations = self.features["duration_min"].to_numpy()
        channels = self.features.groupby("channel_id")["subscribers"].first().dropna()
        self.channel_subscribers = channels.to_numpy()
        self.ages = self.features["age_days"].to_numpy()

    # ------------------------------------------------------------ warnings for inputs the data barely covers
    def warnings(self, v: VideoInput) -> list[dict]:
        out = []
        minutes = v.duration_seconds / 60
        longer, shorter = (self.durations >= minutes).mean(), (self.durations <= minutes).mean()
        if longer < 0.05:
            out.append({"field": "duration", "text": "Few videos in our data are this long, so this estimate is less certain."})
        elif shorter < 0.05:
            out.append({"field": "duration", "text": "Few videos in our data are this short, so this estimate is less certain."})
        subs = self.channel_subscribers
        if (subs >= v.subscribers).mean() < 0.05:
            out.append({"field": "subscribers", "text": "Few channels in our data are this big, so this estimate is less certain."})
        elif (subs <= v.subscribers).mean() < 0.05:
            out.append({"field": "subscribers", "text": "Few channels in our data are this small, so this estimate is less certain."})
        if (self.ages >= v.days_after_upload).mean() < 0.05:
            out.append({"field": "days_after_upload", "text": "Few videos in our data are this old, so this estimate is less certain."})
        if v.category not in set(self.reg.named_steps["prep"].named_transformers_["cat"].categories_[0]) or \
                v.category in self._infrequent():
            out.append({"field": "category", "text": f"Few training videos are in {v.category}, so the model groups it with other rare categories."})
        return out

    def _infrequent(self) -> set[str]:
        enc = self.reg.named_steps["prep"].named_transformers_["cat"]
        inf = enc.infrequent_categories_[0]
        return set() if inf is None else set(inf.tolist())

    def predict(self, v: VideoInput) -> dict:
        row = prepare_features(v)
        log_pred = float(self.reg.predict(row)[0])
        err = self.meta["typical_error_log"]
        views = float(np.expm1(log_pred))
        low, high = float(np.expm1(log_pred - err)), float(np.expm1(log_pred + err))
        proba = float(self.clf.predict_proba(row)[0, 1])
        age = max(1, int(v.days_after_upload))
        per_day = views / age
        lasso, logit = self.reg.named_steps["model"], self.clf.named_steps["model"]
        return {
            "views": views, "low": low, "high": high, "views_per_day": per_day, "days_after_upload": age,
            "log_views": log_pred, "typical_error_log": err, "range_factor": math.exp(err),
            "popularity": {
                "probability": proba, "threshold": self.meta["decision_threshold"],
                "is_popular": bool(proba >= self.meta["decision_threshold"]),
                "cutoff_views_per_day": self.meta["popular_threshold_views_per_day"],
            },
            "share_below_per_day": float(np.searchsorted(self.views_per_day, per_day) / len(self.views_per_day)),
            "upload": {"weekday": WEEKDAYS[v.upload_weekday], "month": MONTHS[v.upload_month - 1]},
            "features": {k: (val.item() if hasattr(val, "item") else val) for k, val in row.iloc[0].to_dict().items()},
            "explanations": {
                "views": explain(self.reg, lasso.coef_, float(lasso.intercept_), v, row, "views"),
                "popularity": explain(self.clf, logit.coef_[0], float(logit.intercept_[0]), v, row, "popularity"),
            },
            "warnings": self.warnings(v),
        }
