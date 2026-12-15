"""Everything the "How it works" and "Explore data" pages show, read from the project's CSV files.
No number here is typed by hand: they all come from data/ or from the fitted models."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .model_service import DATA_DIR, FEATURES, LABELS, Predictor

CHOSEN_REG, CHOSEN_CLF = "Lasso", "Logistic Regression"

# Example videos for "Try an example". The first is the reference video of the acceptance test;
# the other two are real videos from the test channels (never seen by the models), read from the data.
BLACK_HOLES = {
    "id": "black-holes",
    "source": "Reference example",
    "title": "How Black Holes Really Work",
    "category": "Science & Technology",
    "duration_seconds": 900,
    "subscribers": 2_000_000,
    "days_after_upload": 30,
    "upload_weekday": 0,
    "tags": ["black holes", "space", "astronomy", "astrophysics", "physics", "science", "event horizon",
             "spaghettification", "general relativity", "cosmology", "explained", "education"],
    "description": "A short explanation of black holes, from event horizons to spaghettification. #space #science",
    "actual": None,
}
REAL_EXAMPLE_IDS = ["BmBw827GgFA", "REWseZtX1x8"]


def _clean(records):
    """NaN -> None so the JSON is valid."""
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in records]


def _table(path: str, name_col: str = "model") -> list[dict]:
    df = pd.read_csv(path, index_col=0)
    df.index.name = name_col
    return _clean(df.reset_index().to_dict(orient="records"))


class ProjectData:
    def __init__(self, predictor: Predictor):
        self.p = predictor
        f = predictor.features
        self.features = f
        self.splits = {n: pd.read_csv(os.path.join(DATA_DIR, f"youtube_{n}.csv")) for n in ("train", "validation", "test")}
        self.results = self._results()
        self.rows = self._rows()

    # ------------------------------------------------------------------ /api/results
    def _results(self) -> dict:
        f, p = self.features, self.p
        raw_rows = len(pd.read_csv(os.path.join(DATA_DIR, "youtube_raw.csv"), usecols=[0]))
        reg = pd.read_csv(os.path.join(DATA_DIR, "regression_results.csv"), index_col=0)
        clf = pd.read_csv(os.path.join(DATA_DIR, "classification_results.csv"), index_col=0)

        # the notebook's selection rule (section 12.2): mean rank over four criteria
        reg_rank = pd.DataFrame({"a": reg["CV RMSE (channel)"].rank(), "b": reg["CV R2 (channel)"].rank(ascending=False),
                                 "c": reg["Val RMSE"].rank(), "d": reg["Val R2"].rank(ascending=False)}
                                ).drop("Baseline (mean)").mean(axis=1)
        clf_rank = pd.DataFrame({"a": clf["CV PR-AUC (channel)"].rank(ascending=False),
                                 "b": clf["Val PR-AUC"].rank(ascending=False),
                                 "c": clf["Val ROC-AUC"].rank(ascending=False), "d": clf["Val F1"].rank(ascending=False)}
                                ).drop("Baseline (always not popular)").mean(axis=1)
        reg = reg.assign(**{"Mean rank": reg_rank})
        clf = clf.assign(**{"Mean rank": clf_rank})

        final = pd.read_csv(os.path.join(DATA_DIR, "final_test_results.csv"))
        robust = pd.read_csv(os.path.join(DATA_DIR, "robustness_results.csv"), header=[0, 1], index_col=0)
        robustness = []
        for split_name, r in robust.iterrows():
            item = {"split": split_name}
            for metric in ("R2", "RMSE", "F1", "ROC-AUC", "PR-AUC"):
                for stat in ("mean", "std", "min", "max"):
                    val = r[(metric, stat)]
                    item[f"{metric} {stat}"] = None if pd.isna(val) else float(val)
            robustness.append(item)

        # share of the variation of log views explained by the channel (eta squared)
        lv = f["log_views"]
        eta2 = float(((f.groupby("channel_id")["log_views"].transform("mean") - lv.mean()) ** 2).sum()
                     / ((lv - lv.mean()) ** 2).sum())

        split_info = []
        for name, s in self.splits.items():
            split_info.append({"split": name, "videos": int(len(s)), "channels": int(s["channel_id"].nunique()),
                               "popular_share": float(s["popular"].mean())})

        def coefs(pipe, coef):
            names = pipe.named_steps["prep"].get_feature_names_out()
            out = []
            for n, c in zip(names, coef):
                if n.startswith("cat__"):
                    label = "Category: " + n.replace("cat__category_", "").replace("infrequent_sklearn", "other (rare)")
                else:
                    label = LABELS[n.split("__", 1)[1]]
                out.append({"name": n, "label": label, "coefficient": float(c)})
            return out

        lasso_coef = coefs(p.reg, p.reg.named_steps["model"].coef_)
        logit_coef = coefs(p.clf, p.clf.named_steps["model"].coef_[0])

        tp = pd.read_csv(os.path.join(DATA_DIR, "youtube_test_predictions.csv"))
        by_channel = (tp.groupby("channel")["residual_log"].agg(["mean", "count"]).reset_index()
                      .rename(columns={"mean": "mean_residual_log", "count": "videos"}).sort_values("mean_residual_log"))

        # histogram of views per day (log10 bins of 0.25) for all videos
        lv_pd = np.log10(f["views_per_day"].clip(lower=1))
        edges = np.arange(0, np.ceil(lv_pd.max() * 4) / 4 + 0.25, 0.25)
        counts, edges = np.histogram(lv_pd, bins=edges)

        return {
            "dataset": {
                "raw_videos": int(raw_rows), "videos": int(len(f)), "channels": int(f["channel_id"].nunique()),
                "categories": int(f["category"].nunique()), "removed_in_cleaning": int(raw_rows - len(f)),
                "scrape_dates": sorted(f["scraped_at"].astype(str).str[:10].unique().tolist()),
                "first_publish": str(f["publish_date"].min())[:10], "last_publish": str(f["publish_date"].max())[:10],
                "median_views": float(f["views"].median()), "max_views": float(f["views"].max()),
                "median_subscribers": float(f["subscribers"].median()),
                "share_published_2026": float((pd.to_datetime(f["publish_date"]).dt.year == 2026).mean()),
                "n_features": len(FEATURES), "splits": split_info,
                "channel_explains_share": eta2,
            },
            "model": {
                "categories": p.categories,
                "rare_categories": sorted(p._infrequent()),
                "decision_threshold": p.meta["decision_threshold"],
                "popular_threshold_views_per_day": p.meta["popular_threshold_views_per_day"],
                "typical_error_log": p.meta["typical_error_log"],
                "range_factor": float(np.exp(p.meta["typical_error_log"])),
                "training_videos": p.meta["training_videos"], "training_channels": p.meta["training_channels"],
                "lasso_alpha": p.meta["lasso_alpha"], "logreg_C": p.meta["logreg_C"],
                "lasso_coefficients": lasso_coef, "logreg_coefficients": logit_coef,
                "lasso_zero_coefficients": int(sum(abs(c["coefficient"]) == 0 for c in lasso_coef)),
                "views_per_day_histogram": {"log10_edges": edges.tolist(), "counts": counts.tolist(),
                                            "total": int(len(f))},
            },
            "regression": {"chosen": CHOSEN_REG, "rows": _table_from_df(reg)},
            "classification": {"chosen": CHOSEN_CLF, "rows": _table_from_df(clf)},
            "final_test": _clean(final.to_dict(orient="records")),
            "robustness": robustness,
            "test_errors_by_channel": _clean(by_channel.to_dict(orient="records")),
            "examples": self._examples(),
        }

    def _examples(self) -> list[dict]:
        f = self.features.set_index("video_id")
        out = [BLACK_HOLES]
        for vid in REAL_EXAMPLE_IDS:
            r = f.loc[vid]
            keywords = "" if pd.isna(r["keywords"]) else str(r["keywords"])
            out.append({
                "id": vid,
                "source": f"Real video from {r['channel']}, a channel the models never saw",
                "title": r["title"], "category": r["category"],
                "duration_seconds": float(r["duration_sec"]), "subscribers": float(r["subscribers"]),
                "days_after_upload": int(r["age_days"]), "upload_weekday": int(r["publish_weekday"]),
                "tags": [t for t in keywords.split("|") if t] if keywords else [],
                "description": "" if pd.isna(r["description"]) else str(r["description"]),
                "actual": {"views": float(r["views"]), "days_after_upload": int(r["age_days"]),
                           "channel": r["channel"]},
            })
        return out

    # ------------------------------------------------------------------ /api/explore
    def _rows(self) -> pd.DataFrame:
        f = self.features
        split = pd.Series("train", index=f.index)
        split[f["video_id"].isin(self.splits["validation"]["video_id"])] = "validation"
        split[f["video_id"].isin(self.splits["test"]["video_id"])] = "test"
        return pd.DataFrame({
            "id": f["video_id"], "title": f["title"], "channel": f["channel"], "category": f["category"],
            "views": f["views"].astype(float), "views_per_day": f["views_per_day"].round(1),
            "subscribers": f["subscribers"], "duration_min": f["duration_min"].round(2),
            "age_days": f["age_days"].astype(int), "published": f["publish_date"].astype(str).str[:10],
            "split": split,
        })

    def explore(self, categories: list[str] | None = None, min_duration: float | None = None,
                max_duration: float | None = None, min_subscribers: float | None = None,
                max_subscribers: float | None = None, q: str | None = None) -> dict:
        d = self.rows
        mask = pd.Series(True, index=d.index)
        if categories:
            mask &= d["category"].isin(categories)
        if min_duration is not None:
            mask &= d["duration_min"] >= min_duration
        if max_duration is not None:
            mask &= d["duration_min"] < max_duration
        if min_subscribers is not None:
            mask &= d["subscribers"] >= min_subscribers
        if max_subscribers is not None:
            mask &= d["subscribers"] < max_subscribers
        if q:
            ql = q.lower()
            mask &= d["title"].str.lower().str.contains(ql, regex=False) | d["channel"].str.lower().str.contains(ql, regex=False)
        sel = d[mask]
        return {
            "total": int(len(d)), "count": int(len(sel)),
            "categories": self.p.categories,
            "columns": list(sel.columns),
            "rows": _clean(sel.to_dict(orient="records")),
        }


def _table_from_df(df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    df.index.name = "model"
    return _clean(df.reset_index().to_dict(orient="records"))
