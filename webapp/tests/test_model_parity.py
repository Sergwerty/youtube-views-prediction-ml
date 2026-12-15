"""The site's feature preparation and models must match the notebook on every real video."""
import os

import numpy as np
import pandas as pd
import pytest

from webapp.backend.model_service import DATA_DIR, NUMERIC_FEATURES, VideoInput, load_models, prepare_features


@pytest.fixture(scope="module")
def features():
    return pd.read_csv(os.path.join(DATA_DIR, "youtube_features.csv"))


def test_prepare_features_matches_the_notebook_for_all_videos(features):
    """Rebuild the 15 features of all 2,395 videos from their raw fields and compare with youtube_features.csv."""
    for _, r in features.iterrows():
        keywords = "" if pd.isna(r["keywords"]) else r["keywords"]
        v = VideoInput(title=r["title"], category=r["category"], duration_seconds=r["duration_sec"],
                       subscribers=r["subscribers"], days_after_upload=int(r["age_days"]),
                       upload_weekday=int(r["publish_weekday"]), upload_month=int(r["publish_month"]),
                       n_tags=0 if keywords == "" else len(keywords.split("|")),
                       description="" if pd.isna(r["description"]) else r["description"])
        got = prepare_features(v).iloc[0]
        for col in NUMERIC_FEATURES:
            expected = r[col]
            if pd.isna(expected):          # the one missing subscriber count, imputed inside the pipeline
                assert col == "log_subscribers"
                continue
            assert got[col] == pytest.approx(expected, rel=1e-9, abs=1e-9), (r["video_id"], col)


def test_models_reproduce_the_notebook_test_predictions():
    """Predictions for the 461 test videos equal youtube_test_predictions.csv written by the notebook."""
    reg, clf, meta = load_models()
    test = pd.read_csv(os.path.join(DATA_DIR, "youtube_test.csv"))
    saved = pd.read_csv(os.path.join(DATA_DIR, "youtube_test_predictions.csv")).set_index("video_id")
    feats = NUMERIC_FEATURES + ["category"]
    pred_views = np.round(np.expm1(reg.predict(test[feats])))
    proba = np.round(clf.predict_proba(test[feats])[:, 1], 3)
    s = saved.loc[test["video_id"]]
    assert np.allclose(pred_views, s["predicted_views"].to_numpy(), rtol=1e-6, atol=1.0)
    assert np.allclose(proba, s["popular_probability"].to_numpy(), atol=1e-3)
    assert meta["decision_threshold"] == 0.56
    assert round(meta["popular_threshold_views_per_day"]) == 90298
