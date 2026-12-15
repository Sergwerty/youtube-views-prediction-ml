"""Acceptance test: the site must give the expected prediction for a reference video.

Reference input (from the project brief) and the numbers the notebook's final models give for it:
  146.0K views, range 37.9K to 562.1K, 4.9K per day, 18.2% chance of being popular.
If this test fails, fix the feature preparation, not the expected numbers.
"""
import pytest

BLACK_HOLES = {
    "title": "How Black Holes Really Work",
    "category": "Science & Technology",
    "duration_seconds": 15 * 60,
    "subscribers": 2_000_000,
    "n_tags": 12,
    "description": "A short explanation of black holes, from event horizons to spaghettification. #space #science",
}


def k(x):
    """Round to thousands with one decimal, as the old app displayed it (146.0K)."""
    return round(x / 1000, 1)


def check(body):
    assert k(body["views"]) == 146.0
    assert k(body["low"]) == 37.9
    assert k(body["high"]) == 562.1
    assert k(body["views_per_day"]) == 4.9
    assert round(body["popularity"]["probability"] * 100, 1) == 18.2
    assert body["popularity"]["is_popular"] is False


def test_black_holes_with_upload_date(client):
    """Upload date 2026-11-16 (a Monday in November), video age fixed at 30 days."""
    r = client.post("/api/predict", json={**BLACK_HOLES, "upload_date": "2026-11-16", "days_after_upload": 30})
    assert r.status_code == 200, r.text
    body = r.json()
    check(body)
    assert body["upload"] == {"weekday": "Monday", "month": "November"}


def test_black_holes_with_upload_day_controls(client):
    """The site's own controls: upload day Monday, 30 days after upload, month November."""
    r = client.post("/api/predict", json={**BLACK_HOLES, "upload_weekday": 0, "upload_month": 11,
                                          "days_after_upload": 30})
    assert r.status_code == 200, r.text
    check(r.json())


def test_features_sent_to_the_model(client):
    r = client.post("/api/predict", json={**BLACK_HOLES, "upload_date": "2026-11-16", "days_after_upload": 30})
    f = r.json()["features"]
    assert f["title_length"] == 27
    assert f["title_word_count"] == 5
    assert f["n_tags"] == 12
    assert f["n_hashtags"] == 2
    assert f["publish_weekday"] == 0 and f["publish_month"] == 11
    assert f["log_duration"] == pytest.approx(2.772588722, abs=1e-6)     # log(1 + 15 minutes)
    assert f["log_age_days"] == pytest.approx(3.433987204, abs=1e-6)     # log(1 + 30 days)
