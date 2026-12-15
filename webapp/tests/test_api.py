VALID = {"title": "My video", "category": "Gaming", "duration_seconds": 600, "subscribers": 50_000,
         "days_after_upload": 7, "upload_weekday": 4, "n_tags": 3, "description": "#gaming"}


def test_results_come_from_the_project_files(client):
    body = client.get("/api/results").json()
    assert body["dataset"]["videos"] == 2395
    assert body["dataset"]["channels"] == 117
    assert body["dataset"]["raw_videos"] == 2400
    assert round(body["dataset"]["channel_explains_share"], 2) == 0.83
    # the final Lasso (train + validation) sets 18 of its 29 coefficients to 0 (13 when fitted on train only)
    assert body["model"]["lasso_zero_coefficients"] == 18
    assert len(body["model"]["categories"]) == 15
    lasso = next(r for r in body["regression"]["rows"] if r["model"] == "Lasso")
    assert round(lasso["CV R2 (channel)"], 3) == 0.462
    assert sum(body["model"]["views_per_day_histogram"]["counts"]) == 2395
    test = {r["Model"]: r for r in body["final_test"]}
    assert round(test["Lasso"]["R2"], 3) == 0.292
    assert len(body["examples"]) == 3


def test_explore_filters(client):
    everything = client.get("/api/explore").json()
    assert everything["count"] == everything["total"] == 2395
    gaming = client.get("/api/explore", params={"category": ["Gaming"]}).json()
    assert gaming["count"] == 155 and all(r["category"] == "Gaming" for r in gaming["rows"])
    long = client.get("/api/explore", params={"min_duration": 60}).json()
    assert all(r["duration_min"] >= 60 for r in long["rows"])
    small = client.get("/api/explore", params={"max_subscribers": 1_000_000}).json()
    assert all(r["subscribers"] < 1_000_000 for r in small["rows"])


def test_predict_returns_explanations(client):
    body = client.post("/api/predict", json=VALID).json()
    views = body["explanations"]["views"]["factors"]
    assert {f["feature"] for f in views} >= {"category", "log_subscribers", "log_age_days"}
    # the target is log(1 + views): contributions add up to the prediction
    total = body["explanations"]["views"]["intercept"] + sum(f["contribution"] for f in views)
    assert abs(total - body["log_views"]) < 1e-9


def test_invalid_input_is_rejected(client):
    assert client.post("/api/predict", json={**VALID, "title": "   "}).status_code == 422
    assert client.post("/api/predict", json={**VALID, "category": "Cooking"}).status_code == 422
    assert client.post("/api/predict", json={**VALID, "duration_seconds": 0}).status_code == 422
    assert client.post("/api/predict", json={**VALID, "subscribers": -5}).status_code == 422


def test_warning_for_rare_long_videos(client):
    body = client.post("/api/predict", json={**VALID, "duration_seconds": 5 * 3600}).json()
    assert any("this long" in w["text"] for w in body["warnings"])


def test_unknown_api_path_is_404(client):
    assert client.get("/api/nothing").status_code == 404
