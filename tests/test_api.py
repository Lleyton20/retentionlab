from fastapi.testclient import TestClient

from retentionlab.api import app

client = TestClient(app)


def test_health_labels_synthetic():
    body = client.get("/health").json()
    assert body == {"status": "ok", "data": "synthetic"}


def test_metric_endpoints():
    cohorts = client.get("/metrics/cohorts").json()
    assert len(cohorts) == 12
    assert cohorts[0]["retention"][0] > cohorts[0]["retention"][11]

    funnel = client.get("/metrics/funnel").json()
    assert [s["step"] for s in funnel] == ["signup", "activate", "purchase"]

    anchored = client.get("/metrics/retention-anchored").json()
    assert anchored["offsets_days"] == [0, 1, 3, 7, 14, 30, 60]
    assert anchored["users"] > 0
    assert anchored["retention"][0] is not None
    # Later offsets can only have fewer or equal eligible users.
    assert anchored["eligible_users"] == sorted(
        anchored["eligible_users"], reverse=True)

    eng = client.get("/metrics/engagement").json()
    assert eng["mau"] >= eng["wau"] >= eng["dau"] > 0

    exp = client.get("/metrics/experiment").json()
    assert exp["treatment_rate"] > exp["control_rate"]
    assert exp["ci"][0] < exp["absolute_diff"] < exp["ci"][1]

    seg = client.get("/metrics/experiment-segments").json()
    assert seg["segment"] == "cohort_week"
    assert len(seg["segments"]) == 12
    assert seg["users"] == sum(
        s["A"]["assigned"] + s["B"]["assigned"] for s in seg["segments"])
    assert seg["reversal"] is False
    assert seg["standardized"]["diff"] > 0


def test_dashboard_renders():
    page = client.get("/")
    assert page.status_code == 200
    assert "RetentionLab" in page.text
    assert "synthetic" in page.text
    assert "<svg" in page.text


def test_range_retention_endpoint():
    body = client.get("/metrics/retention-ranges").json()
    assert body["as_of"] == "2026-11-30"
    assert body["users"] > 0
    labels = [w["label"] for w in body["windows"]]
    assert labels == ["D0-D7", "D0-D14", "D0-D30", "D0-D60"]
    first = body["windows"][0]
    assert first["eligible_users"] > 0
    assert first["retained"] <= first["eligible_users"]
    assert 0 <= first["retention"] <= 100
    # Bounded range on D0 includes the anchored D0 session, so it cannot read
    # below the exact-day rate.
    anchored = client.get("/metrics/retention-anchored").json()
    assert first["retention"] >= anchored["retention"][0]
