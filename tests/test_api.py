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

    rolling = client.get("/metrics/retention-rolling").json()
    assert rolling["windows_days"] == [0, 1, 3, 7, 14, 30, 60]
    assert rolling["users"] == anchored["users"]
    rolled = [v for v in rolling["retention"] if v is not None]
    assert rolled == sorted(rolled)  # non-decreasing as windows widen
    for roll, day in zip(rolling["retention"], anchored["retention"]):
        if roll is not None and day is not None:
            assert roll >= day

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


def test_experiment_ratio_endpoint():
    body = client.get("/metrics/experiment-ratio").json()
    assert body["numerator_event"] == "purchase"
    assert body["denominator_event"] == "session"
    assert body["users"]["A"] > 0 and body["users"]["B"] > 0
    # Only sanity bounds are asserted — no assumption about how the
    # generator's purchases relate to its sessions.
    assert body["control_ratio"] >= 0
    assert body["treatment_ratio"] >= 0
    assert body["ci"][0] <= body["absolute_diff"] <= body["ci"][1]
    assert body["verdict"]
