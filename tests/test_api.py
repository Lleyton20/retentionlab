import pytest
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


def test_experiment_sequential_endpoint():
    body = client.get("/metrics/experiment-sequential").json()
    assert body["spending"] == "obf" and body["looks"] == 5
    bounds = body["boundaries"]
    assert len(bounds) == 5
    # Published Lan-DeMets OBF shape: strict early, relaxing, total 5%.
    assert bounds[0]["boundary_z"] > 4.0
    assert bounds[-1]["boundary_z"] < bounds[0]["boundary_z"]
    assert bounds[-1]["cumulative_alpha_spent"] == pytest.approx(0.05)
    pocock = client.get(
        "/metrics/experiment-sequential?spending=pocock").json()
    zs = [b["boundary_z"] for b in pocock["boundaries"]]
    assert max(zs) - min(zs) < 0.1
    assert client.get(
        "/metrics/experiment-sequential?looks=0").status_code == 422
    assert client.get(
        "/metrics/experiment-sequential?spending=nope").status_code == 422


def test_experiment_srm_endpoint():
    body = client.get("/metrics/experiment-srm").json()
    assert body["variants"] == ["A", "B"]
    assert body["expected_proportions"] == [0.5, 0.5]
    total = sum(body["observed"])
    assert total > 0
    assert body["expected_counts"] == pytest.approx([total / 2, total / 2])
    # Hand-check the statistic from the returned counts.
    chi2 = sum((o - total / 2) ** 2 / (total / 2) for o in body["observed"])
    assert body["chi_square"] == pytest.approx(chi2)
    assert body["degrees_of_freedom"] == 1
    assert body["alpha"] == 0.001
    # The seeded generator randomises 50/50, so no mismatch is expected
    # at the strict SRM threshold, and the counts reconcile with the
    # experiment endpoint's denominators.
    assert body["mismatch"] is False
    exp = client.get("/metrics/experiment").json()
    assert body["observed"] == [exp["counts"]["A"]["assigned"],
                                exp["counts"]["B"]["assigned"]]
    assert "mismatch" in body["verdict"].lower()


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
