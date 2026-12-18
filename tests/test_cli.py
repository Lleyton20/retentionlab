"""CLI argument validation, path error handling and the plan command."""

import json

import pytest

from retentionlab.cli import main


def test_cli_rejects_non_positive_counts(capsys):
    for argv in (["demo", "--users", "0"], ["demo", "--users", "-5"],
                 ["demo", "--weeks", "0"], ["demo", "--weeks", "-1"]):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
        assert "must be >= 1" in capsys.readouterr().err


def test_cli_rejects_non_integer_counts(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["demo", "--users", "many"])
    assert exc.value.code == 2
    assert "expected an integer" in capsys.readouterr().err


def test_cli_reports_unopenable_database(tmp_path, capsys):
    missing = tmp_path / "missing-dir" / "events.sqlite"
    rc = main(["demo", "--users", "30", "--weeks", "2", "--db", str(missing)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "cannot open database" in err
    assert "Traceback" not in err


def test_cli_reports_unwritable_output(tmp_path, capsys):
    bad_out = tmp_path / "missing-dir" / "report.md"
    rc = main(["demo", "--users", "30", "--weeks", "2",
               "--out", str(bad_out)])
    assert rc == 1
    assert "cannot write" in capsys.readouterr().err


def test_cli_writes_report_file(tmp_path, capsys):
    out = tmp_path / "report.md"
    rc = main(["demo", "--users", "30", "--weeks", "2", "--out", str(out)])
    assert rc == 0
    assert "# RetentionLab report" in out.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert "Wrote" in captured.err
    assert "## A/B test: activation rate" in captured.out


def test_plan_prints_known_sample_size(capsys):
    # 10% baseline, 2-point MDE, 80% power -> 3,841 per group (pinned
    # against published calculators in test_stats.py).
    rc = main(["plan", "--baseline", "0.10", "--mde", "0.02"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Users per group: 3,841  (total 7,682)" in out
    assert "Peeking daily for 10 days" in out
    assert "~40%" in out


def test_plan_reports_achieved_power_as_json(capsys):
    rc = main(["plan", "--baseline", "0.10", "--mde", "0.02", "--n", "2000",
               "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["users_per_group"] == 3841
    assert payload["n_per_group"] == 2000
    assert payload["achieved_power"] == pytest.approx(0.524, abs=0.005)
    assert payload["achieved_power"] < payload["power"]

    rc = main(["plan", "--baseline", "0.10", "--mde", "0.02", "--looks", "1",
               "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["peeking"] is None


def test_plan_rejects_impossible_inputs(capsys):
    assert main(["plan", "--baseline", "0.99", "--mde", "0.02"]) == 2
    assert "must be < 1" in capsys.readouterr().err
    assert main(["plan", "--baseline", "0.10", "--mde", "-0.01"]) == 2
    assert "minimum_detectable_effect" in capsys.readouterr().err
    assert main(["plan", "--baseline", "1.5", "--mde", "0.02"]) == 2
    assert "baseline_rate" in capsys.readouterr().err
    assert main(["plan", "--baseline", "0.10", "--mde", "0.02",
                 "--alpha", "1.0"]) == 2
    assert "alpha" in capsys.readouterr().err
