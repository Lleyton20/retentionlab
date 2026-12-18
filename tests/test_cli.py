"""CLI argument validation and path error handling."""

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
