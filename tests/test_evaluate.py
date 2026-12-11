import pytest

from credit_default import evaluate


def test_evaluation_run_once_guard_precedes_data_loading(tmp_path, monkeypatch):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "test_results.json").write_text("{}")
    monkeypatch.setattr(evaluate.cfg, "ROOT", tmp_path)

    with pytest.raises(SystemExit, match="refusing to rerun"):
        evaluate.main([])
