import json

import pytest
from fastapi import HTTPException


def test_evidence_downloads_are_available_and_confined(tmp_path, monkeypatch):
    from app import presentation
    from app.config import settings

    monkeypatch.setattr(settings, "model_root", tmp_path)
    entry = dict(model_id="r3d_18", version="fixture", artifact="run/best.safetensors")
    monkeypatch.setattr(presentation, "entries", lambda: [entry])
    run = tmp_path / "run"
    run.mkdir()
    metadata = run / "metadata.json"
    metadata.write_text(json.dumps({"test_evaluated": False}))
    response = presentation.experiment_evidence("r3d_18", "fixture", "metadata")
    assert response.path == metadata
    assert response.media_type == "application/json"
    for kind in ["validation", "best.safetensors", "../registry"]:
        with pytest.raises(HTTPException) as error:
            presentation.experiment_evidence("r3d_18", "fixture", kind)
        assert error.value.status_code == 404
    entry["artifact"] = "../outside/best.safetensors"
    with pytest.raises(HTTPException) as error:
        presentation.experiment_evidence("r3d_18", "fixture", "metadata")
    assert error.value.status_code == 422


def test_additional_evaluation_preserves_original_scope_and_checks_artifact(tmp_path, monkeypatch):
    from app import presentation
    from app.config import settings

    monkeypatch.setattr(settings, "model_root", tmp_path)
    entry = dict(
        model_id="r3d_18",
        version="fixture",
        artifact="run/best.safetensors",
        architecture="r3d_18",
        frames=16,
        size=112,
        sha256="expected",
        training_manifest_sha256="manifest",
        threshold=0.41,
        metrics=None,
    )
    monkeypatch.setattr(presentation, "entries", lambda: [entry])
    run = tmp_path / "run"
    run.mkdir()
    metadata = dict(test_evaluated=False, validation_metrics={"accuracy": 0.8})
    (run / "metadata.json").write_text(json.dumps(metadata))
    sidecar = run / "exploratory-evaluation.json"
    report = dict(artifact_sha256="wrong", metrics={"accuracy": 0.7}, scope="exploratory")
    sidecar.write_text(json.dumps(report))
    assert presentation.experiments()["items"][0]["additional_evaluation"] is None
    report["artifact_sha256"] = "expected"
    sidecar.write_text(json.dumps(report))
    item = presentation.experiments()["items"][0]
    assert item["metrics"] is None and item["metadata"] == metadata
    assert item["additional_evaluation"] == report

    external = tmp_path / "reports/external-scfd/r3d_18"
    external.mkdir(parents=True)
    (external / "metrics.json").write_text(json.dumps(dict(report, artifact_sha256="other")))
    assert presentation.external_reports(entry) == {}
    with pytest.raises(HTTPException) as error:
        presentation.experiment_evidence("r3d_18", "fixture", "external-scfd")
    assert error.value.status_code == 404
    (external / "metrics.json").write_text(json.dumps(report))
    assert presentation.experiments()["items"][0]["external_evaluations"] == {"scfd": report}
    assert (
        presentation.experiment_evidence("r3d_18", "fixture", "external-scfd").media_type
        == "application/json"
    )
    subset = tmp_path / "reports/external-airtlab120/r3d_18"
    subset.mkdir(parents=True)
    (subset / "metrics.json").write_text(json.dumps(report))
    assert presentation.external_reports(entry)["airtlab120"] == report
    assert (
        presentation.experiment_evidence("r3d_18", "fixture", "external-airtlab120").media_type
        == "application/json"
    )
