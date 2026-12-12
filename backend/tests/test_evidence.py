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
