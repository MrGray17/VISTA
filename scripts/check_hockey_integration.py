"""Verify genuinely trained local baseline artifacts through the application workflow."""

import json
import argparse
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["hockey", "rwf2000"], default="hockey")
    parser.add_argument(
        "--version", help="Explicit immutable version; defaults to the dataset baseline"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        os.environ["VISTA_DATABASE_URL"] = (
            f"sqlite:///{(temporary / 'db.sqlite').as_posix()}"
        )
        os.environ["VISTA_STORAGE_DIR"] = str(temporary / "storage")
        os.environ["VISTA_MODEL_ROOT"] = str(ROOT / "artifacts")
        os.environ["VISTA_MODEL_REGISTRY"] = str(ROOT / "artifacts/registry.json")
        import torch
        from fastapi.testclient import TestClient
        from app.api import app
        from app.db import Base, engine
        from app.worker import claim_job, process_job
        from vista_ml.data import load_manifest

        torch.set_num_threads(2)
        Base.metadata.create_all(engine)
        rows = load_manifest(
            ROOT
            / (
                "data/hockey-manifest.csv"
                if args.dataset == "hockey"
                else "data/rwf-manifest.csv"
            )
        )
        example = next(
            row for row in rows if row["split"] == "validation" and row["label"] == "1"
        )
        source = (
            ROOT
            / (
                "data/datasets/hockey"
                if args.dataset == "hockey"
                else "data/datasets/rwf2000/RWF-2000"
            )
            / example["relative_path"]
        )
        client = TestClient(app)
        with source.open("rb") as stream:
            uploaded = client.post(
                "/api/v1/videos",
                files={"file": (source.name, stream, "video/x-msvideo")},
            )
        assert uploaded.status_code == 201, uploaded.text
        video_id = uploaded.json()["id"]
        results = []
        entries = json.loads((ROOT / "artifacts/registry.json").read_text())
        version = args.version or (
            "rwf-source-group-baseline-v1"
            if args.dataset == "rwf2000"
            else "hockey-baseline-v1"
        )
        entries = [e for e in entries if e["version"] == version]
        expected = (
            {"cnn_lstm", "r3d_18"}
            if version == "rwf-transfer-validation-v1"
            else {"cnn_lstm", "c3d"}
        )
        assert {e["model_id"] for e in entries} == expected
        for entry in entries:
            response = client.post(
                "/api/v1/analyses",
                json={
                    "video_id": video_id,
                    "model_id": entry["model_id"],
                    "model_version": entry["version"],
                },
            )
            assert response.status_code == 202, response.text
            job_id = response.json()["id"]
            owner = entry["model_id"]
            assert claim_job(owner) == job_id
            process_job(job_id, owner)
            job = client.get(f"/api/v1/analyses/{job_id}").json()
            assert job["status"] == "COMPLETED", job
            history = client.get(f"/api/v1/analyses/{job_id}/predictions").json()[
                "items"
            ]
            assert history and all(0 <= point["score"] <= 1 for point in history)
            incidents = [
                i
                for i in client.get("/api/v1/incidents").json()["items"]
                if i["job_id"] == job_id
            ]
            for incident in incidents:
                assert (
                    client.get(f"/api/v1/incidents/{incident['id']}/clip").status_code
                    == 200
                )
            results.append(
                {
                    "model": entry["model_id"],
                    "status": job["status"],
                    "clips_scored": len(history),
                    "incidents": len(incidents),
                }
            )
        assert client.delete(f"/api/v1/videos/{video_id}").status_code == 204
        engine.dispose()
        print(
            json.dumps({"result": "passed", "trained_artifacts": True, "jobs": results})
        )


if __name__ == "__main__":
    main()
