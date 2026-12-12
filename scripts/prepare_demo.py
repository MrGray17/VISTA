"""Prepare a repeatable local demonstration from existing validation videos; no downloads."""

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--dataset", choices=["hockey", "rwf2000"], default="hockey")
    parser.add_argument(
        "--experiment", choices=["baseline", "transfer"], default="baseline"
    )
    args = parser.parse_args()
    if args.experiment == "transfer" and args.dataset != "rwf2000":
        parser.error("Transfer demo requires --dataset rwf2000")

    def call(path, method="GET", body=None, content_type="application/json"):
        data = (
            body
            if isinstance(body, bytes)
            else json.dumps(body).encode()
            if body is not None
            else None
        )
        headers = {"Content-Type": content_type} if data is not None else {}
        with urllib.request.urlopen(
            urllib.request.Request(
                args.base_url + path, data=data, method=method, headers=headers
            ),
            timeout=60,
        ) as response:
            raw = response.read()
            return json.loads(raw) if raw else None

    state_path = ROOT / (
        "data/demo-state.json"
        if args.dataset == "hockey"
        else "data/rwf-demo-state.json"
    )
    if args.experiment == "transfer":
        state_path = ROOT / "data/transfer-demo-state.json"
    state = (
        json.loads(state_path.read_text()) if state_path.exists() else {"samples": []}
    )
    if args.cleanup:
        for sample in state["samples"]:
            try:
                call("/api/v1/videos/" + sample["video_id"], "DELETE")
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
        state_path.unlink(missing_ok=True)
        print("Only recorded demo uploads removed.")
        return
    models = call("/api/v1/models")["items"]
    selectors = []
    for name in (
        ["cnn_lstm", "r3d_18"] if args.experiment == "transfer" else ["cnn_lstm", "c3d"]
    ):
        options = [m for m in models if m["id"] == name and m["available"]]
        if args.dataset == "rwf2000":
            options = [
                m
                for m in options
                if m["version"]
                == (
                    "rwf-transfer-validation-v1"
                    if args.experiment == "transfer"
                    else "rwf-source-group-baseline-v1"
                )
            ]
        if not options:
            raise RuntimeError(
                f"Model unavailable: {name}; start the ML Compose configuration first"
            )
        selected = next(
            (m for m in options if m.get("validation_candidate")), options[0]
        )
        selectors.append(
            {"model_id": selected["id"], "model_version": selected["version"]}
        )
    manifest = ROOT / (
        "data/hockey-manifest.csv"
        if args.dataset == "hockey"
        else "data/rwf-manifest.csv"
    )
    data_root = ROOT / (
        "data/datasets/hockey"
        if args.dataset == "hockey"
        else "data/datasets/rwf2000/RWF-2000"
    )
    with manifest.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for label in ["0", "1"]:
        existing = next((s for s in state["samples"] if s["label"] == label), None)
        if existing:
            try:
                call("/api/v1/videos/" + existing["video_id"])
                continue
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                state["samples"].remove(existing)
        row = next(
            r for r in rows if r["split"] == "validation" and r["label"] == label
        )
        source = data_root / row["relative_path"]
        if not source.resolve().is_relative_to(data_root.resolve()):
            raise ValueError("Manifest path escapes dataset root")
        name = (
            "demo-"
            + args.dataset
            + ("-transfer" if args.experiment == "transfer" else "")
            + "-"
            + ("nonviolence" if label == "0" else "violence")
            + ".avi"
        )
        boundary = "vista-demo-upload"
        payload = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: video/x-msvideo\r\n\r\n'
            ).encode()
            + source.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        uploaded = call(
            "/api/v1/videos",
            "POST",
            payload,
            f"multipart/form-data; boundary={boundary}",
        )
        sample = {
            "label": label,
            "video_id": uploaded["id"],
            "filename": name,
            "source_video_id": row["video_id"],
            "source_split": "validation",
            "jobs": [],
        }
        state["samples"].append(sample)
        state_path.write_text(json.dumps(state, indent=2))
        comparison = call(
            "/api/v1/comparisons",
            "POST",
            {"video_id": uploaded["id"], "models": selectors},
        )
        sample["jobs"] = comparison["jobs"]
        state_path.write_text(json.dumps(state, indent=2))
    for sample in state["samples"]:
        if not sample["jobs"]:
            comparison = call(
                "/api/v1/comparisons",
                "POST",
                {"video_id": sample["video_id"], "models": selectors},
            )
            sample["jobs"] = comparison["jobs"]
            state_path.write_text(json.dumps(state, indent=2))
        for job in sample["jobs"]:
            for _ in range(90):
                status = call("/api/v1/analyses/" + job["id"])
                if status["status"] in ["COMPLETED", "FAILED", "CANCELLED"]:
                    break
                time.sleep(2)
            if status["status"] != "COMPLETED":
                raise RuntimeError(status)
            job["status"] = status["status"]
    state["prepared_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state_path.write_text(json.dumps(state, indent=2))
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
