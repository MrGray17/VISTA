"""Explicit development-only detector. Its scores are synthetic, never ML results."""

import time

from app.domain import Prediction, VideoClip


class MockDetector:
    model_id = "mock"
    model_version = "1.0"

    def __init__(self, scenario: str = "sustained") -> None:
        self.scenario = scenario
        self.calls = 0
        if scenario not in {"none", "isolated", "sustained", "intermittent", "failure", "slow"}:
            raise ValueError("Unknown mock scenario")

    def load(self) -> None:
        pass

    def predict(self, clip: VideoClip) -> Prediction:
        self.calls += 1
        if self.scenario == "failure":
            raise RuntimeError("Deliberate mock inference failure")
        if self.scenario == "slow":
            time.sleep(0.2)
        score = {
            "none": 0.1,
            "isolated": 0.9 if self.calls == 2 else 0.1,
            "sustained": 0.9 if 2 <= self.calls <= 5 else 0.1,
            "intermittent": 0.9 if self.calls % 2 == 0 else 0.1,
            "slow": 0.9,
        }[self.scenario]
        return Prediction(
            self.model_id, self.model_version, score, 200.0 if self.scenario == "slow" else 0.0
        )

    def health(self) -> dict:
        return {"available": True, "mode": "synthetic", "scenario": self.scenario}
