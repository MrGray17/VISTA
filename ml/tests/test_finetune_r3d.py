import torch

from vista_ml.finetune_r3d import make_tail, predict, select_fit
from vista_ml.models import build_model


def test_hard_negative_selection_stays_inside_locked_fit_fold():
    rows = [dict(video_id=f"fixture-{i}", label=str(i % 2)) for i in range(500)]
    fit = {r["video_id"] for r in rows[:400]}
    selected, hard = select_fit(rows, list(range(500)), fit)
    assert len(selected) == 320
    assert all(r["video_id"] in fit for r in selected)
    assert sum(r["label"] == "0" for r in selected) == 160
    assert hard == {f"fixture-{i}" for i in range(304, 400, 2)}
    assert hard <= {r["video_id"] for r in selected}


def test_split_r3d_tail_uses_the_same_layer3_shape_and_logits():
    model = build_model("r3d_18").eval()
    sample = torch.zeros(1, 16, 3, 112, 112)
    with torch.inference_mode():
        prefix = torch.nn.Sequential(
            model.backbone.stem,
            model.backbone.layer1,
            model.backbone.layer2,
            model.backbone.layer3,
        )
        x = prefix(sample.transpose(1, 2))
        assert x.shape == (1, 256, 4, 14, 14)
        torch.testing.assert_close(predict(make_tail(model), x), model(sample))
