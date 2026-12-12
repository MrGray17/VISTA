# Initial Hockey Fights baseline evaluation

Measured locally on 2026-12-10. These are exploratory CPU baselines, not validated CCTV models.

Both models use 4 frames at 64?64, no pretrained weights, seed 42, and the same manifest. Best checkpoints were selected by validation loss. Thresholds were selected by validation F1. Test: 161 unique videos (77 nonviolence, 84 violence).

| Model | Threshold | Accuracy | Precision | Recall | F1 | FPR | Mean inference ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn_lstm | 0.46 | 0.5217 | 0.5217 | 1.0000 | 0.6857 | 1.0000 | 10.03 |
| c3d | 0.57 | 0.9379 | 0.9405 | 0.9405 | 0.9405 | 0.0649 | 16.76 |

CNN?LSTM stopped after epoch 4; best validation loss was epoch 1. It classifies every test example as violence at threshold 0.46, yielding no specificity. This failed baseline requires further research; its recall alone must not be interpreted as success.

C3D completed 10 epochs; best validation loss was epoch 9. Its test confusion matrix is [[72,5],[5,79]]. CNN?LSTM confusion matrix is [[0,77],[0,84]].

Latency includes adapter preprocessing and forward inference on CPU with two compute threads; it excludes file decoding. No GPU, full application throughput or surveillance-camera performance benchmark is claimed.

The archive contained 1000 videos; exact-content deduplication retained 997. Train/validation/test counts are 691/145/161. Source match identifiers are unavailable: exact duplicate grouping does not rule out related-scene leakage. No RWF-2000 evaluation exists. Video-level labels do not provide temporal incident ground truth.

Full predictions, manifests, safe tensor checkpoints and figures remain local under ignored data/ and artifacts/. Manifest SHA-256: `75e59a7b6019a93d832857595d8ac95f5ae5d41b8f741593a7fe6f89ffe9a929`.
