# Vista local release

The recorded-video workflow is ready for the academic demonstration. Start
the local stack and open **http://127.0.0.1:8082** on the project laptop.
The port comes from the local Compose environment. A fresh checkout defaults
to 8080 and uses the synthetic demonstration until local trained artifacts
are installed.

## Prepare for the demonstration

On the project laptop, use the existing CPU runtime image and local model
registry. Run from the Vista root in Git Bash.

```bash
docker build -f backend/Dockerfile.ml-update -t vista-api:teacher-demo .
docker compose -f docker-compose.yml -f docker-compose.ml.yml -f docker-compose.teacher.yml up -d --no-build
docker compose up -d --build --no-deps frontend
ml/.venv/Scripts/python.exe scripts/prepare_demo.py --dataset rwf2000 --experiment transfer --base-url http://127.0.0.1:8082
```

The first command uses the already built local `vista-ml-runtime:verified`
image. For a fresh environment, use the standard [local setup](../README.md).
The preparation script verifies and reuses the two recorded transfer examples
when they already exist. For the presentation order, see [the French walkthrough](soutenance-fr.md).

## Verified workflows and measurements

- A new RWF validation upload ran through the frontend proxy, video
  normalization and byte-range playback. MobileNet–LSTM and R3D–18 completed
  with five matching time windows each. Both reports and both incident clips
  were readable. The temporary upload was deleted. This checks the workflow
  on one video.
- A generated synthetic upload completed the queue, clip extraction, review
  history and report workflow. The synthetic artifact and review were removed
  with that test upload.
- Headless Edge covers desktop and mobile layouts in both themes, including
  video playback, the review dialog and keeping a selected comparison video
  visible when the filter hides it from the library results.
- On a generated 20-second H.264 video at 640×360, the median time for decode
  and RGB hashing fell from **11.22 s to 7.41 s** across three paired runs.
  All 20 windows matched pixel for pixel. The decoder test separately shows
  **40 frame reads instead of 72** when 2-second windows overlap by 1 second
  at 8 samples per second. These timings exclude model inference.
- In 12-second headless sessions, API calls dropped from **23 to 3** on
  Experiments and **22 to 5** on Incident review. Calls were counted from a
  fresh page in the same live workspace before and after the change. System
  status and visible review updates continue to refresh.

The R3D and MobileNet models remain experimental. See the
[latest training comparison](r3d-last-block-results.md) for the positive RLVS
result and the RWF recall loss that prevented promoting the candidate. The
release is for local recorded footage, with incidents reviewed by a person.
Live capture and public hosting are outside this release scope.
