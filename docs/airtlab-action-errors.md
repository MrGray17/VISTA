# AIRTLab errors by annotated action

R3D–18 raised false alerts on **28 of 33 clips tagged with a greeting**,
**13 of 16 with a hug**, **12 of 15 with hand gestures**, and **6 of 6 with
a high five**. This audit uses the frozen AIRTLab cam2 predictions and the
publisher's action tags at the pinned source revision. The poor specificity
appears across several types of friendly interaction.

The median R3D score is 0.726 for nonviolent clips and 0.729 for violent clips.
The full-cohort ROC-AUC is 0.546. The two classes therefore overlap heavily
in score on these scenes, which limits what threshold calibration alone can
achieve here.

| Nonviolent action | Clips with tag | R3D–18 false alerts | CNN–LSTM false alerts |
|---|---:|---:|---:|
| Greeting | 33 | 28 | 6 |
| Hug | 16 | 13 | 7 |
| Hand gestures | 15 | 12 | 0 |
| Jump | 9 | 9 | 6 |
| High five | 6 | 6 | 1 |

R3D–18 detects all 20 positive clips tagged with a fight. It misses four of
20 tagged with a simulated club and two of 12 tagged with a punch. CNN–LSTM
misses ten of the 20 fight-tagged clips. These counts describe whole clip
labels. A clip can have several tags, and the audit cannot identify which
individual movement triggered its score. All clips come from one room.

The existing AIRTLab data remains external evidence. For future development,
these error types suggest collecting friendly interactions with fast arm
movements, close contact and several people together in the intended camera
environment. Film the final test in separate sessions and keep those clips
out of model and threshold selection.

To reproduce the audit from Git Bash, obtain these two small CSV files from
the same pinned source revision as the videos. The audit checks their exact
Git blob hashes and the hash of each frozen prediction file.

```bash
mkdir -p data/reports
source_url=https://raw.githubusercontent.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos/1f7747e104301ccaa82ef5a2f6804b51ced1c398/violence-detection-dataset
curl -fL "$source_url/nonviolent-action-classes.csv" -o data/reports/airtlab-nonviolent-actions.csv
curl -fL "$source_url/violent-action-classes.csv" -o data/reports/airtlab-violent-actions.csv
ml/.venv/Scripts/python.exe scripts/audit_airtlab_actions.py
```

The result is saved locally in `data/reports/airtlab-action-errors.json`.
