#!/usr/bin/env bash
# Run explicitly in Git Bash; no dataset downloads occur during app startup.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/downloads data/datasets
case "${1:-}" in
  scfd)
    commit=ff83b7c521e5ca4eb67a212cc42dbc54f39d6290
    curl -fL --retry 3 "https://api.github.com/repos/seymanurakti/fight-detection-surv-dataset/git/trees/$commit?recursive=1" -o data/scfd-source-tree.json
    if ! ml/.venv/Scripts/python.exe -m zipfile -t data/downloads/scfd.zip 2>/dev/null; then
      curl -fL --retry 3 --max-filesize 110000000 "https://codeload.github.com/seymanurakti/fight-detection-surv-dataset/zip/$commit" -o data/downloads/scfd.zip
    fi
    ml/.venv/Scripts/python.exe -m zipfile -t data/downloads/scfd.zip
    ml/.venv/Scripts/python.exe -m zipfile -e data/downloads/scfd.zip data/datasets
    ;;
  movies)
    curl -fL --retry 3 --max-filesize 500000000 "https://www.kaggle.com/api/v1/datasets/download/naveenk903/movies-fight-detection-dataset?datasetVersionNumber=1" -o data/downloads/movies.zip
    ml/.venv/Scripts/python.exe -m zipfile -t data/downloads/movies.zip
    ml/.venv/Scripts/python.exe -m zipfile -e data/downloads/movies.zip data/datasets/movies
    ;;
  *)
    echo 'Usage: bash scripts/download_small_dataset.sh scfd|movies' >&2
    echo 'Violent-Flows requires the authors access form; see docs/external-datasets.md.' >&2
    exit 2
    ;;
esac
