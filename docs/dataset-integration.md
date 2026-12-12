# Dataset integration

Use `contracts/dataset-manifest.example.csv` as the column format. Store source footage outside the repository. Validate that each path is relative and inside its dataset root, that videos decode, that labels are 0/1, and that duplicate videos and shared source groups stay in one split. Record licensing and provenance for Hockey Fights and RWF-2000; preserve official splits where supplied. Train both models on a documented protocol and compare them on the same held-out videos. Choose thresholds on validation data only.
