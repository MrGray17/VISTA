# Member 1: data engineering

**Inputs:** Legally obtained Hockey Fights and RWF-2000 videos, dataset licensing terms, and `contracts/README.md`.

**Outputs:** Dataset audit, validated `video_id,relative_path,label,dataset,split,group_id` manifest, duplicate/corrupt video report, group-safe splits, and small redistributable reference fixtures when licensing permits.

**Dependencies:** Coordinate clip timestamp and RGB conventions with member 4; provide identical held-out test video IDs to members 2 and 3. Keep original data outside Git.

**Acceptance:** Every path resolves within the dataset root, every video decodes, labels are 0/1, groups do not cross splits, official splits are preserved where appropriate, and each excluded video has a reason. Test the manifest validator against corrupt files, duplicate hashes, path traversal, and split leakage.
