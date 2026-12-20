"""Single place that knows where data lives (see docs/decisions/0001-project-layout-and-storage.md).

DSS_DATA_ROOT    hot data on the internal NVMe (default: <repo>/data)
DSS_ARCHIVE_ROOT cold archive on the external SSD (default: /run/media/barbosaz1/Backup/digital-sixth-sense)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("DSS_DATA_ROOT", REPO_ROOT / "data"))
ARCHIVE_ROOT = Path(
    os.environ.get("DSS_ARCHIVE_ROOT", "/run/media/barbosaz1/Backup/digital-sixth-sense")
)

EPIC_ANNOTATIONS = DATA_ROOT / "raw" / "epic100_annotations"
RULSTM_EK100 = DATA_ROOT / "raw" / "rulstm_ek100"
RULSTM_FEATURES = DATA_ROOT / "raw" / "rulstm_features"
RESULTS = REPO_ROOT / "results"
UCF_CRIME = DATA_ROOT / "raw" / "ucf_crime"
