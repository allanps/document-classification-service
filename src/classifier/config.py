"""Static configuration: dataset paths, label vocabulary, label normalization.

Kept dependency-free so scripts, the training pipeline, and the API share one source
of truth for what the classes are and where the data lives.
"""

from __future__ import annotations

from pathlib import Path

# Repository-relative paths. Resolved from this file so they hold regardless of cwd.
PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
EVAL_DIR = REPO_ROOT / "eval"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "model.joblib"

# The label used when a document is rejected as out-of-distribution. This is never a
# trained class; the brief is explicit that the "other" folder is a test set, not
# training data.
OOD_LABEL = "other"

# The ten in-distribution classes, in canonical (lowercased, brief-spelled) form.
CLASS_LABELS: tuple[str, ...] = (
    "business",
    "entertainment",
    "food",
    "graphics",
    "historical",
    "medical",
    "politics",
    "space",
    "sport",
    "technology",
)

# The dataset ships one folder per class. Folder names are normalized to canonical
# labels here. The only divergence is the misspelled "technologie" directory.
FOLDER_TO_LABEL: dict[str, str] = {
    "business": "business",
    "entertainment": "entertainment",
    "food": "food",
    "graphics": "graphics",
    "historical": "historical",
    "medical": "medical",
    "politics": "politics",
    "space": "space",
    "sport": "sport",
    "technologie": "technology",
}

# Default seed so splits and training are reproducible.
RANDOM_SEED = 42
