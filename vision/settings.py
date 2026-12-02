"""Central configuration for the Smart Library vision detection module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VIDEO_PATH = ROOT / "library_video.mp4"
FRAMES_DIR = ROOT / "data" / "frames"
DESKS_CONFIG = ROOT / "config" / "desks_config.json"
MODELS_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs"

# Default open-vocabulary model (no custom training required)
DEFAULT_MODEL = "yoloe-11l-seg.pt"

# Legacy COCO class list (still used by tools/benchmark_models.py)
PERSON_CLASS = "person"
ITEM_CLASSES = [
    "backpack", "handbag", "suitcase",
    "bottle", "cup",
    "laptop", "cell phone", "book",
    "mouse", "keyboard",
]
TARGET_CLASSES = [PERSON_CLASS] + ITEM_CLASSES


def class_ids(model_names: dict, wanted=TARGET_CLASSES) -> list[int]:
    """Translate class names to a COCO model's integer ids."""
    name_to_id = {name: idx for idx, name in model_names.items()}
    return [name_to_id[n] for n in wanted if n in name_to_id]


# Open-vocabulary prompts -> canonical output label.
# Prompts mapped to None act as background distractors: detecting them prevents
# background furniture/trash from being misclassified as personal belongings.
PROMPT_TO_LABEL: dict[str, str | None] = {
    # People
    "person": "person",
    # Bags
    "backpack": "backpack",
    "handbag": "bag",
    "tote bag": "bag",
    # Electronics
    "laptop": "laptop",
    "tablet": "tablet",
    "keyboard": "keyboard",
    "computer mouse": "mouse",
    "cell phone": "phone",
    "headphones": "headphones",
    "charger": "charger",
    # Books & stationery
    "book": "book",
    "notebook": "notebook",
    "pen": "pen",
    "pencil case": "pencil_case",
    # Drinks
    "bottle": "bottle",
    "thermos": "bottle",
    "cup": "cup",
    "mug": "cup",
    # Clothing / seat-holding items
    "jacket": "jacket",
    "coat": "jacket",
    "hoodie": "jacket",
    "sweater": "jacket",
    "scarf": "scarf",
    # Other personal items
    "umbrella": "umbrella",
    "wallet": "wallet",
    # Background distractors (suppressed from output)
    "trash can": None,
    "garbage bag": None,
    "office chair": None,
    "desk": None,
    "desk partition": None,
    "power outlet": None,
}

# Distractor prompts whose bounding boxes also suppress overlapping item detections.
# Keep only compact non-desk objects here (NOT large furniture like desks/partitions!).
SUPPRESSOR_DISTRACTORS = {"trash can", "garbage bag", "power outlet"}

# Per-label minimum confidence thresholds
DEFAULT_MIN_CONF = 0.22
LABEL_MIN_CONF: dict[str, float] = {
    "person": 0.30,
    "backpack": 0.28,
    "bag": 0.32,
    "laptop": 0.24,
    "tablet": 0.26,
    "keyboard": 0.24,
    "mouse": 0.24,
    "phone": 0.28,
    "headphones": 0.25,
    "charger": 0.26,
    "book": 0.24,
    "notebook": 0.24,
    "pen": 0.22,
    "pencil_case": 0.24,
    "bottle": 0.20,
    "cup": 0.24,
    "jacket": 0.18,
    "scarf": 0.24,
    "umbrella": 0.26,
    "wallet": 0.38,
}

# Inference geometry & merging defaults
FULL_IMGSZ = 1280
TILE_IMGSZ = 960
RAW_CONF = 0.16
TILE_ROWS = 2
TILE_COLS = 2
TILE_OVERLAP = 0.15
SAME_LABEL_NMS_IOU = 0.50
SAME_LABEL_IOS_SUPPRESS = 0.70  # remove tile-edge sub-fragments inside a larger box
CROSS_ITEM_NMS_IOU = 0.65       # avoid labeling the same physical item twice
MAX_ITEM_AREA_RATIO = 0.25      # no single personal item covers >25% of a wide library frame
