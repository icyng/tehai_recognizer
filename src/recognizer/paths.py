from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"
OUTPUTS_DIR = ASSETS_DIR / "outputs"
PREDICTOR_OUTPUTS_DIR = OUTPUTS_DIR / "res"
PREDICTOR_RESULT_FILE = OUTPUTS_DIR / "res.txt"
AUTO_ANNOTATE_OUTPUTS_DIR = OUTPUTS_DIR / "auto_annotate"
DATASET_DIR = PROJECT_ROOT / "data"
DATASET_YAML = DATASET_DIR / "coco128.yml"
DATASET_ORG_DIR = DATASET_DIR / "org"
DATASET_MJ_TEST_IMAGES_DIR = DATASET_DIR / "mj" / "images" / "test"
AUTO_ANNOTATE_IMAGES_DIR = DATASET_DIR / "auto_annotate" / "images"
TRAIN_OUTPUTS_DIR = OUTPUTS_DIR / "runs_mj"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_model_path(model_path: str | Path) -> Path:
    path = Path(model_path)
    candidates = []

    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend(
            [
                Path.cwd() / path,
                PROJECT_ROOT / path,
                MODELS_DIR / path,
                MODELS_DIR / path.name,
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    fallback = path if path.is_absolute() else MODELS_DIR / path.name
    return fallback.resolve()


def resolve_image_path(image_path: str | Path) -> Path:
    path = Path(image_path)
    candidates = []

    if path.is_absolute():
        candidates.append(path)
    else:
        sample_relative = path
        if path.parts and path.parts[0] == "sample":
            sample_relative = Path(*path.parts[1:])

        candidates.extend(
            [
                Path.cwd() / path,
                PROJECT_ROOT / path,
                SAMPLES_DIR / sample_relative,
                SAMPLES_DIR / path.name,
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    fallback = path if path.is_absolute() else SAMPLES_DIR / path.name
    return fallback.resolve()
