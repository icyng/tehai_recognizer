try:
    from scripts._bootstrap import add_src_to_path
except ModuleNotFoundError:
    from _bootstrap import add_src_to_path

add_src_to_path()

from ultralytics import YOLO  # noqa: E402
from recognizer.paths import (  # noqa: E402
    AUTO_ANNOTATE_IMAGES_DIR,
    AUTO_ANNOTATE_OUTPUTS_DIR,
    ensure_dir,
    resolve_model_path,
)

def main():
    model = YOLO(str(resolve_model_path("best.pt")))
    ensure_dir(AUTO_ANNOTATE_OUTPUTS_DIR)

    model.predict(
        source=str(AUTO_ANNOTATE_IMAGES_DIR),
        save_txt=True,
        save_conf=False,
        project=str(AUTO_ANNOTATE_OUTPUTS_DIR.parent),
        name=AUTO_ANNOTATE_OUTPUTS_DIR.name,
        exist_ok=True,
        iou=0.5,
        imgsz=640,
        device=0
    )


if __name__ == "__main__":
    main()
