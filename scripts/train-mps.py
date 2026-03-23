try:
    from scripts._bootstrap import add_src_to_path
except ModuleNotFoundError:
    from _bootstrap import add_src_to_path

add_src_to_path()

from ultralytics import YOLO  # noqa: E402
from multiprocessing import freeze_support  # noqa: E402
from recognizer.paths import DATASET_YAML, TRAIN_OUTPUTS_DIR, ensure_dir, resolve_model_path  # noqa: E402

WEIGHTS = "yolov12m.pt"
RUN_NAME = "yolov12m_tehai_mps"

def main():
    model = YOLO(str(resolve_model_path(WEIGHTS)))
    project_dir = ensure_dir(TRAIN_OUTPUTS_DIR)
    model.train(
        data=str(DATASET_YAML),
        device="mps",
        batch=16,
        epochs=200,
        patience=30,
        optimizer="AdamW",
        lr0=3e-3,
        lrf=0.2,
        cos_lr=True,
        warmup_epochs=3,
        momentum=0.9,
        weight_decay=5e-4,
        workers=4,
        cache="ram",
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        degrees=0.0, translate=0.04, scale=0.4, shear=0.0,
        fliplr=0.0, flipud=0.0,
        erasing=0.0,
        close_mosaic=15,
        amp=True,
        seed=42,
        conf=0.001,
        iou=0.7,
        agnostic_nms=False,
        max_det=300,
        project=str(project_dir),
        name=RUN_NAME,
        save_period=0,
        verbose=False,
        exist_ok=True,
    )
    model.val(
        data=str(DATASET_YAML),
        device="mps",
        conf=0.001,
        iou=0.7,
        max_det=300,
        save_json=False,
        verbose=False,
    )

if __name__ == "__main__":
    freeze_support()
    main()
