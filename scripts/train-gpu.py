try:
    from scripts._bootstrap import add_src_to_path
except ModuleNotFoundError:
    from _bootstrap import add_src_to_path

add_src_to_path()

from ultralytics import YOLO  # noqa: E402
from recognizer.paths import DATASET_YAML, TRAIN_OUTPUTS_DIR, ensure_dir, resolve_model_path  # noqa: E402

def main():
    version = "yolov12m.pt"
    model = YOLO(str(resolve_model_path(version)))
    project_dir = ensure_dir(TRAIN_OUTPUTS_DIR)
    model.train(
        data=str(DATASET_YAML),
        epochs=500,
        batch=16,
        device="0",
        project=str(project_dir),
        name="yolov12m_tehai_gpu",
        exist_ok=True,
    )
    metrics = model.val(data=str(DATASET_YAML), device="0")
    print(metrics.box.map)
    print(metrics.box.map50)
    print(metrics.box.map75)
    print(metrics.box.maps)

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()  # Windows 環境のために必要
    main()
