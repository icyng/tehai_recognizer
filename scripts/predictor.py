try:
    from scripts._bootstrap import add_src_to_path
except ModuleNotFoundError:
    from _bootstrap import add_src_to_path

add_src_to_path()

from ultralytics import YOLO  # noqa: E402
from recognizer.paths import (  # noqa: E402
    DATASET_MJ_TEST_IMAGES_DIR,
    PREDICTOR_OUTPUTS_DIR,
    PREDICTOR_RESULT_FILE,
    ensure_dir,
    resolve_model_path,
)


def main():
    image_dir = DATASET_MJ_TEST_IMAGES_DIR
    output_dir = ensure_dir(PREDICTOR_OUTPUTS_DIR)
    result_file = PREDICTOR_RESULT_FILE

    file_paths = sorted(
        path for path in image_dir.iterdir() if path.is_file() and path.suffix != ".db"
    )
    file_names = [path.name for path in file_paths]

    model = YOLO(str(resolve_model_path("best.pt")))
    results = model([str(path) for path in file_paths])
    class_names = model.names

    with result_file.open("w", encoding="utf-8") as output:
        for result, name in zip(results, file_names):
            boxes = result.boxes
            print(f"# result : {name}", file=output)
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = box.conf[0]
                class_name = class_names[class_id]
                print(f"{class_name}({confidence:.3f})", file=output)
            result.save(filename=str(output_dir / f"r{name}"), font_size=3, line_width=2)


if __name__ == "__main__":
    main()
