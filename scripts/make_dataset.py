import random
import shutil
from pathlib import Path
from typing import Sequence
try:
    from scripts._bootstrap import add_src_to_path
except ModuleNotFoundError:
    from _bootstrap import add_src_to_path

add_src_to_path()

from recognizer.paths import DATASET_DIR, DATASET_ORG_DIR, ensure_dir  # noqa: E402

def split_data(
    image_source_folder: Path,
    label_source_folder: Path,
    o_folders: Sequence[str],
    ratios: Sequence[float],
    pic_num: int
):
    """
    指定した画像・ラベルフォルダからデータを train/val/test に分割し、対応するフォルダにコピーする関数

    Args:
        image_source_folder (str): 画像ファイルが格納されているソースフォルダのパス（フォーマット文字列）
        label_source_folder (str): ラベルファイルが格納されているソースフォルダのパス（フォーマット文字列）
        o_folders (list): 出力フォルダ名のリスト（例: ["test", "val", "train"]）
        ratios (list): o_folders に対応する各フォルダへの分割比（例: [0.1, 0.2, 0.7]）
        pic_num (int): 処理対象のソースフォルダ番号（例: 1 → "pic1"）、フォーマット文字列にしてるのはそのため
    """

    for folder in o_folders:
        ensure_dir(DATASET_DIR / "mj" / "images" / folder)
        ensure_dir(DATASET_DIR / "mj" / "labels" / folder)

    source_image_dir = image_source_folder / f"pic{pic_num}" / "images"
    source_label_dir = label_source_folder / f"pic{pic_num}" / "labels"

    image_files = sorted(path.name for path in source_image_dir.iterdir() if path.is_file())
    label_files = sorted(path.name for path in source_label_dir.iterdir() if path.is_file())

    random.seed(42)
    all_files = list(zip(image_files, label_files))
    if not all_files:
        return
    random.shuffle(all_files)
    shuffled_images, shuffled_labels = zip(*all_files)
    image_files = list(shuffled_images)
    label_files = list(shuffled_labels)

    total = len(image_files)
    group_sizes = [int(total * ratio) for ratio in ratios]
    groups: list[tuple[list[str], list[str]]] = [([], []) for _ in o_folders]
    start = 0
    for i, size in enumerate(group_sizes):
        groups[i] = (image_files[start:start + size], label_files[start:start + size])
        start += size

    if start < total:
        last_index = len(o_folders) - 1
        prev_images, prev_labels = groups[last_index]
        groups[last_index] = (
            prev_images + image_files[start:],
            prev_labels + label_files[start:],
        )

    for group_index, (images, labels) in enumerate(groups):
        for image, label in zip(images, labels):
            image_source_path = source_image_dir / image
            label_source_path = source_label_dir / label

            image_target_path = (
                DATASET_DIR / "mj" / "images" / o_folders[group_index] / f"{pic_num}{image}"
            )
            label_target_path = (
                DATASET_DIR / "mj" / "labels" / o_folders[group_index] / f"{pic_num}{label}"
            )

            shutil.copy(image_source_path, image_target_path)
            shutil.copy(label_source_path, label_target_path)

def main():
    output_folders = ["test", "val", "train"]
    ratios = [1 / 10, 2 / 10, 7 / 10]
    pic_nums = 12

    for i in range(pic_nums):
        split_data(DATASET_ORG_DIR, DATASET_ORG_DIR, output_folders, ratios, i + 1)


if __name__ == "__main__":
    main()
