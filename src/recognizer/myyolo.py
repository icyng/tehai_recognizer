from pathlib import Path
from typing import cast

from ultralytics import YOLO
from recognizer.paths import resolve_image_path, resolve_model_path


def MYYOLO(
    model_path: str | Path,
    image_path: str | Path,
    conf: float = 0.5,
    iou: float = 0.5,
    show: bool = False
) -> tuple[list[dict[str, float | str]], list[str]]:
    """指定されたモデルを使用して指定画像内の牌を検出し、結果を整形して返す

    Args:
        model_path (str): モデルのパス
        image_path (str): ファイルのパス
        conf (float, optional): 検出の信頼度閾値
        iou (float, optional): IoUの閾値
    Returns:
        tuple:
            - list[dict]: 検出された牌の情報を含む辞書
            - list[str]: 検出された牌の名前のリスト
    """
    
    model = YOLO(str(resolve_model_path(model_path)))
    result = model.predict(
        source=str(resolve_image_path(image_path)),
        conf=conf,
        iou=iou,
        save=False
    )[0]
    if show: 
        result.show(font_size=3, line_width=2)
    cls_names = model.names
    
    boxes = result.boxes
    tile_infos: list[dict[str, float | str]] = []
    if boxes is None or cls_names is None:
        return tile_infos, []
    
    for box in boxes:
        class_id = int(box.cls[0])
        if isinstance(cls_names, dict):
            cls_name = cls_names.get(class_id, str(class_id))
        else:
            cls_name = cls_names[class_id]
        conf_value = float(box.conf[0].item())
        ltop = float(box.xyxy[0][0].item())
        tile_infos.append({
            'point':ltop,
            'conf':conf_value,
            'class':str(cls_name)
        })
    
    tile_infos.sort(key=lambda x:x['point'])
    tile_names = [cast(str, h['class']) for h in tile_infos]
    return tile_infos, tile_names
