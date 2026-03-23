# Hi, This is a tool for analyzing mahjong hands 👋

The code used for training and inference is provided. The dataset is not publicly available.

Run commands with `uv run ...`.

- Demo: `uv run usage.py`
- Auto annotation: `uv run scripts/auto_annotate.py`
- Dataset split: `uv run scripts/make_dataset.py`
- Label conversion: `uv run scripts/roboflow_to_yolo.py`

Outputs are stored under `assets/outputs/`.

- Predictor images: `assets/outputs/res/`
- Predictor summary: `assets/outputs/res.txt`
- Training runs: `assets/outputs/runs_mj/`

![result](./assets/result.png)
