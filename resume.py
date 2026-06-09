"""
可从 last.pt 或 best.pt 继续训练（非 resume 模式，因为 checkpoint 无优化器状态）
用法: python resume.py          # 默认从 last.pt 继续
      python resume.py best     # 从 best.pt 继续
"""
import sys
from pathlib import Path
from ultralytics import YOLO

WEIGHTS_DIR = Path("runs/train/exdark_yolo11m/weights")
DATA_YAML = "datasets/ExDark/exdark.yaml"

if __name__ == "__main__":
    # 选择权重
    use_best = len(sys.argv) > 1 and sys.argv[1] == "best"
    weight_name = "best.pt" if use_best else "last.pt"
    weight_path = WEIGHTS_DIR / weight_name

    if not weight_path.exists():
        print(f"未找到权重: {weight_path}")
        exit(1)

    model = YOLO(str(weight_path))

    results = model.train(
        data=DATA_YAML,
        epochs=150,
        batch=16,
        imgsz=640,
        optimizer="AdamW",
        patience=30,
        project="runs/train",
        name="exdark_yolo11m_continued",
        pretrained=True,
        amp=True,
        device=0,
    )
