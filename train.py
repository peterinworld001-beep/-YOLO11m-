"""
Train YOLO11m on ExDark dataset for low-light object detection.
"""
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent


def main():
    model = YOLO(BASE_DIR / "yolo11m.pt")

    results = model.train(
        data=str(BASE_DIR / "datasets/ExDark/exdark.yaml"),
        epochs=150,
        batch=16,
        imgsz=640,
        optimizer="AdamW",
        patience=30,
        project=str(BASE_DIR / "runs" / "train"),
        name="exdark_yolo11m",
        pretrained=True,
        amp=True,
        device=0,
    )

    print("Training complete!")
    print(f"Best model saved to: {BASE_DIR / 'runs/train/exdark_yolo11m/weights/best.pt'}")


if __name__ == "__main__":
    main()
