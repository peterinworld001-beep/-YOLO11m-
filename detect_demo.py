"""
Run inference with trained YOLO11m on ExDark validation images.
Saves visualization results to runs/demo/.
"""
import os
import random
from pathlib import Path
from ultralytics import YOLO

# Configuration
MODEL_PATH = "runs/train/exdark_yolo11m/weights/best.pt"
VAL_IMAGES_DIR = Path("datasets/ExDark/images/val")
OUTPUT_DIR = "runs/demo"
NUM_SAMPLES = 20
SEED = 42
CONF_THRESHOLD = 0.25

CLASSES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table"
]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load trained model
    model = YOLO(MODEL_PATH)

    # Get sample images
    all_images = sorted(VAL_IMAGES_DIR.glob("*.*"))
    random.seed(SEED)
    samples = random.sample(all_images, min(NUM_SAMPLES, len(all_images)))

    for img_path in samples:
        # Run inference
        results = model(
            str(img_path),
            conf=CONF_THRESHOLD,
            device='cpu',
        )[0]

        # Save annotated image
        output_path = os.path.join(OUTPUT_DIR, img_path.name)
        results.save(filename=output_path)

        # Print detections
        if results.boxes:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                print(f"{img_path.name}: {CLASSES[cls_id]} {conf:.2f}")

    print(f"\nResults saved to {OUTPUT_DIR}/")
    print(f"Processed {len(samples)} images")


if __name__ == "__main__":
    main()
