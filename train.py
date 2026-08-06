"""
Fine-tune YOLOv11 on the Weapon Detection (X-Ray Images) dataset.

Usage:
    python train.py

Recommended: run this on Google Colab (free GPU) or any machine with a GPU.
On CPU-only machines it will still work but will be much slower -- lower
'epochs' and 'imgsz' below if you need a quick CPU run.
"""

from ultralytics import YOLO

def main():
    # Start from the official pretrained YOLOv11 nano weights (transfer learning)
    model = YOLO("yolo11n.pt")

    results = model.train(
        data="dataset/data.yaml",
        epochs=100,          # increase if you have more data / a GPU
        imgsz=640,
        batch=8,
        patience=20,         # early stopping if val loss plateaus
        project="runs",
        name="weapon_detector",
        exist_ok=True,
    )

    # Validate on the val split
    metrics = model.val()
    print(metrics)

    # Best weights are saved at runs/weapon_detector/weights/best.pt
    print("Best weights saved at: runs/weapon_detector/weights/best.pt")


if __name__ == "__main__":
    main()
