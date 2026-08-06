"""
Run predictions with the fine-tuned YOLOv11 weapon detector on the test images.

Usage:
    python predict.py
"""

from ultralytics import YOLO

def main():
    model = YOLO("best.pt")

    results = model.predict(
        source="dataset/test/images",
        conf=0.25,
        save=True,             # writes annotated images to runs/detect/predict*
        project="runs/detect",
        name="predict",
        exist_ok=True,
    )

    for r in results:
        names = [model.names[int(c)] for c in r.boxes.cls] if r.boxes is not None else []
        print(r.path.split("/")[-1], "->", names)

    print("\nAnnotated predictions saved to runs/detect/predict/")


if __name__ == "__main__":
    main()
