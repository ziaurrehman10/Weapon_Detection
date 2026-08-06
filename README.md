Live link: https://weapondetection-dpgticucvlbjk5bxjluqsq.streamlit.app/
# Weapon Detection (X-Ray Images) — YOLOv11

Fine-tuned YOLOv11 nano model that detects prohibited items in baggage
X-ray scans: **gun, hammer, knife, pliers, scissors, wrench**. Includes a
Streamlit app (`app.py`) that combines the frontend (upload UI) and backend
(model inference) in one file.

## ⚠️ About the dataset

The provided export only contained a single 60-image split (labeled
`test/` by Roboflow) — no separate train/valid folders. To fine-tune
properly, it was re-split 70/15/15 into `dataset/train`, `dataset/valid`,
`dataset/test` (see `dataset/data.yaml`). Because of the very small
dataset size, this is a solid proof-of-concept model, not
production-grade — accuracy would improve a lot with more images. Results
on the held-out test split: **mAP50 = 0.87, mAP50-95 = 0.79**.

If you'd rather train on the full original Roboflow dataset (more images),
grab it directly from the source project and re-run `train.py`:
https://universe.roboflow.com/deeplearning-0xtxh/xray-yci0j-somub

## Project structure

```
.
├── app.py              # Streamlit frontend + backend (combined)
├── train.py             # Fine-tuning script
├── predict.py           # Run inference on the test images
├── best.pt               # Fine-tuned model weights
├── requirements.txt
├── dataset/
│   ├── data.yaml
│   ├── train/ valid/ test/   # images + YOLO-format labels
└── runs/                # training logs, plots, metrics (generated)
```

## Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# (optional) re-train from scratch
python train.py

# run predictions on the test set
python predict.py

# launch the app
streamlit run app.py
```

Open http://localhost:8501, upload an X-ray image, and view detections.

## Deploy live (free options)

### Option A — Streamlit Community Cloud (easiest)
1. Push this whole folder to a **public GitHub repo** (include `best.pt` —
   it's only ~5MB, well under GitHub's 100MB limit).
2. Go to https://share.streamlit.io → "New app" → connect your GitHub repo.
3. Set the main file to `app.py`. Deploy.
4. You'll get a live URL like `https://<your-app>.streamlit.app`.

### Option B — Hugging Face Spaces
1. Create a new Space → SDK: **Streamlit**.
2. Push this repo's files to the Space's git repo (`git push`), or upload
   via the web UI. Make sure `best.pt` and `requirements.txt` are included.
3. The Space builds automatically and gives you a live URL
   (`https://huggingface.co/spaces/<user>/<space>`).

### What to submit
- Live app URL (from Streamlit Cloud or HF Spaces)
- GitHub repository URL
