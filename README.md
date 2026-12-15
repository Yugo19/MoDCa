# MoDCa — Mammography cancer detection

Binary breast cancer detection on mammograms (RSNA + DDSM) with a fine-tuned VGG16-BN, DICOM preprocessing, Optuna tuning and Grad-CAM explanations.

![Grad-CAM](docs/images/gradcam.png)

## Pipeline

- **Datasets** — RSNA Screening Mammography + DDSM / DDSM2 (balanced subset)
- **Preprocessing** — DICOM → normalized 8-bit, CLAHE, MONOCHROME1 inversion, 256 × 256, 3-channel grayscale
- **Model** — VGG16-BN, frozen features, classifier replaced with a single logit (`BCEWithLogitsLoss`)
- **Tuning** — Optuna over batch size, learning rate, momentum, weight decay
- **Explainability** — Grad-CAM heatmaps

| Loss | Accuracy |
|:----:|:--------:|
| ![Loss curve](docs/images/loss-curve.png) | ![Accuracy curve](docs/images/accuracy-curve.png) |

![Confusion matrix](docs/images/confusion-matrix.png)

## Usage

```bash
pip install -r requirements.txt

python train.py                    # DICOM training + Optuna study
python single_channel_training.py  # single-channel variant
python training_with_png.py        # PNG dataset variant
jupyter notebook inference.ipynb   # curves, evaluation, Grad-CAM
```

> Scripts contain hardcoded local paths (`~/Data/...`, `/home/whif/Data/...`). Update them to your dataset location before running.

## Files

- `train.py`, `single_channel_training.py`, `training_with_png.py` — training variants
- `inference.ipynb` — loss/accuracy curves, evaluation, Grad-CAM
- `src/dicom_to_jpeg/`, `src/images_processing/` — data utilities
- `docs/images/` — figures used in this README
- `requirements.txt`
