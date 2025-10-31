# Data Preparation and Split

## 1. Datasets
This project uses two publicly available, anonymized panoramic radiograph datasets released on Zenodo.  
These include panoramic images with carotid calcification annotations and non-calcified controls.

We do **not** redistribute images here. You must download them directly from the original sources.

## 2. ROI extraction
From each panoramic radiograph:
- locate the carotid bifurcation region around C3–C4
- crop a fixed 640×320 px region covering that anatomical area
- convert to grayscale
- replicate grayscale to 3 channels for ImageNet compatibility
- normalize intensities to [0,1]

We provide example code in `src/data_loader.py` to prepare images.

## 3. Directory layout expected by the training script
After preprocessing, your data directory should look like this:

processed_roi_640x320/
├─ train/
│  ├─ negatives/
│  └─ positives/
├─ val/
│  ├─ negatives/
│  └─ positives/
└─ test/
   ├─ negatives/
   └─ positives/

Class mapping:
- negatives → 0
- positives → 1

## 4. Train/Val/Test counts
See `split_description.json` for the exact split used in the paper.

## 5. Ethics note
All images are anonymized and publicly released.  
No private patient data is included in this repository.
