# Lightweight Deep Learning for Carotid Atheroma Screening in Panoramic Dental Radiographs

This repository contains the training, inference, and visualization code for the study:

> **"Deep Learning-Based Detection of Carotid Artery Atheromas in Panoramic Radiographs"**  
> Carlos, T.M.J.; da Cunha, M.J.; Morais, A.S.; Tofoli, F.L. (2025)

## Overview
A lightweight MobileNetV2-based CNN was trained to classify carotid-region patches (640×320 px) extracted from panoramic dental radiographs as `atheroma` vs `no atheroma`.  
The model achieved ~95% sensitivity and ~94% specificity on an independent held-out test set (57 ROIs) using a Youden J threshold, with AUROC ≈ 0.96.

**Goal:** feasibility / proof-of-concept for opportunistic vascular risk screening during routine dental imaging.

## Folder structure
- `src/`: training, inference, data loader utilities
- `config/`: example hyperparameters used in the paper
- `data/`: instructions to obtain and prepare the public datasets (no patient data is distributed here)
- `results_example/`: illustrative training curves, confusion matrices
- `docs/`: reproducibility notes and citation info
- `requirements.txt`: Python dependencies
- `environment.txt`: hardware / software summary
- `LICENSE`: open-source license

## Data access
We do NOT redistribute patient images here.  
Instead, we provide:
- public dataset sources (Zenodo)
- preprocessing script
- exact train/val/test split description
See `data/README_DATA.md`.

## Environment
See `requirements.txt` (Python 3.x, TensorFlow 2.19.0, Keras 3.10.0, etc.).
Also see `environment.txt` (machine specs, GPU info, etc.).

## How to train
```bash
python src/train_mobilenetv2_roi.py   --data_root ./processed_roi_640x320   --out_dir ./runs_mnetv2_roi_640x320_v2   --batch 16   --epochs 25   --base_lr 1e-3   --unfreeze_ratio 0.7   --dropout 0.3
```

## How to run inference on a single ROI
```bash
python src/inference.py   --model ./runs_mnetv2_roi_640x320_v2/best_model.keras   --img ./example_roi.png
```

## Citation
If you use this repository, please cite:

Carlos TMJ et al. Deep Learning-Based Detection of Carotid Artery Atheromas in Panoramic Radiographs. 2025.

## Contact
For questions or reproduction issues, open an Issue or contact  
thaisjajah@ufu.br
