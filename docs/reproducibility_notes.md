# Reproducibility Notes

- All experiments used a fixed, stratified train/val/test split:
  - train: 157 negatives / 107 positives
  - val:   34 negatives / 23 positives
  - test:  34 negatives / 23 positives
- ROI size: 640 × 320 pixels, centered at the C3–C4 carotid bifurcation region.
- Grayscale replicated to 3 channels for MobileNetV2 ImageNet weights.
- Data augmentation (training only): horizontal flip, small rotations (≈5°),
  translations (≤5%), zoom (≤10%). No shear / elastic.
- Class imbalance handled with class weights.
- Two-stage fine-tuning:
  1. warmup (head training with most of backbone frozen)
  2. partial unfreezing of ~70% top layers with lower LR
- Validation AUC used for checkpoint selection.
- Test performance reported at two operating points:
  - Youden J (balanced sens/spec)
  - Sens≈0.80 (sensitivity-targeted)
