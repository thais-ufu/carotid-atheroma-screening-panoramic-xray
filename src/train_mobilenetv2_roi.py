"""
train_mobilenetv2_roi.py
Lightweight training pipeline for carotid atheroma classification.
Author: Thais Martins Jajah Carlos, 2025
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from sklearn.utils.class_weight import compute_class_weight


def build_model(input_shape=(320, 640, 3), dropout_rate=0.3, unfreeze_ratio=0.7):
    """
    Create MobileNetV2-based binary classifier.
    unfreeze_ratio: fraction of backbone layers allowed to train.
    """
    base = MobileNetV2(weights="imagenet", include_top=False,
                       input_shape=input_shape)
    x = GlobalAveragePooling2D()(base.output)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)
    out = Dense(1, activation="sigmoid")(x)
    model = Model(inputs=base.input, outputs=out)

    # Freeze a proportion of layers for transfer learning
    cutoff = int(len(base.layers) * (1 - unfreeze_ratio))
    for layer in base.layers[:cutoff]:
        layer.trainable = False
    for layer in base.layers[cutoff:]:
        layer.trainable = True

    return model


def main(args):
    # Reproducibility
    tf.random.set_seed(42)

    # Data generators (training with augmentation, val without)
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        horizontal_flip=True,
        rotation_range=5,
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.1,
    ).flow_from_directory(
        os.path.join(args.data_root, "train"),
        target_size=(320, 640),  # (height, width)
        class_mode="binary",
        batch_size=args.batch,
    )

    val_gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        os.path.join(args.data_root, "val"),
        target_size=(320, 640),
        class_mode="binary",
        batch_size=args.batch,
        shuffle=False,
    )

    # Compute class weights from training distribution
    labels = train_gen.classes
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(labels),
        y=labels
    )
    cw = {i: w for i, w in enumerate(class_weights)}
    print("Class weights:", cw)

    # Build model
    model = build_model(
        input_shape=(320, 640, 3),
        dropout_rate=args.dropout,
        unfreeze_ratio=args.unfreeze_ratio
    )

    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.base_lr),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )

    # Callbacks
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = ModelCheckpoint(
        filepath=os.path.join(args.out_dir, "best_model.keras"),
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    )
    es = EarlyStopping(
        monitor="val_auc",
        patience=4,
        restore_best_weights=True
    )
    lr_sched = ReduceLROnPlateau(
        monitor="val_auc",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )

    # Train
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        class_weight=cw,
        callbacks=[ckpt, es, lr_sched],
    )

    print("Training finished. Best model saved to:", args.out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root folder with train/ val/ test/ subfolders")
    parser.add_argument("--out_dir", type=str, default="./runs",
                        help="Where to save checkpoints and logs")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--base_lr", type=float, default=1e-3)
    parser.add_argument("--unfreeze_ratio", type=float, default=0.7,
                        help="Fraction of backbone layers to fine-tune")
    parser.add_argument("--dropout", type=float, default=0.3)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    main(args)
