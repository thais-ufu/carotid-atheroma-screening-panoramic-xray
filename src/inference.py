"""
inference.py
Run inference on a single ROI image using a trained model.
"""

import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

def load_and_preprocess(img_path, target_size=(320, 640)):
    img = image.load_img(img_path, color_mode="grayscale",
                         target_size=target_size)
    arr = image.img_to_array(img) / 255.0  # shape (H,W,1)
    # replicate grayscale to 3 channels
    arr = np.repeat(arr, 3, axis=-1)       # shape (H,W,3)
    arr = np.expand_dims(arr, axis=0)      # shape (1,H,W,3)
    return arr

def main(args):
    model = tf.keras.models.load_model(args.model)
    x = load_and_preprocess(args.img)
    prob = model.predict(x)[0][0]
    print(f"Predicted probability of 'atheroma' = {prob:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        help="Path to .keras model checkpoint")
    parser.add_argument("--img", type=str, required=True,
                        help="Path to ROI image (PNG/JPG)")
    args = parser.parse_args()
    main(args)
