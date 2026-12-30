"""Grad-CAM heatmap for the leaf-disease CNN.

Grad-CAM highlights the pixels that pushed the model toward its chosen class.
It needs a trained Keras model. The color-lesion highlight in the disease
module is the fallback when those weights are not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def last_conv_layer_name(model) -> str:
    """Find the last layer that still has a height and width."""
    for layer in reversed(model.layers):
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None:
            continue
        if len(output_shape) == 4:
            return layer.name
    raise ValueError("This model has no convolutional layer for Grad-CAM.")


def make_gradcam_heatmap(model, image_batch: np.ndarray, layer_name: str | None = None) -> np.ndarray:
    """Return a 0-1 heatmap for the predicted class."""
    import tensorflow as tf

    layer_name = layer_name or last_conv_layer_name(model)
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output],
    )
    inputs = tf.cast(image_batch, tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(inputs)
        class_index = tf.argmax(predictions[0])
        score = predictions[:, class_index]
    gradients = tape.gradient(score, conv_outputs)
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
    cam = tf.maximum(cam, 0)
    cam = cam / (tf.reduce_max(cam) + tf.constant(1e-8))
    return cam.numpy()


def overlay_heatmap(rgb_image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Blend a heatmap onto the original photo."""
    import cv2
    import matplotlib.cm as color_map

    height, width = rgb_image.shape[:2]
    resized = cv2.resize(heatmap.astype("float32"), (width, height))
    colored = color_map.jet(resized)[:, :, :3]
    colored = (colored * 255).astype(np.uint8)
    blend = (0.62 * rgb_image.astype(np.float32) + 0.38 * colored.astype(np.float32))
    return blend.astype(np.uint8)
