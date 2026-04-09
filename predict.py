# predict.py
# ─────────────────────────────────────────────
# Test the trained model on a single image
# ─────────────────────────────────────────────

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import sys
import os

# ── Config ──
MODEL_PATH  = "model/waste_cnn_model.keras"
IMG_SIZE    = (224, 224)
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# Disposal advice for each class
DISPOSAL_ADVICE = {
    'cardboard': '♻️  Flatten and place in the recycling bin.',
    'glass'    : '🟢 Rinse and place in the glass recycling bin.',
    'metal'    : '🔩 Clean and place in the metal recycling bin.',
    'paper'    : '📄 Dry paper goes in the recycling bin.',
    'plastic'  : '🧴 Check the number — recycle if accepted locally.',
    'trash'    : '🗑️  Place in the general waste / landfill bin.'
}

def predict_waste(img_path: str):
    """Load an image and predict its waste class."""

    if not os.path.exists(img_path):
        print(f"❌ Image not found: {img_path}")
        return

    # Load and preprocess
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0       # Normalize
    img_array = np.expand_dims(img_array, axis=0)      # Add batch dimension (1, 224, 224, 3)

    # Load model and predict
    model = load_model(MODEL_PATH)
    predictions = model.predict(img_array, verbose=0)  # Shape: (1, 6)

    pred_index      = np.argmax(predictions[0])
    pred_class      = CLASS_NAMES[pred_index]
    confidence      = predictions[0][pred_index] * 100

    # ── Display Result ──
    print(f"\n{'='*40}")
    print(f"🖼️  Image    : {img_path}")
    print(f"🏷️  Category : {pred_class.upper()}")
    print(f"📊 Confidence: {confidence:.2f}%")
    print(f"💡 Advice   : {DISPOSAL_ADVICE[pred_class]}")
    print(f"{'='*40}\n")

    # ── Plot ──
    plt.figure(figsize=(8, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(image.load_img(img_path))
    plt.title(f"Predicted: {pred_class.upper()} ({confidence:.1f}%)")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    colors = ['green' if i == pred_index else 'lightblue' for i in range(len(CLASS_NAMES))]
    plt.barh(CLASS_NAMES, predictions[0] * 100, color=colors)
    plt.xlabel('Confidence (%)')
    plt.title('Class Probabilities')
    plt.xlim(0, 100)

    plt.tight_layout()
    plt.show()

    return pred_class, confidence

# Run from terminal: python predict.py path/to/image.jpg
if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    predict_waste(img_path)