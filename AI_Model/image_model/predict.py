import os
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
try:
    import cv2
except Exception:
    cv2 = None


def load_label_map(saved_dir):
    path = os.path.join(saved_dir, 'class_indices.json')
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        class_indices = json.load(f)
    # invert
    labels = {v: k for k, v in class_indices.items()}
    return labels


def simple_severity_by_color(img_path):
    # returns 'Low'/'Medium'/'High' based on brown/yellow pixel ratio
    if cv2 is None:
        return 'Unknown'
    img = cv2.imread(img_path)
    if img is None:
        return 'Unknown'
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # yellow mask
    lower_y = np.array([15, 50, 50])
    upper_y = np.array([40, 255, 255])
    mask_y = cv2.inRange(hsv, lower_y, upper_y)
    # brown-ish (low saturation, low value) approx
    lower_b = np.array([10, 20, 20])
    upper_b = np.array([30, 200, 150])
    mask_b = cv2.inRange(hsv, lower_b, upper_b)

    ratio = (np.count_nonzero(mask_y) + np.count_nonzero(mask_b)) / (img.shape[0]*img.shape[1])
    if ratio < 0.02:
        return 'Low'
    elif ratio < 0.08:
        return 'Medium'
    else:
        return 'High'


def predict_disease(image_path, saved_dir='AI_Model/image_model/saved_models', model_path=None):
    if model_path is None:
        model_path = os.path.join(saved_dir, 'crop_disease_model.h5')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = load_model(model_path)
    labels = load_label_map(saved_dir)

    img = image.load_img(image_path, target_size=(224,224))
    x = image.img_to_array(img)
    x = x / 255.0
    x = np.expand_dims(x, axis=0)

    preds = model.predict(x)[0]
    best_idx = int(np.argmax(preds))
    confidence = float(preds[best_idx]) * 100.0
    if labels:
        disease_name = labels.get(best_idx, f'class_{best_idx}')
    else:
        disease_name = f'class_{best_idx}'

    # severity: prefer color-based if possible, else use confidence
    severity_color = simple_severity_by_color(image_path)

    # fallback severity from confidence
    if confidence < 70:
        severity_conf = 'Low'
    elif confidence < 85:
        severity_conf = 'Medium'
    else:
        severity_conf = 'High'

    # If color-based returned Unknown, use confidence-based, else pick the stronger
    severity = severity_color if severity_color != 'Unknown' else severity_conf

    return {
        'disease': disease_name,
        'confidence_percent': round(confidence, 2),
        'severity': severity
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--saved_dir', default='AI_Model/image_model/saved_models')
    args = parser.parse_args()

    res = predict_disease(args.image, saved_dir=args.saved_dir)
    print(res)
