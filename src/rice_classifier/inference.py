from pathlib import Path

import numpy as np
from PIL import Image

from .config import CLASS_NAMES, IMAGE_SIZE


def predict_image(model, image_path: Path) -> tuple[str, float]:
    image = Image.open(image_path).convert("RGB").resize(IMAGE_SIZE)
    batch = np.expand_dims(np.asarray(image, dtype="float32") / 255.0, axis=0)
    probabilities = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return CLASS_NAMES[index], float(probabilities[index])
