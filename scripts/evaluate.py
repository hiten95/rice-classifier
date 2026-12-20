from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]

def main():
    paths, labels = [], []
    for label, name in enumerate(CLASSES):
        files = sorted((ROOT / "rice-image-dataset" / "Rice_Image_Dataset" / name).glob("*.jpg"))[:1000]
        paths += [str(p) for p in files]; labels += [label] * len(files)
    _, test_paths, _, test_labels = train_test_split(paths, labels, test_size=.15, stratify=labels, random_state=42)
    def load(path, label):
        image = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
        return tf.image.resize(image, (128, 128)) / 255.0, label
    dataset = tf.data.Dataset.from_tensor_slices((test_paths, test_labels)).map(load).batch(32)
    model = tf.keras.models.load_model(ROOT / "models" / "CNN_model.keras")
    predicted = np.argmax(model.predict(dataset, verbose=0), axis=1)
    output = ROOT / "reports"; output.mkdir(exist_ok=True)
    (output / "classification_report.json").write_text(json.dumps(classification_report(test_labels, predicted, target_names=CLASSES, output_dict=True), indent=2))
    np.savetxt(output / "confusion_matrix.csv", confusion_matrix(test_labels, predicted), fmt="%d", delimiter=",")
    print(classification_report(test_labels, predicted, target_names=CLASSES))

if __name__ == "__main__": main()
