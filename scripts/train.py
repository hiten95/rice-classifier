"""Train a balanced CNN on exactly 5,000 rice images."""
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "rice-image-dataset" / "Rice_Image_Dataset"
MODEL_PATH = ROOT / "models" / "CNN_model.keras"
CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
PER_CLASS = 1000
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42


def make_dataset(paths, labels, training=False):
    def load(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, IMAGE_SIZE) / 255.0
        return image, label

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels)).map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(1000, seed=SEED)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def main():
    paths, labels = [], []
    for label, class_name in enumerate(CLASSES):
        files = sorted((DATA_ROOT / class_name).glob("*.jpg"))[:PER_CLASS]
        if len(files) < PER_CLASS:
            raise RuntimeError(f"{class_name} has only {len(files)} images")
        paths.extend([str(path) for path in files])
        labels.extend([label] * PER_CLASS)

    paths = np.asarray(paths)
    labels = np.asarray(labels)
    train_paths, test_paths, train_labels, test_labels = train_test_split(paths, labels, test_size=0.15, stratify=labels, random_state=SEED)
    train_paths, val_paths, train_labels, val_labels = train_test_split(train_paths, train_labels, test_size=0.1765, stratify=train_labels, random_state=SEED)
    train = make_dataset(train_paths, train_labels, training=True)
    validation = make_dataset(val_paths, val_labels)
    test = make_dataset(test_paths, test_labels)

    augmentation = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(0.08), tf.keras.layers.RandomZoom(0.1)])
    model = tf.keras.Sequential([augmentation, tf.keras.layers.Conv2D(32, 3, activation="relu", input_shape=(*IMAGE_SIZE, 3)), tf.keras.layers.MaxPooling2D(), tf.keras.layers.Conv2D(64, 3, activation="relu"), tf.keras.layers.MaxPooling2D(), tf.keras.layers.Conv2D(128, 3, activation="relu"), tf.keras.layers.GlobalAveragePooling2D(), tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(len(CLASSES), activation="softmax")])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)]
    callbacks.append(tf.keras.callbacks.CSVLogger(ROOT / "reports" / "training_history.csv"))
    history = model.fit(train, validation_data=validation, epochs=15, callbacks=callbacks)
    loss, accuracy = model.evaluate(test)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
