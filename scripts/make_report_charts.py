"""Create editable-report PNGs from the saved evaluation artifacts."""
from pathlib import Path
import csv
import json
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]

matrix = np.loadtxt(REPORTS / "confusion_matrix.csv", delimiter=",")
fig, ax = plt.subplots(figsize=(7, 6))
image = ax.imshow(matrix, cmap="Greens")
ax.set(xticks=range(5), yticks=range(5), xticklabels=CLASSES, yticklabels=CLASSES, xlabel="Predicted label", ylabel="True label", title="RiceLens confusion matrix")
for row in range(5):
    for col in range(5):
        ax.text(col, row, int(matrix[row, col]), ha="center", va="center")
fig.colorbar(image, ax=ax)
fig.tight_layout()
fig.savefig(REPORTS / "confusion_matrix.png", dpi=160)
plt.close(fig)

history_path = REPORTS / "training_history.csv"
if history_path.exists():
    with history_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) + 1 for row in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [float(row["accuracy"]) for row in rows], label="Training accuracy")
    ax.plot(epochs, [float(row["val_accuracy"]) for row in rows], label="Validation accuracy")
    ax.set(xlabel="Epoch", ylabel="Accuracy", title="RiceLens training history")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "training_history.png", dpi=160)
    plt.close(fig)
