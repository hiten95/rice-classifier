# RiceLens — Rice Variety Classifier

An interview-ready computer vision project that classifies rice images into five varieties using a CNN model and a Flask interface.

## Structure

```text
data/                 # Local dataset (ignored by Git)
models/               # Trained model files (ignored by Git)
src/rice_classifier/  # Application and inference code
templates/            # Jinja HTML templates
static/               # CSS assets
tests/                # Automated tests
app.py                # Flask application
pyproject.toml        # Project metadata and dependencies
```

## Setup

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Put the extracted dataset under `data/Rice_Image_Dataset/` and save the trained model to `models/CNN_model.keras`.

## Train on 5,000 images

```powershell
python scripts/train.py
```

The script uses 1,000 balanced images from each variety and splits them into training, validation, and test sets.

## Run

```powershell
python app.py
```

Open `http://127.0.0.1:5000` after the server starts. In VS Code, use Run and Debug → `RiceLens Flask` to start it reliably.

## Test

```powershell
python -m pytest
```

## Results

The model reached 98.53% accuracy on 750 held-out images. The evaluation artifacts include a [confusion matrix](reports/confusion_matrix.csv), a [classification report](reports/classification_report.json), and a [confusion-matrix heatmap](reports/confusion_matrix.png).

![RiceLens confusion matrix](reports/confusion_matrix.png)

## Live demo

Try the deployed app at [ricelens-y54w.onrender.com](https://ricelens-y54w.onrender.com). The UI previews the selected image before upload, shows the predicted variety and confidence, and warns when confidence is low. The model is cached after its first request to reduce repeat prediction latency.

![RiceLens live prediction](reports/arborio-demo.png)

The project uses a confidence threshold as a warning for possible non-rice images. A robust “other” class requires additional labeled non-rice training images and remains a future data-collection task.
