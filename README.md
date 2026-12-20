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
