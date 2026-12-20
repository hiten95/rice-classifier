# RiceLens: Rice Variety Classifier

## Slide 1: Project
RiceLens classifies images into five rice varieties with a CNN and Flask web interface.

## Slide 2: Data
5,000 balanced images: 1,000 each from Arborio, Basmati, Ipsala, Jasmine, and Karacadag.

## Slide 3: Model
Images use 128×128 input, augmentation, and early stopping. The model is `models/CNN_model.keras`.

## Slide 4: Results
The current test accuracy is 98.53%. Evaluation artifacts include a confusion matrix and classification report.

## Slide 5: Product
The Flask app accepts images, returns variety and confidence, stores recent predictions, and exposes `/health` and `/api/predict`.

## Slide 6: Deployment
Render can run the app with `gunicorn app:app`. Add monitoring and external test images next.
