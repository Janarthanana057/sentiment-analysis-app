# Sentiment Analysis App

An end-to-end Natural Language Processing (NLP) application that classifies customer and movie reviews as **Positive** or **Negative** using Machine Learning.

The project uses a TF-IDF vectorization pipeline with Logistic Regression and exposes real-time predictions through a FastAPI REST API.

<p align="center">
  <a href="https://janarthanana057.github.io/sentiment-analysis-app/index.html">
    <strong>🚀 Live Demo</strong>
  </a>
</p>

## Key Features

- Positive and negative sentiment classification.
- Text preprocessing and cleaning.
- TF-IDF feature extraction.
- Logistic Regression machine learning model.
- Reusable trained model saved using Joblib.
- FastAPI REST API for real-time predictions.
- Prediction confidence score.
- Interactive API documentation using Swagger UI.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF Vectorization |
| ML Algorithm | Logistic Regression |
| Data Processing | Pandas |
| Model Serialization | Joblib |
| API Server | Uvicorn |
| Frontend | HTML, CSS, JavaScript |

## Project Architecture

```text
User Review
     |
     v
Text Preprocessing
     |
     v
TF-IDF Vectorization
     |
     v
Logistic Regression Model
     |
     v
Sentiment Prediction
     |
     v
Positive / Negative + Confidence
```

## Project Structure

```text
sentiment-analysis-app/
│
├── main.py
├── preprocess.py
├── train_model.py
├── index.html
├── reviews.csv
├── sentiment_pipeline.joblib
├── requirements.txt
├── .gitignore
└── README.md
```

## How It Works

1. **Text Preprocessing:** Cleans review text by converting it to lowercase and removing unnecessary characters.
2. **Feature Extraction:** TF-IDF converts cleaned text into numerical features.
3. **Model Training:** Logistic Regression learns to classify reviews using labeled training data.
4. **Model Persistence:** Joblib saves the trained machine learning pipeline.
5. **Prediction API:** FastAPI loads the trained model and provides real-time sentiment predictions.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Janarthanana057/sentiment-analysis-app.git

cd sentiment-analysis-app
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Train the Machine Learning Model

Run the following command from the project root directory:

```bash
python train_model.py
```

This trains the TF-IDF and Logistic Regression pipeline using `reviews.csv` and saves the trained model as `sentiment_pipeline.joblib`.

## Run the FastAPI Application

```bash
uvicorn main:app --reload --port 8000
```

Open the API documentation:

http://127.0.0.1:8000/docs

## API Documentation

### Health Check

**Endpoint:** `GET /`

### Predict Sentiment

**Endpoint:** `POST /predict`

**Request Body:**

```json
{
  "review": "The product quality is excellent and delivery was fast!"
}
```

**Example Response:**

```json
{
  "review": "The product quality is excellent and delivery was fast!",
  "sentiment": "positive",
  "confidence": 0.847
}
```

*The confidence value represents the model's highest predicted class probability.*

## Future Improvements

- Add batch sentiment prediction.
- Expand the training dataset with real-world reviews.
- Add automated unit and API tests.
- Improve model evaluation using additional metrics.
- Add model performance monitoring.
- Improve frontend user experience.

## Learning Outcomes

- Developed an end-to-end NLP machine learning pipeline.
- Implemented text preprocessing and feature extraction.
- Trained and evaluated a Logistic Regression classifier.
- Integrated a trained ML model with FastAPI.
- Built a REST API for real-time inference.

## Author

**Janarthanan S.**

- GitHub: https://github.com/Janarthanana057
- Portfolio: https://janarthanan-vert.vercel.app/

---

If you find this project useful, feel free to explore the repository and share feedback.
