# Social Media Sentiment Analyzer

A machine learning project that analyzes the sentiment of social media text and classifies it as **Positive**, **Negative**, or **Neutral**.

Built with Python, Scikit-learn, NLTK, and Streamlit.

![App Screenshot](screenshot.png)

---

## Features

- Text preprocessing pipeline (lowercasing, URL/mention removal, stemming, stopword filtering)
- TF-IDF feature extraction with bigram support
- Logistic Regression classifier trained on ~57,000 tweets
- Interactive web interface for real-time predictions
- Single and batch text analysis
- Confidence scoring for each prediction

---

## Project Structure

```
├── src/
│   ├── data_loader.py        # Dataset loading and splitting
│   ├── preprocessor.py       # Text cleaning and normalization
│   ├── feature_extractor.py  # TF-IDF vectorization
│   ├── model.py              # Model training and evaluation
│   └── predictor.py          # Inference on new text
├── data/                     # Training and validation CSVs (not included)
├── models/                   # Saved model files (generated after training)
├── main.py                   # Training pipeline
├── app.py                    # Streamlit web app
├── requirements.txt
└── README.md
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/harsh-kumar-rai/Social-Media-Sentiment-Analyzer.git
cd Social-Media-Sentiment-Analyzer
```

**2. Create a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate         # Windows
# source venv/bin/activate    # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add the dataset**

Place your Twitter sentiment dataset in the `data/` folder:
- `data/twitter_training.csv`
- `data/twitter_validation.csv`

The expected CSV format is 4 columns (no header): `id, entity, sentiment, text`

You can download a compatible dataset from [Kaggle](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis).

---

## Usage

**Train the model**
```bash
python main.py
```

This runs the full pipeline — loads data, preprocesses text, extracts features, trains the model, evaluates it, and saves the trained model to `models/`.

**Launch the web app**
```bash
python -m streamlit run app.py
```

Opens a browser UI at `http://localhost:8501` where you can type any text and get a sentiment prediction.

---

## How It Works

```
Raw Text → Preprocessing → TF-IDF Vectorization → Logistic Regression → Sentiment Label
```

| Step | Description |
|------|------------|
| Preprocessing | Lowercase, remove URLs/mentions/hashtags, remove stopwords (keeping negation words), apply Porter stemming |
| Feature Extraction | TF-IDF with unigrams and bigrams, top 5000 features, sublinear TF scaling |
| Model | Multinomial Logistic Regression with L2 regularization |
| Evaluation | Accuracy, Precision, Recall, F1 Score, Confusion Matrix |

---

## Results

Trained on ~57,000 tweets, validated on ~827 tweets.

| Metric | Score |
|--------|-------|
| Accuracy | 86% |
| Precision | 86% |
| Recall | 86% |
| F1 Score | 86% |

Sample predictions:

| Input | Prediction | Confidence |
|-------|-----------|-----------|
| "I love this product, it works perfectly!" | Positive | 84% |
| "Worst experience ever, totally disappointed." | Negative | 98% |
| "The update is scheduled for next week." | Neutral | 52% |
| "Not happy with the service at all." | Negative | 75% |
| "Best day of my life, feeling amazing!" | Positive | 96% |

---

## Tech Stack

- **Python** — Core language
- **Pandas / NumPy** — Data handling
- **NLTK** — Text preprocessing (stopwords, stemming)
- **Scikit-learn** — TF-IDF, Logistic Regression, evaluation metrics
- **Streamlit** — Web application
- **Joblib** — Model serialization

---

## License

MIT
