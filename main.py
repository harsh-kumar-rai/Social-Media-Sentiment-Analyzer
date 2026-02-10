import os
import sys
import time
import pandas as pd

from src.data_loader import load_twitter_data, split_data
from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.model import SentimentModel
from src.predictor import SentimentPredictor


TRAIN_PATH = "data/twitter_training.csv"
VALID_PATH = "data/twitter_validation.csv"
MODEL_DIR = "models"
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)


def run():
    start = time.time()

    print("\n" + "=" * 50)
    print("  SENTIMENT ANALYSIS PIPELINE")
    print("=" * 50 + "\n")

    print("Step 1: Loading training data")
    print("-" * 35)
    train_df = load_twitter_data(TRAIN_PATH)

    print("Step 2: Loading validation data")
    print("-" * 35)
    valid_df = load_twitter_data(VALID_PATH)

    X_train_raw = train_df["text"]
    y_train = train_df["sentiment"]
    X_valid_raw = valid_df["text"]
    y_valid = valid_df["sentiment"]

    print(f"Training:   {len(X_train_raw)} samples")
    print(f"Validation: {len(X_valid_raw)} samples\n")

    print("Step 3: Preprocessing")
    print("-" * 35)
    preprocessor = TextPreprocessor()
    X_train_clean = preprocessor.transform(X_train_raw)
    X_valid_clean = preprocessor.transform(X_valid_raw)

    print("Step 4: Feature extraction")
    print("-" * 35)
    extractor = FeatureExtractor(max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE)
    X_train_feat = extractor.fit_transform(X_train_clean)
    X_valid_feat = extractor.transform(X_valid_clean)

    print("Step 5: Training")
    print("-" * 35)
    model = SentimentModel()
    model.train(X_train_feat, y_train)

    print("Step 6: Evaluation on validation set")
    print("-" * 35)
    model.evaluate(X_valid_feat, y_valid)

    print("Step 7: Saving model")
    print("-" * 35)
    model.save(os.path.join(MODEL_DIR, "sentiment_model.joblib"))
    extractor.save(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))

    print("\nStep 8: Quick test")
    print("-" * 35)
    predictor = SentimentPredictor()
    predictor.load(MODEL_DIR)

    samples = [
        "I love this product, it works perfectly!",
        "Worst experience ever, totally disappointed.",
        "The update is scheduled for next week.",
        "Not happy with the service at all.",
        "Best day of my life, feeling amazing!",
    ]

    for text in samples:
        result = predictor.predict(text)
        print(f"  \"{text}\"")
        print(f"   → {result['sentiment']} ({result['confidence']:.1%})\n")

    elapsed = time.time() - start
    print("=" * 50)
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Model saved to {MODEL_DIR}/")
    print(f"  Run: streamlit run app.py")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    run()
