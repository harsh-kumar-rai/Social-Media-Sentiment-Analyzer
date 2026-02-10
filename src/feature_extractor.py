import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer


class FeatureExtractor:
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        self.is_fitted = False

    def fit_transform(self, texts):
        print("Building TF-IDF features...")
        features = self.vectorizer.fit_transform(texts)
        self.is_fitted = True
        print(f"Vocabulary: {len(self.vectorizer.vocabulary_)} terms")
        print(f"Matrix: {features.shape[0]} docs x {features.shape[1]} features\n")
        return features

    def transform(self, texts):
        if not self.is_fitted:
            raise RuntimeError("Vectorizer not fitted yet. Run fit_transform first.")
        return self.vectorizer.transform(texts)

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.vectorizer, filepath)
        print(f"Vectorizer saved → {filepath}")

    def load(self, filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No vectorizer found at {filepath}")
        self.vectorizer = joblib.load(filepath)
        self.is_fitted = True
