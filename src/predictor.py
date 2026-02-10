import os
from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.model import SentimentModel


class SentimentPredictor:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.extractor = FeatureExtractor()
        self.model = SentimentModel()
        self.is_ready = False

    def load(self, model_dir="models"):
        model_path = os.path.join(model_dir, "sentiment_model.joblib")
        vec_path = os.path.join(model_dir, "tfidf_vectorizer.joblib")

        self.model.load(model_path)
        self.extractor.load(vec_path)
        self.is_ready = True

    def predict(self, text):
        if not self.is_ready:
            raise RuntimeError("Call load() before predicting.")

        cleaned = self.preprocessor.clean(text)
        features = self.extractor.transform([cleaned])
        label = self.model.predict(features)[0]
        probs = self.model.predict_proba(features)[0]

        classes = self.model.model.classes_
        prob_map = {c: round(float(p), 4) for c, p in zip(classes, probs)}

        return {
            "text": text,
            "cleaned_text": cleaned,
            "sentiment": label,
            "confidence": round(float(max(probs)), 4),
            "probabilities": prob_map,
        }

    def predict_batch(self, texts):
        return [self.predict(t) for t in texts]
