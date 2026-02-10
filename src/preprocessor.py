import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)


class TextPreprocessor:
    def __init__(self, use_stopwords=True, use_stemming=True):
        self.use_stopwords = use_stopwords
        self.use_stemming = use_stemming
        self.stemmer = PorterStemmer()

        self.stop_words = set(stopwords.words("english"))
        negation_words = {"not", "no", "nor", "never", "neither", "hardly",
                          "barely", "but", "however", "very", "too"}
        self.stop_words -= negation_words

    def clean(self, text):
        if not isinstance(text, str):
            return ""

        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#", "", text)
        text = re.sub(r"\d+", "", text)
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        text = re.sub(r"\s+", " ", text).strip()

        words = text.split()

        if self.use_stopwords:
            words = [w for w in words if w not in self.stop_words]

        if self.use_stemming:
            words = [self.stemmer.stem(w) for w in words]

        return " ".join(words)

    def transform(self, texts):
        print("Cleaning text data...")
        cleaned = [self.clean(t) for t in texts]
        print(f"Done. Processed {len(cleaned)} entries.\n")
        return cleaned
