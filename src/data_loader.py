import os
import pandas as pd
from sklearn.model_selection import train_test_split


def load_twitter_data(filepath, sample_size=None):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not find dataset at {filepath}")

    df = pd.read_csv(
        filepath,
        header=None,
        names=["id", "entity", "sentiment", "text"],
        encoding="latin-1"
    )

    df = df[["text", "sentiment"]]
    df = df.dropna(subset=["text", "sentiment"])
    df = df[df["sentiment"] != "Irrelevant"]
    df = df.drop_duplicates(subset=["text"])
    df = df.reset_index(drop=True)

    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    print(f"Loaded {len(df)} records")
    print(f"Labels:\n{df['sentiment'].value_counts()}\n")
    return df


def split_data(df, test_size=0.2):
    X = df["text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}\n")
    return X_train, X_test, y_train, y_test
