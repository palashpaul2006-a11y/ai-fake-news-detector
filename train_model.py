import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


print("Loading dataset...")

# Load dataset
data = pd.read_csv("dataset.csv")

# Remove empty rows
data = data.dropna(subset=["text", "label"])

# Convert labels to numbers
# TRUE = 1
# FAKE = 0
data["label"] = data["label"].map({
    "TRUE": 1,
    "FAKE": 0
})

# Remove any rows with invalid labels
data = data.dropna(subset=["label"])

data["label"] = data["label"].astype(int)

X = data["text"]
y = data["label"]

print("Dataset loaded!")
print("Total statements:", len(data))
print("TRUE statements:", (y == 1).sum())
print("FAKE statements:", (y == 0).sum())


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining AI model...")

# TF-IDF + Logistic Regression
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])

# Train
model.fit(X_train, y_train)


# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n==============================")
print("MODEL RESULTS")
print("==============================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["FAKE", "TRUE"]
    )
)


# Save model
with open("fake_news_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\n==============================")
print("MODEL SAVED SUCCESSFULLY")
print("==============================")
print("File: fake_news_model.pkl")