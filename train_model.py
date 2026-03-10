import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("dataset/spam.csv", sep="\t", header=None)

# Rename columns
data.columns = ["label","message"]

# Convert labels
data["label"] = data["label"].map({"ham":0,"spam":1})

X = data["message"]
y = data["label"]

# Convert text → numbers
vectorizer = TfidfVectorizer()

X_vec = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()

model.fit(X_vec,y)

# Save model
joblib.dump(model,"model.pkl")
joblib.dump(vectorizer,"vectorizer.pkl")

print("Model trained successfully")