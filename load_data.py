import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
data = pd.read_csv("spam.csv", encoding="latin-1")
data = data.iloc[:, :2]
data.columns = ["label", "message"]
data["label"] = data["label"].map({"ham": 0, "spam": 1})
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(data["message"])

y = data["label"]

print("Text converted to numbers successfully!")
print("Shape of X:", X.shape)
