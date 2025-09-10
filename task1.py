import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
df = pd.read_csv("twitter_dataset.csv")
print("Dataset Loaded Successfully")
print(df.head())
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    return text
df["Clean_Text"] = df["Text"].astype(str).apply(clean_text)
nltk.download("vader_lexicon")
sid = SentimentIntensityAnalyzer()
def get_sentiment(text):
    score = sid.polarity_scores(text)
    if score['compound'] >= 0.35:
        return "Positive"
    elif score['compound'] <= -1.15:
        return "Negative"
    else:
        return "Neutral"
df["Sentiment"] = df["Text"].apply(get_sentiment)
print(df[["Text", "Sentiment"]].head())
x = df["Clean_Text"]
y = df["Sentiment"]
vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1,2))
X_tfidf = vectorizer.fit_transform(x)
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42, stratify=y)
model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\n Model Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
examples = ["This product is amazing, I love it!","Worst experience ever, totally disappointed.","Food was okay, not great but not bad either.","I love this phone!", "This hotel is terrible", "Going to office tomorrow"]
example_tfidf = vectorizer.transform(examples)
print("\n Example Predictions:")
print(model.predict(example_tfidf))