import pandas as pd
import joblib
from sklearn.metrics import classification_report

twitterData = pd.read_csv("data/Twitter Data.csv")
positiveSentiment = twitterData[twitterData["sentiment"] == "positive"][:5000]
negativeSentiment = twitterData[twitterData["sentiment"] == "negative"][:5000]

twitterData = pd.concat([positiveSentiment, negativeSentiment])

logisticModel = joblib.load("models/baseline_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

twitterReviews = twitterData["review"]

tfidf_twitterReviews = vectorizer.transform(twitterReviews.values)
predictions = logisticModel.predict(tfidf_twitterReviews)


fullCrossDomainReport = classification_report(twitterData["sentiment"], predictions)
print("Full Cross Domain Report: \n")
print(fullCrossDomainReport)

