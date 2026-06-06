import pandas as pd
import joblib
import random

from sklearn.metrics import classification_report

testImdbData = pd.read_csv("data/Test IMDB Dataset.csv")

logisticModel = joblib.load("models/baseline_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

imdbReviews = testImdbData["review"].values
        
def randomTypos(reviews):
    corruptedReview = []
    random.seed = 42
    for review in reviews:
        words = review.split()
        newSentence = []
        for word in words:
            if random.random() < 0.8:
                newWord = ""
                if len(word) >= 2:
                    randomPosition = random.randint(0, len(word) - 2)
                    letters = list(word)

                    letters[randomPosition], letters[randomPosition + 1] = (letters[randomPosition + 1], letters[randomPosition])
                    word = "".join(letters)                    
                newWord = word
                newSentence.append(newWord)
            else:
                newSentence.append(word)
            
        newReview = " ".join(newSentence)
        corruptedReview.append(newReview)
    
    return corruptedReview
    
corruptedReviews = randomTypos(imdbReviews)

tfidf_corruptedReviews = vectorizer.transform(corruptedReviews)
predictions = logisticModel.predict(tfidf_corruptedReviews)

baselineTestTfidfReviews = vectorizer.transform(testImdbData["review"])
baselinePredictions = logisticModel.predict(baselineTestTfidfReviews)


fullTypoReport = classification_report(testImdbData["sentiment"], predictions)
baselineReport = classification_report(testImdbData["sentiment"], baselinePredictions)

print("Full Typos Report: \n")
print(fullTypoReport)

print("\n")

print("Full Baseline Report: \n")
print(baselineReport)