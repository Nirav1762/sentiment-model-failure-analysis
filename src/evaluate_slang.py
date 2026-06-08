import pandas as pd
import joblib
from sklearn.metrics import classification_report

testImdbData = pd.read_csv("data/Test IMDB Dataset.csv")

logisticModel = joblib.load("models/baseline_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

slangDictionary = {
    "great": "fire",
    "excellent": "goated",
    "best": "elite",
    "perfect": "flawless",
    "amazing": "peak",
    "wonderful": "wholesome",
    "loved": "vibed with",
    "hilarious": "deadass funny",
    "brilliant": "bigbrain",
    "favorite": "top tier",
    "enjoyed": "vibed with",
    "fun": "lit",
    "superb": "s-tier",
    "fantastic": "bussin",
    "enjoyable": "vibey",
    "love": "stan",
    "highly": "mad",
    "funniest": "comedy gold",
    "gem": "hidden banger",
    "incredible": "insane",
    "awesome": "sick",
    "powerful": "hard",
    "beautiful": "gorgeous af",
    "strong": "solid af",
    "touching": "hit different",
    "liked": "rocked with",
    "worst": "dogshit",
    "awful": "trash",
    "bad": "ass",
    "waste": "scam",
    "boring": "mid",
    "poor": "weak af",
    "terrible": "cooked",
    "dull": "sleep",
    "poorly": "sloppy",
    "horrible": "atrocious af",
    "disappointment": "letdown fr",
    "fails": "fumbles",
    "disappointing": "underwhelming af",
    "annoying": "irritating af",
    "stupid": "braindead",
    "ridiculous": "clownish",
    "lame": "corny",
    "avoid": "skip this",
    "mess": "dumpster fire",
    "lacks": "missing fr",
    "mediocre": "mid",
    "pointless": "whytho",
    "pathetic": "sad af",
    "laughable": "joke",
    "weak": "soft",
    "cheap": "low effort",
    "crap": "garbage",
    "predictable": "npc",
    "disappointed": "letdown",
    "unfunny": "not funny fr",
    "tedious": "dragging",
}

def slangify(reviews):
    slangifiedReview = []
    for review in reviews:
        sentence = review.split()
        newSentence = []
        for word in sentence:
            word = word.lower()
            if(word in slangDictionary):
                word = slangDictionary[word]
                newSentence.append(word)
            else:
                newSentence.append(word)
        newSentence = " ".join(newSentence)
        slangifiedReview.append(newSentence)
    return slangifiedReview

tfidf_slangifiedReviews = vectorizer.transform(slangify(testImdbData["review"].values))
predictions = logisticModel.predict(tfidf_slangifiedReviews)

baselineTestTfidfReviews = vectorizer.transform(testImdbData["review"])
baselinePredictions = logisticModel.predict(baselineTestTfidfReviews)

fullSlangifiedReport = classification_report(testImdbData["sentiment"], predictions)
baselineReport = classification_report(testImdbData["sentiment"], baselinePredictions)


print("Full Slangified Report: \n")
print(fullSlangifiedReport)

print("\n")

print("Full Baseline Report: \n")
print(baselineReport)

