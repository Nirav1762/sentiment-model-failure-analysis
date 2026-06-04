import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

imdbData = pd.read_csv("data/IMDB Dataset.csv")
imdbReview_train, imdbReview_test, imdbSentiment_train, imdbSentiment_test = train_test_split(imdbData["review"], imdbData["sentiment"], test_size=0.2, random_state=42, stratify=imdbData["sentiment"])

#Takes 20,000 most relevant words with max limit of 2 words together and removes commonly occuring english words
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    stop_words="english"
)


tfidf_imdbReview_train = vectorizer.fit_transform(imdbReview_train) #Learns and assigns weights based on assigning value to how many times a word appears in a distince review and multiplying it by how rare it is throughout all reviews and then transforms each text review in a vector substituted with the learned weights 
tfidf_imdbReview_test = vectorizer.transform(imdbReview_test) #Uses weights learned for words from above fit_transform and transforms each text in test reviews into a vector with above learned weights

logisticModel = LogisticRegression(
    max_iter=1000,
    random_state=42
)


logisticModel.fit(tfidf_imdbReview_train, imdbSentiment_train) 
predictions = logisticModel.predict(tfidf_imdbReview_test) 

print("Accuracy: ", accuracy_score(imdbSentiment_test, predictions)) 
print(classification_report(imdbSentiment_test, predictions)) #A report with precision, recall, f1-score and support
