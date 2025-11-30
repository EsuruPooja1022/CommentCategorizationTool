import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle
from utils import preprocess_text

MODEL_FILE = "logreg_model.pkl"
VECTORIZER_FILE = "tfidf_vectorizer.pkl"

df = pd.read_csv("dataset.csv")
df['cleaned_comment'] = df['comment'].apply(preprocess_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['cleaned_comment'])
y = df['category']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

pickle.dump(model, open(MODEL_FILE, "wb"))
pickle.dump(vectorizer, open(VECTORIZER_FILE, "wb"))

def load_model():
    model = pickle.load(open(MODEL_FILE, "rb"))
    vectorizer = pickle.load(open(VECTORIZER_FILE, "rb"))
    return model, vectorizer

def predict_category(comment, model, vectorizer):
    comment_clean = preprocess_text(comment)
    X = vectorizer.transform([comment_clean])
    return model.predict(X)[0]