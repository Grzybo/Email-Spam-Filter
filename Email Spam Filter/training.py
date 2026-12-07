import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report

df = pd.read_csv("spam.csv")
df["y"] = (df["label"] == "spam").astype(int)
x_train, x_test, y_train, y_test = train_test_split(
    df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=42
)

vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", max_features=5000)
transformed_x_train = vectorizer.fit_transform(x_train)
transformed_x_test = vectorizer.transform(x_test)

neural_network = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                               max_iter=200, early_stopping=True, random_state=42)
neural_network.fit(transformed_x_train, y_train)

# training verification
print(classification_report(y_test, neural_network.predict(transformed_x_test)))
joblib.dump((vectorizer, neural_network), "model_email_spam_filter2.pkl")