import pandas as pd

# load dataset
df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# show first rows
print(df.head())

print("\nColumns:")
print(df.columns)

print("\nLabel counts:")
print(df.iloc[:, 0].value_counts())

print("\nDATASET SHAPE:")
print(df.shape)   # rows, columns

print("\nCOLUMN NAMES:")
print(df.columns)

print("\nCLASS DISTRIBUTION:")
print(df["label"].value_counts())
print("\nCLASS PROPORTIONS:")
print(df["label"].value_counts(normalize=True))

print("\nRANDOM SAMPLE MESSAGES:")
print(df.sample(5, random_state=42))

import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)   # keep letters and spaces only
    text = re.sub(r"\s+", " ", text).strip()
    return text

# apply cleaning
df["clean_message"] = df["message"].apply(clean_text)

print("\nCLEANED TEXT SAMPLE:")
print(df[["message", "clean_message"]].head())

from sklearn.feature_extraction.text import TfidfVectorizer

# create vectorizer
vectorizer = TfidfVectorizer(stop_words="english")

# transform text into numeric matrix
X = vectorizer.fit_transform(df["clean_message"])

# labels: ham -> 0, spam -> 1
y = df["label"].map({"ham": 0, "spam": 1})

print("\nTF-IDF matrix shape:")
print(X.shape)

print("\nLabel vector shape:")
print(y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTrain/Test shapes:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

print("\nClass distribution in TRAIN:")
print(y_train.value_counts())

print("\nClass distribution in TEST:")
print(y_test.value_counts())

from sklearn.naive_bayes import MultinomialNB

# create model
model = MultinomialNB()

# train model
model.fit(X_train, y_train)

print("\nNaive Bayes model trained successfully.")

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# predict on test set
y_pred = model.predict(X_test)

print("\nACCURACY:")
print(accuracy_score(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))
