from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")

print("FEATURES (first 5 rows):")
print(X.head())

print("\nTARGET COUNTS:")
print(y.value_counts())

import matplotlib.pyplot as plt
import seaborn as sns

# combine features + target into one DataFrame
df = X.copy()
df["species"] = y

# scatter plot: petal length vs petal width
sns.scatterplot(
    data=df,
    x="petal length (cm)",
    y="petal width (cm)",
    hue="species"
)

plt.title("Petal Length vs Width")
plt.show()
sns.pairplot(df, hue="species")
plt.show()

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTrain/Test sizes:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

print("\nClass distribution in TRAIN:")
print(y_train.value_counts())

print("\nClass distribution in TEST:")
print(y_test.value_counts())

from sklearn.linear_model import LogisticRegression

# create model
model = LogisticRegression(max_iter=200)

# train model
model.fit(X_train, y_train)

print("\nModel trained successfully.")

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# predict on test set
y_pred = model.predict(X_test)

print("\nACCURACY:")
print(accuracy_score(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

