import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

print("Loading data...")
df = pd.read_csv("news.csv")

print(f"Data shape: {df.shape}")
print(f"Null values: {df.isnull().sum().sum()}")

labels = df.label

print("Splitting data...")
x_train, x_test, y_train, y_test = train_test_split(df["text"], labels, test_size=0.2, random_state=20)

print("Vectorizing text...")
vector = TfidfVectorizer(stop_words='english', max_df=0.7)
tf_train = vector.fit_transform(x_train)
tf_test = vector.transform(x_test)

print("Training model...")
pac = PassiveAggressiveClassifier(max_iter=50)
pac.fit(tf_train, y_train)

print("Evaluating model...")
y_pred = pac.predict(tf_test)
score = accuracy_score(y_test, y_pred)
print(f"Accuracy: {round(score*100, 2)}%")

cm = confusion_matrix(y_test, y_pred, labels=['FAKE', 'REAL'])
print(f"Confusion Matrix:\n{cm}")

print("\nSaving model...")
pickle.dump(pac, open('finalized_model.pkl', 'wb'))

print("Saving vectorizer...")
pickle.dump(vector, open('vectorizer.pkl', 'wb'))

print("\nDone! Model and vectorizer saved successfully.")
