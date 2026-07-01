import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("spam.csv")

# Convert labels
data["Category"] = data["Category"].map({
    "ham": 0,
    "spam": 1
})

# Remove missing values if any
data.dropna(inplace=True)

# Features and Labels
X = data["Message"]
y = data["Category"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Text Vectorization
cv = CountVectorizer()

X_train_count = cv.fit_transform(X_train)
X_test_count = cv.transform(X_test)

# Naive Bayes Model
model = MultinomialNB()
model.fit(X_train_count, y_train)

# Accuracy
y_pred = model.predict(X_test_count)
accuracy = accuracy_score(y_test, y_pred)

# -----------------------------
# Streamlit UI
# -----------------------------

st.title("📧 Spam Detection using Naive Bayes")

st.write("Model Accuracy:", round(accuracy * 100, 2), "%")

message = st.text_area("Enter a Message")

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:

        message_count = cv.transform([message])

        prediction = model.predict(message_count)

        if prediction[0] == 1:
            st.error("🚨 Spam Message")
        else:
            st.success("✅ Not Spam")