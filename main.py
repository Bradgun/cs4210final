import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB
import joblib




# Load dataset
df = pd.read_csv("Phishing_Email.csv")

# Display first 5 rows
print(df.head())

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

print("\nEmail categories:")
print(df["Email Type"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

# Remove unnecessary column and remove emails with missing texts
df = df.drop(columns=["Unnamed: 0"])
df = df.dropna(subset=["Email Text"])

print("\nDuplicate emails:", df.duplicated(subset=["Email Text"]).sum())

#Check for conflicting labels (emails with both "safe" and "phishing")
conflicting = df.groupby("Email Text")["Email Type"].nunique()
print("Emails with conflicting labels:", (conflicting > 1).sum())
conflicting_emails = conflicting[conflicting > 1].index
df = df[~df["Email Text"].isin(conflicting_emails)]
df = df.drop_duplicates(subset=["Email Text"])
print ("Dataset after removing duplicates and conflicting labels:", df.shape)


# Check the dataset
print("\nCleaned dataset shape:", df.shape)
print("Remaining missing values:")
print(df.isnull().sum())

# Separate email text and labels
X = df["Email Text"]
y = df["Email Type"]

# Split the data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTraining emails:", len(X_train))
print("Testing emails:", len(X_test))

# Convert email text into numerical features
vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTraining TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)

# Train Logistic Regression model
lr_model = LogisticRegression(max_iter=1000, solver="liblinear")
lr_model.fit(X_train_tfidf, y_train)
lr_predictions = lr_model.predict(X_test_tfidf)

print("\nLogistic Regression predictions:")
print(lr_predictions[:5])

# Check the accuracy of the model
accuracy = accuracy_score(y_test, lr_predictions)

print("\nLogistic Regression accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, lr_predictions))

# Naive Bayes model
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

nb_predictions = nb_model.predict(X_test_tfidf)

print("\nNaive Bayes predictions:")
print(nb_predictions[:5])

nb_accuracy = accuracy_score(y_test, nb_predictions)

print("\nNaive Bayes accuracy:", round(nb_accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, nb_predictions))

print("\nModel Comparison:")
print("Logistic Regression:", round(accuracy * 100, 2), "%")
print("Naive Bayes:", round(nb_accuracy * 100, 2), "%")

if accuracy > nb_accuracy:
    print("Logistic Regression performed better.")
elif nb_accuracy > accuracy:
    print("Naive Bayes performed better.")
else:
    print("Both models had the same accuracy.")

joblib.dump(lr_model, "email_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel and vectorizer saved.")
