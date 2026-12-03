
import pandas as pd

# Load dataset
df = pd.read_csv("Phishing_Email.csv")

# Display first 5 rows
print(df.head())

# Display the number of rows and columns
print("Dataset shape:", df.shape)

# Display the column names
print("Columns:", df.columns.tolist())

# Check how many emails belong to each category
print("\nEmail categories:")
print(df["Email Type"].value_counts())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Remove unnecessary column
df = df.drop(columns=["Unnamed: 0"])

# Remove emails with missing text
df = df.dropna(subset=["Email Text"])

# Check the dataset
print("\nCleaned dataset shape:", df.shape)
print("Remaining missing values:")
print(df.isnull().sum())
