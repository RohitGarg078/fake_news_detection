import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("news_dataset_small.csv")

# Combine columns
if 'title' in df.columns and 'text' in df.columns:
    df['title'] = df['title'].astype(str)
    df['text'] = df['text'].astype(str)
    df['combined_text'] = df['title'] + " " + df['text']
    text_col = 'combined_text'
elif 'text' in df.columns:
    text_col = 'text'
else:
    raise ValueError("Dataset must contain either 'text' or both 'title' and 'text' columns.")

# Pick label column
if 'label' in df.columns:
    label_col = 'label'
elif 'class' in df.columns:
    label_col = 'class'
else:
    raise ValueError("Dataset must contain a 'label' or 'class' column.")

# Clean data
df = df[[text_col, label_col]].rename(columns={text_col: 'text', label_col: 'label'})
df = df.dropna().drop_duplicates()
df['label'] = df['label'].astype(str).str.strip().str.upper()
df['label'] = df['label'].replace({'0': 'FAKE', '1': 'REAL', 'FALSE': 'FAKE', 'TRUE': 'REAL', 'FAKE': 'FAKE', 'REAL': 'REAL'})
df = df[df['label'].isin(['FAKE', 'REAL'])]
if df.empty:
    raise ValueError("No valid rows left after cleaning. Check your dataset labels.")

# Save cleaned version (for app use)
df.to_csv("cleaned_news.csv", index=False)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# Vectorize
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Evaluate and save
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2%}")

joblib.dump(model, "lr_model.jb")
joblib.dump(vectorizer, "vectorizer.jb")
print("Model and vectorizer saved successfully.")
