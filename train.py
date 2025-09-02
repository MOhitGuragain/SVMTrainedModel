import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# ================================
# 1. Load dataset
# ================================
DATA_FILE = "all_restaurant_reviews.csv"
df = pd.read_csv(DATA_FILE)

# Keep only required columns
df = df[["place_name", "rating", "review_text"]].dropna()

# Label sentiment: Positive (1), Negative (-1)
df = df[df["rating"] != 3]  # remove neutral
df["sentiment"] = df["rating"].apply(lambda x: 1 if x > 3 else -1)

print(f"✅ Loaded {len(df)} samples")

# ================================
# 2. Train-test split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    df["review_text"], df["sentiment"],
    test_size=0.2, random_state=42, stratify=df["sentiment"]
)

# ================================
# 3. TF-IDF vectorization
# ================================
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train).toarray()
X_test_vec = vectorizer.transform(X_test).toarray()

y_train = y_train.values
y_test = y_test.values

# ================================
# 4. Custom SVM Implementation
# ================================
class CustomSVM:
    def __init__(self, lr=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        for epoch in range(self.n_iters):
            # Shuffle data for better convergence
            indices = np.random.permutation(n_samples)
            X_shuffled, y_shuffled = X[indices], y[indices]

            for idx, x_i in enumerate(X_shuffled):
                condition = y_shuffled[idx] * (np.dot(x_i, self.w) + self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.lr * (2 * self.lambda_param * self.w - np.dot(x_i, y_shuffled[idx]))
                    self.b -= self.lr * y_shuffled[idx]

    def predict(self, X):
        approx = np.dot(X, self.w) + self.b
        return np.sign(approx)

# ================================
# 5. Train the model
# ================================
svm = CustomSVM(lr=0.01, lambda_param=0.01, n_iters=5000)
svm.fit(X_train_vec, y_train)
print("✅ Training complete")

# ================================
# 6. Predictions
# ================================
y_pred = svm.predict(X_test_vec)

# ================================
# 7. Evaluation
# ================================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label=1)
recall = recall_score(y_test, y_pred, pos_label=1)
f1 = f1_score(y_test, y_pred, pos_label=1)

print("\n✅ Custom SVM Results")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
