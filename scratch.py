import csv
import re
import random
from collections import Counter
import math

# ---------------- PREPROCESSING ---------------- #
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)  # keep only letters
    return text.split()

# ---------------- LOAD DATA ---------------- #
def load_dataset(filepath):
    reviews, labels = [], []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rating = float(row["rating"])
            if rating == 3:  # skip neutral
                continue
            label = 1 if rating > 3 else 0
            reviews.append(clean_text(row["review_text"]))
            labels.append(label)
    return reviews, labels

# ---------------- FEATURE EXTRACTION ---------------- #
def build_vocabulary(reviews, vocab_size=2000):
    all_words = []
    for review in reviews:
        all_words.extend(review)
    most_common = Counter(all_words).most_common(vocab_size)
    vocab = {word: i for i, (word, _) in enumerate(most_common)}
    return vocab

def vectorize(review, vocab):
    vec = [0] * len(vocab)
    for word in review:
        if word in vocab:
            vec[vocab[word]] += 1
    return vec

# ---------------- SIMPLE LINEAR SVM (Scratch) ---------------- #
class SimpleSVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        n_samples, n_features = len(X), len(X[0])
        self.w = [0.0] * n_features
        self.b = 0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y[idx] * (self._dot(x_i, self.w) - self.b) >= 1
                if condition:
                    # w ← w - lr * (2λw)
                    self.w = [w_i - self.lr * (2 * self.lambda_param * w_i) for w_i in self.w]
                else:
                    # w ← w - lr * (2λw - y_i * x_i)
                    self.w = [
                        w_i - self.lr * (2 * self.lambda_param * w_i - y[idx] * x_i_j)
                        for w_i, x_i_j in zip(self.w, x_i)
                    ]
                    self.b -= self.lr * y[idx]

    def predict(self, X):
        return [1 if self._dot(x_i, self.w) - self.b >= 0 else -1 for x_i in X]

    def _dot(self, v1, v2):
        return sum(a*b for a, b in zip(v1, v2))

# ---------------- METRICS ---------------- #
def confusion_matrix(y_true, y_pred):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == -1 and yp == -1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == -1 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == -1)
    return tp, tn, fp, fn

def classification_report(y_true, y_pred):
    tp, tn, fp, fn = confusion_matrix(y_true, y_pred)
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
    return accuracy, precision, recall, f1, (tp, tn, fp, fn)

# ---------------- MAIN ---------------- #
if __name__ == "__main__":
    reviews, labels = load_dataset("all_restaurant_reviews.csv")

    # convert labels to +1 (pos), -1 (neg) for SVM
    labels = [1 if l == 1 else -1 for l in labels]

    # build vocabulary
    vocab = build_vocabulary(reviews, vocab_size=2000)

    # vectorize reviews
    X = [vectorize(r, vocab) for r in reviews]
    y = labels

    # train/test split (80/20)
    combined = list(zip(X, y))
    random.shuffle(combined)
    split = int(0.8 * len(combined))
    train, test = combined[:split], combined[split:]
    X_train, y_train = zip(*train)
    X_test, y_test = zip(*test)

    # train SVM
    model = SimpleSVM(learning_rate=0.001, lambda_param=0.01, n_iters=500)
    model.fit(list(X_train), list(y_train))

    # predict
    y_pred = model.predict(list(X_test))

    # evaluate
    acc, prec, rec, f1, (tp, tn, fp, fn) = classification_report(y_test, y_pred)

    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1-score:", f1)
    print("Confusion Matrix: TP={}, TN={}, FP={}, FN={}".format(tp, tn, fp, fn))
