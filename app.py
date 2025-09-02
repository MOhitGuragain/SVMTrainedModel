from flask import Flask, request, jsonify
import joblib

# Load model and vectorizer
model = joblib.load("svm_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if "review" not in data:
        return jsonify({"error": "Please provide a 'review' field"}), 400
    
    review = data["review"]
    review_vec = vectorizer.transform([review])
    prediction = model.predict(review_vec)[0]
    sentiment = "Positive" if prediction == 1 else "Negative"
    
    return jsonify({"review": review, "sentiment": sentiment})

if __name__ == "__main__":
    app.run(debug=True)
