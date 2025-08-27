from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load the trained model and vectorizer
model = pickle.load(open('spam_classifier_model.pkl', 'rb'))
vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    features = vectorizer.transform([message])
    prediction = model.predict(features)[0]
    result = 'Ham (Not Spam)' if prediction == 1 else 'Spam'
    return render_template('index.html', prediction=result, user_input=message)

if __name__ == "__main__":
    app.run(debug=True)
