from flask import Flask, render_template, request
import joblib
from preprocessing import clean_text

app = Flask(__name__)
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        news = request.form['news']
        clean = clean_text(news)
        vec = vectorizer.transform([clean])
        result = model.predict(vec)[0]
        prediction = result
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
