from flask import Flask, request, render_template
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from collections import Counter
import re

app = Flask(__name__)
data = pd.read_csv('./data.csv')

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(data['email'])

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(data['status'])

model = SVC(kernel='linear')
model.fit(X, y)

def print_top_spam_words(df, top_n=25):
    spam_emails = df[df["status"] == "spam"]["email"]
    all_text = " ".join(spam_emails).lower()
    all_text = re.sub(r"[^a-zA-Z\s]", "", all_text)

    words = all_text.split()
    counter = Counter(words)
    stopwords = set(vectorizer.get_stop_words())
    filtered = {word: count for word, count in counter.items() if word not in stopwords}
    top_words = Counter(filtered).most_common(top_n)

    print("\nTop {} Spam Words:".format(top_n))
    print("{:<20} {}".format("Word", "Count"))
    print("-" * 30)
    for word, count in top_words:
        print("{:<20} {}".format(word, count))

print_top_spam_words(data)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    email_text = ""
    if request.method == 'POST':
        email_text = request.form['email_text']
        email_vector = vectorizer.transform([email_text])
        pred = model.predict(email_vector)
        prediction = label_encoder.inverse_transform(pred)[0]
    return render_template('index.html', prediction=prediction, email_text=email_text)

if __name__ == '__main__':
    app.run(debug=True)
