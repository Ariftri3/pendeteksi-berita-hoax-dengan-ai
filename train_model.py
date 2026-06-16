import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
import joblib

detik = pd.read_csv("dataset/detik.csv")
detik.columns = detik.columns.str.strip()  

hoax = pd.read_csv("dataset/turnbackhoax.csv")
hoax.columns = hoax.columns.str.strip()

detik['content'] = detik['judul'] + " " + detik['isi']
detik = detik[['content', 'kategori']]
detik = detik.rename(columns={'kategori': 'label'})

hoax['content'] = hoax['judul'] + " " + hoax['isi']
hoax = hoax[['content', 'kategori']]
hoax = hoax.rename(columns={'kategori': 'label'})

# Gabungkan kedua dataset
data = pd.concat([detik, hoax])

# Split data
X = data['content']
y = data['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF untuk Bahasa Indonesia
vectorizer = TfidfVectorizer(stop_words='indonesian')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Naive Bayes
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Evaluasi
y_pred = model.predict(X_test_vec)
print(classification_report(y_test, y_pred))

# Simpan model dan vectorizer
joblib.dump(model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("Model berhasil disimpan sebagai 'model.pkl' dan 'vectorizer.pkl'")
