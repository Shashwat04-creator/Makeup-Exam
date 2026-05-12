"""
=============================================================================
  Flask Web Application - Toxic Comment Detector
  Loads the pre-trained LSTM model and serves a modern web interface
=============================================================================
"""
import sys, io, os, json, re, pickle
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from flask import Flask, render_template, request, jsonify
import numpy as np

import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# ── Load Model, Tokenizer, Config ─────────────────────────────
print("Loading model...")
model = load_model('toxic_model.keras')
print("[OK] Model loaded")

with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)
print("[OK] Tokenizer loaded")

with open('model_config.json', 'r') as f:
    config = json.load(f)
MAX_LEN = config['max_len']

report_data = {}
if os.path.exists('model_report.json'):
    with open('model_report.json', 'r') as f:
        report_data = json.load(f)

# ── NLP Preprocessing (must match training) ────────────────────
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """Same preprocessing as training - NO stopword removal"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return ' '.join(tokens)

def preprocess_display(text):
    """Full preprocessing with stopwords for display purposes"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return ' '.join(tokens)

def predict_comment(comment):
    cleaned = preprocess_text(comment)
    display = preprocess_display(comment)
    seq     = tokenizer.texts_to_sequences([cleaned])
    padded  = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    prob    = float(model.predict(padded, verbose=0)[0][0])
    label   = "Toxic" if prob >= 0.5 else "Non-Toxic"
    confidence = prob if label == "Toxic" else (1 - prob)
    return label, confidence, display

# ── Routes ─────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', report=report_data)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    comment = data.get('comment', '').strip()
    if not comment:
        return jsonify({'error': 'No comment provided'}), 400
    label, confidence, cleaned = predict_comment(comment)
    return jsonify({
        'label': label,
        'confidence': round(confidence * 100, 2),
        'cleaned': cleaned,
        'original': comment
    })

@app.route('/report')
def report():
    return jsonify(report_data)

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  Toxic Comment Detector - Web App")
    print("  Open: http://127.0.0.1:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, port=5000)
