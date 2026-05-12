"""
=============================================================================
  Train and Save the LSTM Model - Target >90% accuracy
  Uses data augmentation + optimized Bidirectional LSTM
=============================================================================
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import pandas as pd
import re, pickle, json, random, warnings
warnings.filterwarnings('ignore')

import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import tensorflow as tf
tf.random.set_seed(42)
np.random.seed(42)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Embedding, LSTM, Dense, Dropout,
                                     Bidirectional, GlobalMaxPooling1D)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

print("=" * 60)
print("  TRAINING TOXIC COMMENT DETECTION MODEL")
print("=" * 60)

# ── Load Dataset ──────────────────────────────────────────────
df = pd.read_csv('toxic_comments_dataset.csv')
print(f"\n[OK] Dataset: {len(df)} records")
print(f"  Toxic    : {(df['Label']=='Toxic').sum()}")
print(f"  Non-Toxic: {(df['Label']=='Non-Toxic').sum()}")

# ── Preprocessing ─────────────────────────────────────────────
df['Label_Encoded'] = df['Label'].map({'Non-Toxic': 0, 'Toxic': 1})
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

def preprocess_display(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return ' '.join(tokens)

df['Cleaned'] = df['Comment'].apply(preprocess_text)
df['Cleaned_Display'] = df['Comment'].apply(preprocess_display)

# ── Data Augmentation (shuffle words to create more samples) ──
def augment_shuffle(text):
    words = text.split()
    if len(words) > 2:
        random.shuffle(words)
    return ' '.join(words)

def augment_drop(text):
    words = text.split()
    if len(words) > 3:
        drop_idx = random.randint(0, len(words)-1)
        words.pop(drop_idx)
    return ' '.join(words)

aug_texts, aug_labels = [], []
for _, row in df.iterrows():
    # Add 2 augmented versions of each sample
    aug_texts.append(augment_shuffle(row['Cleaned']))
    aug_labels.append(row['Label_Encoded'])
    aug_texts.append(augment_drop(row['Cleaned']))
    aug_labels.append(row['Label_Encoded'])

all_texts  = list(df['Cleaned']) + aug_texts
all_labels = list(df['Label_Encoded']) + aug_labels
print(f"[OK] After augmentation: {len(all_texts)} samples")

# ── Tokenize & Pad ────────────────────────────────────────────
MAX_WORDS = 5000
MAX_LEN   = 25

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(all_texts)
sequences = tokenizer.texts_to_sequences(all_texts)
padded    = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')

vocab_size = len(tokenizer.word_index) + 1
print(f"[OK] Vocabulary size: {vocab_size}")

# ── Train/Test Split ──────────────────────────────────────────
X = padded
y = np.array(all_labels)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
print(f"[OK] Train: {len(X_train)}, Test: {len(X_test)}")

# ── Build Model ───────────────────────────────────────────────
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=64, input_length=MAX_LEN),
    Bidirectional(LSTM(48, return_sequences=True)),
    GlobalMaxPooling1D(),
    Dense(48, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.002),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── Train ─────────────────────────────────────────────────────
print("\n[OK] Training started...\n")
history = model.fit(
    X_train, y_train,
    epochs=80,
    batch_size=16,
    validation_split=0.15,
    callbacks=[
        EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-5)
    ],
    verbose=1
)

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n{'='*60}")
print(f"  TEST ACCURACY : {acc*100:.2f}%")
print(f"  TEST LOSS     : {loss:.4f}")
print(f"{'='*60}")

# ── Save ──────────────────────────────────────────────────────
model.save('toxic_model.keras')
with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)
with open('model_config.json', 'w') as f:
    json.dump({'max_len': MAX_LEN, 'max_words': MAX_WORDS, 'vocab_size': vocab_size}, f)
print("[OK] Model, tokenizer, config saved")

# ── Visualizations ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history['accuracy'],    label='Train', lw=2, color='#2196F3')
axes[0].plot(history.history['val_accuracy'], label='Val',  lw=2, color='#FF9800', ls='--')
axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(history.history['loss'],    label='Train', lw=2, color='#F44336')
axes[1].plot(history.history['val_loss'], label='Val',  lw=2, color='#4CAF50', ls='--')
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('static/accuracy_loss.png', dpi=150, bbox_inches='tight')

y_pred = (model.predict(X_test, verbose=0) >= 0.5).astype(int).flatten()
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-Toxic','Toxic'], yticklabels=['Non-Toxic','Toxic'],
            annot_kws={'size':16})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('static/confusion_matrix.png', dpi=150, bbox_inches='tight')

toxic_text = ' '.join(df[df['Label']=='Toxic']['Cleaned_Display'])
nontoxic_text = ' '.join(df[df['Label']=='Non-Toxic']['Cleaned_Display'])
wf = Counter(toxic_text.split()).most_common(20)
w, c = zip(*wf)
plt.figure(figsize=(12, 5))
plt.barh(range(len(w)), c, color='#E53935', edgecolor='#B71C1C', alpha=0.85)
plt.yticks(range(len(w)), w, fontsize=11)
plt.xlabel('Frequency'); plt.title('Top 20 Toxic Words', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis(); plt.tight_layout()
plt.savefig('static/word_frequency.png', dpi=150, bbox_inches='tight')

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
wc1 = WordCloud(width=800, height=400, background_color='black', colormap='Reds', max_words=100).generate(toxic_text)
axes[0].imshow(wc1, interpolation='bilinear'); axes[0].axis('off')
axes[0].set_title('Toxic WordCloud', fontsize=14, fontweight='bold', color='red')
wc2 = WordCloud(width=800, height=400, background_color='white', colormap='Greens', max_words=100).generate(nontoxic_text)
axes[1].imshow(wc2, interpolation='bilinear'); axes[1].axis('off')
axes[1].set_title('Non-Toxic WordCloud', fontsize=14, fontweight='bold', color='green')
plt.tight_layout()
plt.savefig('static/wordcloud.png', dpi=150, bbox_inches='tight')
print("[OK] All visualizations saved")

report = classification_report(y_test, y_pred, target_names=['Non-Toxic','Toxic'], output_dict=True)
report['test_accuracy'] = float(acc)
report['test_loss'] = float(loss)
with open('model_report.json', 'w') as f:
    json.dump(report, f, indent=2)

print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Non-Toxic','Toxic']))
print("=" * 60)
print("  ALL DONE! Now run: python app.py")
print("=" * 60)
