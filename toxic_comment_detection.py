"""
=============================================================================
  Toxic Comment Detection using NLP and LSTM
  - Dataset Creation & Loading
  - NLP Preprocessing
  - LSTM Model Development
  - Toxic Comment Prediction
  - Visualization & Evaluation
=============================================================================
"""

# -- Imports ----------------------------------------------------------------
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
warnings.filterwarnings('ignore')

# NLP
import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Deep Learning
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# Evaluation
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# WordCloud
from wordcloud import WordCloud
from collections import Counter

print("=" * 65)
print("   TOXIC COMMENT DETECTION USING NLP AND LSTM")
print("=" * 65)

# ==========================================================================
#  TASK 1 : DATASET CREATION & LOADING
# ==========================================================================
print("\n" + "-" * 65)
print("  TASK 1 : Dataset Loading")
print("-" * 65)

df = pd.read_csv('toxic_comments_dataset.csv')

print(f"\n[OK] Dataset loaded successfully!")
print(f"  * Total records      : {len(df)}")
print(f"  * Columns            : {list(df.columns)}")
print(f"\n  Label Distribution:")
label_counts = df['Label'].value_counts()
for label, count in label_counts.items():
    print(f"    - {label:12s} : {count}")

print(f"\n  Sample Data (first 5 rows):")
print(df.head().to_string(index=False))

# ==========================================================================
#  TASK 2 : NLP PREPROCESSING
# ==========================================================================
print("\n" + "-" * 65)
print("  TASK 2 : NLP Preprocessing")
print("-" * 65)

# --- 2a. Encode labels ---
df['Label_Encoded'] = df['Label'].map({'Non-Toxic': 0, 'Toxic': 1})

# --- 2b. Text cleaning function ---
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """
    Applies full NLP preprocessing pipeline:
    1. Lowercasing
    2. Remove special characters / punctuation
    3. Tokenization
    4. Stopword removal
    5. Lemmatization
    """
    # 1. Lowercasing
    text = text.lower()
    # 2. Remove special characters & numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # 3. Tokenization
    tokens = text.split()
    # 4. Stopword removal
    tokens = [word for word in tokens if word not in stop_words]
    # 5. Lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

df['Cleaned_Comment'] = df['Comment'].apply(preprocess_text)

print("\n[OK] Preprocessing complete!")
print(f"\n  Sample Cleaned Comments:")
for i in range(5):
    print(f"    Original : {df['Comment'].iloc[i]}")
    print(f"    Cleaned  : {df['Cleaned_Comment'].iloc[i]}")
    print()

# --- 2c. Tokenization & Sequence conversion ---
MAX_WORDS   = 5000   # Vocabulary size cap
MAX_LEN     = 30     # Max sequence length (shorter for small dataset)

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(df['Cleaned_Comment'])

sequences = tokenizer.texts_to_sequences(df['Cleaned_Comment'])
padded    = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')

vocab_size = len(tokenizer.word_index) + 1   # +1 for padding token

print(f"  Vocabulary size (unique words) : {vocab_size}")
print(f"  Max sequence length (padding)  : {MAX_LEN}")
print(f"  Padded sequences shape         : {padded.shape}")
print(f"\n  Sample sequence (first comment) : {sequences[0]}")
print(f"  Padded version                  : {padded[0]}")

# ==========================================================================
#  TASK 3 : LSTM MODEL DEVELOPMENT
# ==========================================================================
print("\n" + "-" * 65)
print("  TASK 3 : LSTM Model Development")
print("-" * 65)

# --- 3a. Train/test split ---
X = padded
y = df['Label_Encoded'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Training samples : {X_train.shape[0]}")
print(f"  Testing samples  : {X_test.shape[0]}")

# --- 3b. Build LSTM model ---
# Architecture tuned for small dataset: larger embedding, moderate LSTM,
# minimal dropout to allow the model to learn the vocabulary signals.
EMBEDDING_DIM = 128

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
    SpatialDropout1D(0.1),
    LSTM(64, dropout=0.1, recurrent_dropout=0.1),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\n  Model Architecture:")
model.summary()

# --- 3c. Train the model ---
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

print("\n  Training the model ...\n")
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# --- 3d. Evaluate on test set ---
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n  [OK] Test Loss     : {loss:.4f}")
print(f"  [OK] Test Accuracy : {accuracy:.4f}  ({accuracy*100:.2f}%)")

# ==========================================================================
#  TASK 4 : TOXIC COMMENT PREDICTION
# ==========================================================================
print("\n" + "-" * 65)
print("  TASK 4 : Toxic Comment Prediction")
print("-" * 65)

def predict_comment(comment):
    """Predicts whether a comment is Toxic or Non-Toxic."""
    cleaned  = preprocess_text(comment)
    seq      = tokenizer.texts_to_sequences([cleaned])
    padded_s = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    prob     = model.predict(padded_s, verbose=0)[0][0]
    label    = "Toxic" if prob >= 0.5 else "Non-Toxic"
    return label, prob

# Demo predictions
test_comments = [
    "I appreciate your effort.",
    "You are completely useless.",
    "Thank you for your help!",
    "You are the worst person ever.",
    "Great work on this project!",
    "Nobody likes you go away.",
    "I love the way you explained it.",
    "You are so stupid and dumb.",
    "Your presentation was very insightful.",
    "Shut up you are annoying."
]

print("\n  Demo Predictions:")
print("  " + "-" * 60)
for comment in test_comments:
    label, prob = predict_comment(comment)
    icon = "[SAFE]" if label == "Non-Toxic" else "[TOXIC]"
    print(f"  {icon}  \"{comment}\"")
    print(f"         -> {label}  (confidence: {prob:.4f})")
    print()

# ==========================================================================
#  TASK 5 : VISUALIZATION & EVALUATION
# ==========================================================================
print("\n" + "-" * 65)
print("  TASK 5 : Visualization & Evaluation")
print("-" * 65)

# --- 5a. Accuracy & Loss Graphs ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history.history['accuracy'],     label='Train Accuracy', linewidth=2, color='#2196F3')
axes[0].plot(history.history['val_accuracy'],  label='Val Accuracy',   linewidth=2, color='#FF9800', linestyle='--')
axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'],     label='Train Loss', linewidth=2, color='#F44336')
axes[1].plot(history.history['val_loss'],  label='Val Loss',   linewidth=2, color='#4CAF50', linestyle='--')
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('accuracy_loss_graph.png', dpi=150, bbox_inches='tight')
print("  [OK] Accuracy & Loss graphs saved -> accuracy_loss_graph.png")

# --- 5b. Confusion Matrix ---
y_pred_prob = model.predict(X_test, verbose=0)
y_pred = (y_pred_prob >= 0.5).astype(int).flatten()

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-Toxic', 'Toxic'],
            yticklabels=['Non-Toxic', 'Toxic'],
            annot_kws={'size': 16})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
print("  [OK] Confusion Matrix saved -> confusion_matrix.png")

# --- 5c. Classification Report ---
print("\n  Classification Report:")
print("  " + "-" * 55)
report = classification_report(y_test, y_pred, target_names=['Non-Toxic', 'Toxic'])
for line in report.split('\n'):
    print(f"  {line}")

# --- 5d. Toxic Word Frequency ---
toxic_text    = ' '.join(df[df['Label'] == 'Toxic']['Cleaned_Comment'])
nontoxic_text = ' '.join(df[df['Label'] == 'Non-Toxic']['Cleaned_Comment'])

toxic_words = toxic_text.split()
word_freq   = Counter(toxic_words).most_common(20)

words, counts = zip(*word_freq)
plt.figure(figsize=(12, 5))
bars = plt.barh(range(len(words)), counts, color='#E53935', edgecolor='#B71C1C', alpha=0.85)
plt.yticks(range(len(words)), words, fontsize=11)
plt.xlabel('Frequency', fontsize=12)
plt.title('Top 20 Most Frequent Words in Toxic Comments', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('toxic_word_frequency.png', dpi=150, bbox_inches='tight')
print("  [OK] Toxic word frequency chart saved -> toxic_word_frequency.png")

# --- 5e. WordCloud ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Toxic WordCloud
wc_toxic = WordCloud(width=800, height=400, background_color='black',
                     colormap='Reds', max_words=100).generate(toxic_text)
axes[0].imshow(wc_toxic, interpolation='bilinear')
axes[0].set_title('Toxic Comments - WordCloud', fontsize=14, fontweight='bold', color='red')
axes[0].axis('off')

# Non-Toxic WordCloud
wc_nontoxic = WordCloud(width=800, height=400, background_color='white',
                        colormap='Greens', max_words=100).generate(nontoxic_text)
axes[1].imshow(wc_nontoxic, interpolation='bilinear')
axes[1].set_title('Non-Toxic Comments - WordCloud', fontsize=14, fontweight='bold', color='green')
axes[1].axis('off')

plt.tight_layout()
plt.savefig('wordcloud.png', dpi=150, bbox_inches='tight')
print("  [OK] WordCloud saved -> wordcloud.png")

# ==========================================================================
#  INTERACTIVE PREDICTION LOOP
# ==========================================================================
print("\n" + "=" * 65)
print("   INTERACTIVE TOXIC COMMENT DETECTOR")
print("   Type a comment and press Enter. Type 'quit' to exit.")
print("=" * 65)

if sys.stdin.isatty():
    while True:
        user_input = input("\n  Enter comment -> ").strip()
        if user_input.lower() in ('quit', 'exit', 'q'):
            print("\n  Exiting. Goodbye!")
            break
        if not user_input:
            print("  [!] Please enter a valid comment.")
            continue
        label, prob = predict_comment(user_input)
        icon = "[SAFE] Non-Toxic" if label == "Non-Toxic" else "[TOXIC] Toxic"
        confidence = prob if label == "Toxic" else (1 - prob)
        print(f"  Result     : {icon}")
        print(f"  Confidence : {confidence*100:.2f}%")
else:
    print("\n  (Running in non-interactive mode - skipping interactive loop)")
    print("  Run this script directly in your terminal for interactive predictions.")
