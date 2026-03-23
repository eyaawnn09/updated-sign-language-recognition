import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf

# =========================
# SETTINGS
# =========================
DATA_PATH = "MP_Data/dynamic"
sequence_length = 30
dynamic_actions = np.array(['hello', 'thankyou'])

# =========================
# LOAD DATA
# =========================
X, y = [], []

print("🚀 Loading dynamic sequence data...")

for idx, action in enumerate(dynamic_actions):
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        continue

    sequences = sorted([s for s in os.listdir(action_path) if s.isdigit()])
    for sequence in sequences:
        sequence_path = os.path.join(action_path, sequence)
        if not os.path.isdir(sequence_path): continue

        frame_files = sorted([f for f in os.listdir(sequence_path) if f.endswith('.npy')])
        if len(frame_files) != sequence_length: continue 

        keypoints_seq = [np.load(os.path.join(sequence_path, f)) for f in frame_files]
        X.append(np.array(keypoints_seq))
        y.append(idx)

X = np.array(X)
y_raw = np.array(y) # Keep for split/metrics
y_categorical = tf.keras.utils.to_categorical(y_raw, num_classes=len(dynamic_actions))

# Split data to have a "Test Set" for the Confusion Matrix
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.1, stratify=y_raw, random_state=42
)

# =========================
# BUILD LSTM MODEL
# =========================
model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 258)),
    tf.keras.layers.Dropout(0.2), # Added dropout to prevent overfitting
    tf.keras.layers.LSTM(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(len(dynamic_actions), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("🔥 Training dynamic model...")
model.fit(X_train, y_train, epochs=120, validation_data=(X_test, y_test), verbose=1)

# =========================
# GENERATE CONFUSION MATRIX
# =========================
print("\n🎯 GENERATING EVALUATION TABLES...")
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

# Text Report
print("\n📊 CLASSIFICATION REPORT:")
print(classification_report(y_true_classes, y_pred_classes, target_names=dynamic_actions))

# Visual Heatmap
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_true_classes, y_pred_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=dynamic_actions, 
            yticklabels=dynamic_actions)
plt.title('Confusion Matrix: Dynamic Gestures')
plt.ylabel('Actual Sign')
plt.xlabel('AI Prediction')
plt.show()

model.save("dynamic_model.h5")
print("💾 Dynamic model saved.")