import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from collections import Counter

# SETTINGS
DATA_PATH = "MP_Data/static"
static_actions = np.array(['A','B','C','D','E','F','G','H', 'I','iloveyou'])

# LOAD DATA WITH AUGMENTATION
X, y = [], []

print("🚀 Loading static data with augmentation...")

for idx, action in enumerate(static_actions):
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        print(f"⚠️ Warning: {action_path} not found")
        continue

    sequences = os.listdir(action_path)
    print(f"Processing '{action}' ({len(sequences)} sequences)")

    for sequence in sequences:
        sequence_path = os.path.join(action_path, sequence)
        if not os.path.isdir(sequence_path): continue

        frame_files = sorted([f for f in os.listdir(sequence_path) if f.endswith(".npy")])
        if not frame_files: continue

        # Load middle frame
        keypoints = np.load(os.path.join(sequence_path, frame_files[len(frame_files)//2]))

        # --- Augmentation ---
        X.append(keypoints) # Original
        y.append(idx)

        mirrored = keypoints.copy()
        mirrored[0::3] *= -1 # Flip X
        X.append(mirrored)
        y.append(idx)

        noise = np.random.normal(0, 0.005, keypoints.shape)
        X.append(keypoints + noise)
        y.append(idx)

X = np.array(X)
y_categorical = tf.keras.utils.to_categorical(y, num_classes=len(static_actions))

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, shuffle=True, stratify=y, random_state=42
)

# BUILD MODEL
model = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='relu', input_shape=(258,)),
    tf.keras.layers.BatchNormalization(), 
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(len(static_actions), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# TRAIN MODEL
print("🔥 Training static model...")
history = model.fit(X_train, y_train, epochs=150, validation_data=(X_test, y_test), verbose=1)

# --- 1. GENERATE TRAINING TABLE ---
print("\n📊 TRAINING LOG SUMMARY:")
history_df = pd.DataFrame(history.history)
print(history_df.iloc[::20, :].to_string()) # Print every 20th epoch

# --- 2. GENERATE CONFUSION MATRIX & REPORT ---
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

print("\n🎯 CLASSIFICATION REPORT:")
print(classification_report(y_true_classes, y_pred_classes, target_names=static_actions))

# Plot Heatmap
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_true_classes, y_pred_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=static_actions, yticklabels=static_actions)
plt.title('Confusion Matrix: Predicted vs Actual')
plt.ylabel('Actual Sign')
plt.xlabel('AI Prediction')
plt.show()

# SAVE MODEL
model.save("static_model.h5")
print("💾 Model saved as static_model.h5")