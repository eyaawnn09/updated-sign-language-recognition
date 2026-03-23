import cv2
import numpy as np
import mediapipe as mp
import time
import tensorflow as tf

# ----------------------------
# LOAD MODELS
# ----------------------------
static_model = tf.keras.models.load_model("static_model.h5")
dynamic_model = tf.keras.models.load_model("dynamic_model.h5")

static_actions = np.array(['A','B','C','D','E','F','G','H','I','iloveyou'])
dynamic_actions = np.array(['hello','thankyou'])

# ----------------------------
# MEDIAPIPE SETUP
# ----------------------------
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR), results

def draw_styled_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1), 
                             mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)) 
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(121,22,76), thickness=1, circle_radius=1), 
                             mp_drawing.DrawingSpec(color=(121,44,250), thickness=1, circle_radius=1)) 
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(245,117,66), thickness=1, circle_radius=1), 
                             mp_drawing.DrawingSpec(color=(245,66,230), thickness=1, circle_radius=1)) 

def extract_keypoints(results):
    pose = np.array([[l.x, l.y, l.z, l.visibility] for l in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(132)
    def get_relative_hand(hand_landmarks):
        if not hand_landmarks: return np.zeros(63)
        coords = np.array([[l.x, l.y, l.z] for l in hand_landmarks.landmark])
        return (coords - coords[0]).flatten()
    lh = get_relative_hand(results.left_hand_landmarks)
    rh = get_relative_hand(results.right_hand_landmarks)
    return np.concatenate([pose, lh, rh])

# ----------------------------
# VARIABLES (UPDATED)
# ----------------------------
sequence = []
sentence = []
motion_state = "static"
motion_threshold = 0.015 
threshold_static = 0.85  # Lowered from 0.95 to be less "picky"
threshold_dynamic = 0.90 
prev_frame_time = 0 
last_dynamic_time = 0    
cooldown_duration = 1.2  
predictions_buffer = []  # NEW: To store the last few predictions for stability

cap = cv2.VideoCapture(1) # Change to 0 if camera doesn't open

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        image, results = mediapipe_detection(frame, holistic)
        draw_styled_landmarks(image, results)
        
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]

        predicted_word = "-"
        confidence = 0
        current_time = time.time()

        # 1. MOTION CALCULATION
        fps = 1/(current_time - prev_frame_time) if (current_time - prev_frame_time) > 0 else 0
        prev_frame_time = current_time

        motion = 0
        if len(sequence) >= 2:
            motion = np.mean(np.abs(sequence[-1] - sequence[-2]))
            if motion > motion_threshold:
                motion_state = "dynamic"
                # If we are moving, we reset the "last dynamic movement" clock
                last_dynamic_time = current_time 
            elif (current_time - last_dynamic_time) > cooldown_duration:
                motion_state = "static"

# 2. PREDICTION LOGIC
        new_prediction = None
        is_cooling_down = (current_time - last_dynamic_time) < cooldown_duration

        # CASE A: DYNAMIC (Hello/Thankyou)
        if motion_state == "dynamic" and len(sequence) == 30:
            res = dynamic_model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            if np.max(res) > threshold_dynamic and motion > 0.02:
                new_prediction = dynamic_actions[np.argmax(res)]
                confidence = np.max(res)
                last_dynamic_time = current_time 

        # CASE B: STATIC (A-I, Iloveyou)
        elif motion_state == "static" and not is_cooling_down:
            res = static_model.predict(np.expand_dims(sequence[-1], axis=0), verbose=0)[0]
            if np.max(res) > threshold_static:
                # STABILITY BUFFER LOGIC
                raw_pred = static_actions[np.argmax(res)]
                predictions_buffer.append(raw_pred)
                predictions_buffer = predictions_buffer[-3:] # Keep last 3
                
                # Only "lock in" if 3 frames in a row match
                if len(predictions_buffer) == 3 and len(set(predictions_buffer)) == 1:
                    new_prediction = raw_pred
                    confidence = np.max(res)

        # 3. SENTENCE BAR LOGIC
        if new_prediction and new_prediction != "-":
            # Only add to sentence if it's new OR if we just finished a cooldown
            if not sentence or new_prediction != sentence[-1]:
                # Extra safety: Don't add random letters if we just finished a wave
                if new_prediction in dynamic_actions or not is_cooling_down:
                    sentence.append(new_prediction)
                    predicted_word = new_prediction
        
        sentence = sentence[-5:] 

        # 4. UI DISPLAY
        overlay = image.copy()
        cv2.rectangle(overlay, (0,0), (640, 65), (0, 0, 0), -1)      
        cv2.rectangle(overlay, (0, 415), (640, 480), (0, 0, 0), -1) 
        cv2.addWeighted(overlay, 0.5, image, 0.5, 0, image) 
        
        text_color = (0, 255, 0) if confidence > 0.9 else (0, 255, 255)
        display_text = f'{new_prediction if new_prediction else "-"} ({confidence*100:.0f}%) | {motion_state.upper()}'
        
        cv2.putText(image, display_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2, cv2.LINE_AA)
        cv2.putText(image, f'FPS: {int(fps)}', (540, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(image, ' '.join(sentence), (15, 455), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("FSL Detection", image)
        if cv2.waitKey(10) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()