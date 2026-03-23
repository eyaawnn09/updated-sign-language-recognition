# IMPORT LIBRARIES
import cv2
import numpy as np
import os
import time
import mediapipe as mp

# ----------------------------
# AUTO-RESUME VIDEO COLLECTION
# ----------------------------
def get_completed_sequences(action_path, sequence_length):
    completed = []
    if not os.path.exists(action_path):
        return completed
    for seq in os.listdir(action_path):
        seq_path = os.path.join(action_path, seq)
        if not seq.isdigit():
            continue
        frame_files = [f for f in os.listdir(seq_path) if f.endswith('.npy')]
        if len(frame_files) == sequence_length:
            completed.append(int(seq))
    return completed

def get_next_sequence(action_path, sequence_length):
    completed = get_completed_sequences(action_path, sequence_length)
    return max(completed) + 1 if completed else 0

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

def draw_landmarks(image, results):
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

def extract_keypoints(results):
    pose = np.array(
        [[l.x, l.y, l.z, l.visibility] for l in results.pose_landmarks.landmark]
    ).flatten() if results.pose_landmarks else np.zeros(132)

    lh = np.array(
        [[l.x, l.y, l.z] for l in results.left_hand_landmarks.landmark]
    ).flatten() if results.left_hand_landmarks else np.zeros(63)

    rh = np.array(
        [[l.x, l.y, l.z] for l in results.right_hand_landmarks.landmark]
    ).flatten() if results.right_hand_landmarks else np.zeros(63)

    return np.concatenate([pose, lh, rh])

# ----------------------------
# SETTINGS
# ----------------------------
DATA_PATH = "MP_Data"
sequence_length = 30
no_sequences = 60  # how many sequences per gesture
countdown_time = 3
pause_between_sequences = 2  # seconds

static_actions = np.array(['A','B','C','D','E','F','G','H', 'I','iloveyou'])
dynamic_actions = np.array(['hello','thankyou'])

COLOR_STATIC = (0, 255, 0)
COLOR_DYNAMIC = (255, 0, 0)

# ----------------------------
# CAMERA
# ----------------------------
cap = cv2.VideoCapture(1)
fps_start_time = time.time()
fps = 0

with mp_holistic.Holistic(min_detection_confidence=0.5,
                          min_tracking_confidence=0.5,
                          model_complexity=1) as holistic:
    try:
        for category, actions in [('static', static_actions), ('dynamic', dynamic_actions)]:
            overlay_color = COLOR_STATIC if category == 'static' else COLOR_DYNAMIC

            for action in actions:
                action_path = os.path.join(DATA_PATH, category, action)
                start_sequence = get_next_sequence(action_path, sequence_length)
                if start_sequence >= no_sequences:
                    print(f"Skipping {action} (already completed)")
                    continue

                for sequence in range(start_sequence, no_sequences):
                    sequence_path = os.path.join(action_path, str(sequence))
                    os.makedirs(sequence_path, exist_ok=True)

                    # ----------------------------
                    # COUNTDOWN BEFORE RECORDING
                    # ----------------------------
                    for i in range(countdown_time, 0, -1):
                        ret, frame = cap.read()
                        if not ret:
                            continue
                        frame = cv2.flip(frame, 1)
                        image, results = mediapipe_detection(frame, holistic)
                        draw_landmarks(image, results)

                        overlay = image.copy()
                        cv2.rectangle(overlay, (0,0), (640,60), overlay_color, -1)
                        cv2.addWeighted(overlay, 0.4, image, 0.6, 0, image)
                        cv2.putText(image, f"{action} | Starting in {i}...", (10,40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

                        cv2.imshow("Hand Feed", image)
                        cv2.waitKey(1)

                    print(f"Recording {action} sequence {sequence}!")

                    # ----------------------------
                    # RECORD FRAMES
                    # ----------------------------
                    for frame_num in range(sequence_length):
                        ret, frame = cap.read()
                        if not ret:
                            continue
                        frame = cv2.flip(frame, 1)
                        image, results = mediapipe_detection(frame, holistic)
                        draw_landmarks(image, results)

                        fps_end_time = time.time()
                        time_diff = fps_end_time - fps_start_time
                        fps = 1 / time_diff if time_diff > 0 else 0
                        fps_start_time = fps_end_time

                        overlay = image.copy()
                        cv2.rectangle(overlay, (0,0), (640,60), overlay_color, -1)
                        cv2.addWeighted(overlay, 0.4, image, 0.6, 0, image)
                        cv2.putText(image,
                                    f"Recording {action} | Frame {frame_num+1}/{sequence_length}",
                                    (10,40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
                        cv2.putText(image, f"FPS: {fps:.2f}", (5,70),
                                    cv2.FONT_HERSHEY_PLAIN, 1, (255,255,255), 1)

                        npy_path = os.path.join(sequence_path, f"{frame_num}.npy")
                        if not os.path.exists(npy_path):
                            keypoints = extract_keypoints(results)
                            np.save(npy_path, keypoints)

                        cv2.imshow("Hand Feed", image)
                        if cv2.waitKey(1) & 0xFF == ord('p'):
                            raise KeyboardInterrupt

                    print(f"✅ Finished {action} sequence {sequence}")
                    # ----------------------------
                    # PAUSE BEFORE NEXT SEQUENCE
                    # ----------------------------
                    print(f"Pausing for {pause_between_sequences} seconds...")
                    time.sleep(pause_between_sequences)

    except KeyboardInterrupt:
        print("\nRecording stopped safely.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\n🎉 All done!")