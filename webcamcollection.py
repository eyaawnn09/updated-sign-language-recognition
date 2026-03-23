#Import libraries
import cv2
import numpy as np
import os
from matplotlib import pyplot as plt
import time
import mediapipe as mp

#Landmarks using Mediapipe Holistic
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results
def draw_landmarks(image, results):
    # Draw pose connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(234, 29, 73), thickness=2, circle_radius=3), #Dot landmarks
                            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2) #Line landmarks
                             ) 
    # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(46, 33, 211), thickness=2, circle_radius=3), #Dot landmarks
                            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2) #Line landmarks
                             ) 
    # Draw right hand connections  
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(190, 37, 213), thickness=2, circle_radius=3), #Dot landmarks
                            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2) #Line landmarks
                             ) 
#Select webcam
cap = cv2.VideoCapture(1)

#fps counter
fps_start_time = time.time()
fps = 0

#Setup mediapipe instance
with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=1
) as holistic:
    
    #Video capture 
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

            # Flip the frame (1): flip horizontally
        frame = cv2.flip(frame, 1)

            # Count frames per second
        fps_end_time = time.time()
        time_diff = fps_end_time - fps_start_time
        fps = 1/(time_diff)
        fps_start_time = fps_end_time
        fps_text = "FPS: {:.2f}".format(fps)
        cv2.putText(frame, fps_text, (5, 30), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)

        #Mediapipe detections
        image, results = mediapipe_detection(frame, holistic)
        print(results)

        #Draw landmarks
        draw_landmarks(image, results)
        
        #Show video with hand joints
        cv2.imshow("Hand Feed", image)

        #Quit program by clicking P
        if cv2.waitKey(1) & 0xFF == ord('p'):
            break

#End video capture
cap.release()
cv2.destroyAllWindows()
len(results.left_hand_landmarks.landmark) if results.left_hand_landmarks else 0
results
draw_landmarks(frame, results)
plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

#EXTRACT KEYPOINTS
len(results.left_hand_landmarks.landmark)
pose = []
for res in results.pose_landmarks.landmark:
    test = np.array([res.x, res.y, res.z, res.visibility])
    pose.append(test)

pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(132)
lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(132)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, lh, rh])
result_test = extract_keypoints(results)
33*4+21*3+21*3
np.save('0', result_test)

#DATA COLLECTION
import os
import numpy as np

#Folder for data
DATA_PATH = os.path.join('MP_Data')
#Actions that will be detected
static_actions = np.array([ 
    #STATIC LETTERS
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 
    #STATIC NUMBERS
    '1', '2', '3', '4', '5', '6', '7', '8', '9', '0',
])
dynamic_actions = np.array([
    #MOVING LETTERS
    'J', 'Z',
    #DYNAMIC PHRASES
    'hello', 'thankyou', 'iloveyou',
])

#Thirty videos of data per action
no_sequences = 30

#Thirty frames of data per video
sequence_length = 30

for category, action in [('static', static_actions), ('dynamic', dynamic_actions)]:
    for action in action:
        for sequence in range(no_sequences):
            os.makedirs(
                os.path.join(DATA_PATH, category, action, str(sequence)),
                exist_ok=True
            )
        
#Collect keypoints for detection

import cv2
import mediapipe as mp
import numpy as np
import os

# Colors for overlay
COLOR_STATIC = (0, 255, 0)
COLOR_DYNAMIC = (255, 0, 0)
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Mediapipe helpers
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_landmarks(image, results):
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(234, 29, 73), thickness=2, circle_radius=3), #Dot landmarks
                            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2) #Line landmarks
                             ) 
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(46, 33, 211), thickness=2, circle_radius=3), #Dot landmarks
                            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2) #Line landmarks
                             ) 
    if results.right_hand_landmarks:
         mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(190, 37, 213), thickness=2, circle_radius=3), #Dot landmarks
                            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2) #Line landmarks
                             ) 

def extract_keypoints(results):
    pose = np.array([[lmk.x, lmk.y, lmk.z, lmk.visibility] for lmk in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(132)
    lh = np.array([[lmk.x, lmk.y, lmk.z] for lmk in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(63)
    rh = np.array([[lmk.x, lmk.y, lmk.z] for lmk in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(63)
    return np.concatenate([pose, lh, rh])

# Select webcam
cap = cv2.VideoCapture(1)  # Use 0 for most laptops

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Define the actions you want to collect
static_actions = np.array([ 
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 
    '1', '2', '3', '4', '5', '6', '7', '8', '9', '0'
])

dynamic_actions = np.array([
    'J', 'Z',
    'hello', 'thankyou', 'iloveyou'
])

# Number of sequences per action
no_sequences = 30

# Start MediaPipe Holistic
with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=1
) as holistic:

    DATA_PATH = os.path.join('MP_Data')
    sequence_length = 30  # number of frames per sequence

    try:
        for category, actions in [('static', static_actions), ('dynamic', dynamic_actions)]:
            overlay_color = COLOR_STATIC if category == 'static' else COLOR_DYNAMIC
            for action in actions:
                for sequence in range(no_sequences):

                    # Make folder 
                    sequence_path = os.path.join(DATA_PATH, category, action, str(sequence))
                    os.makedirs(sequence_path, exist_ok=True)

                    print(f"\nPrepare to record {action} Video {sequence}")
                    print("Press 'R' to start recording or 'P' to quit.")

                    waiting_for_r = True
                    while waiting_for_r:
                        ret, frame = cap.read()
                        if not ret:
                            continue
                        frame = cv2.flip(frame, 1)
                        image, results = mediapipe_detection(frame, holistic)
                        draw_landmarks(image, results)
                        cv2.putText(image, f'Sign: {action} | Video number: {sequence}', (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, overlay_color, 2)
                        cv2.putText(image, 'Press R to start | P to quit', (10, 70),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        cv2.imshow('Hand Feed', image)

                        key = cv2.waitKey(10) & 0xFF
                        if key == ord('r'):
                            waiting_for_r = False
                        elif key == ord('p'):
                            raise KeyboardInterrupt

                    print(f"Collecting frames for {action} Video number {sequence}...")
                    time.sleep(1)  # small delay before recording starts

                    # Record the sequence
                    for frame_num in range(sequence_length):
                        ret, frame = cap.read()
                        if not ret:
                            print("Failed to grab frame")
                            continue

                        frame = cv2.flip(frame, 1)
                        image, results = mediapipe_detection(frame, holistic)
                        draw_landmarks(image, results)

                        # Extract and save keypoints
                        keypoints = extract_keypoints(results)
                        npy_path = os.path.join(sequence_path, f'{frame_num}.npy')
                        np.save(npy_path, keypoints)

                        # Display
                        cv2.putText(image, f'{action} Video number:{sequence} Frame:{frame_num}', (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, overlay_color, 2)
                        cv2.imshow('Hand Feed', image)

                        if cv2.waitKey(10) & 0xFF == ord('p'):
                            raise KeyboardInterrupt

                    print(f"Finished recording {action} video {sequence}")

    except KeyboardInterrupt:
            print("\nKeyboardInterrupt detected. Exiting safely...")

    finally:
        cap.release()
        cv2.destroyAllWindows()

