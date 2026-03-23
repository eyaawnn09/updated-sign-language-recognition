import os
import numpy as np

# Path to your existing data
DATA_PATH = "MP_Data"

def fix_keypoints(data):
    """
    This function takes your OLD raw data and converts it 
    to the NEW relative coordinate format.
    """
    # 1. Split the data back into its parts
    # Pose = 132, LH = 63, RH = 63 (Total 258)
    pose = data[:132]
    lh_raw = data[132:195].reshape((21, 3))
    rh_raw = data[195:258].reshape((21, 3))

    # 2. Apply the 'Relative to Wrist' fix
    # If the hand was detected (not all zeros), subtract the wrist (index 0)
    if not np.all(lh_raw == 0):
        lh_raw = lh_raw - lh_raw[0]
        
    if not np.all(rh_raw == 0):
        rh_raw = rh_raw - rh_raw[0]

    # 3. Flatten and put them back together
    return np.concatenate([pose, lh_raw.flatten(), rh_raw.flatten()])

print("🔄 Starting conversion of existing .npy files...")

# Loop through every folder and file in MP_Data
for root, dirs, files in os.walk(DATA_PATH):
    for file in files:
        if file.endswith(".npy"):
            file_path = os.path.join(root, file)
            
            # Load the old data
            old_data = np.load(file_path)
            
            # Convert it
            new_data = fix_keypoints(old_data)
            
            # Overwrite the old file with the fixed version
            np.save(file_path, new_data)

print("✅ Conversion complete! You can now run your training scripts.")