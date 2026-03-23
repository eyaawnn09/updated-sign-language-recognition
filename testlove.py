import numpy as np
import os

def check_sign(category, action):
    path = f"MP_Data/{category}/{action}/0/0.npy"
    if os.path.exists(path):
        data = np.load(path)
        # Index Finger Tip is usually around index 126-128 in the array
        print(f"Sign: {action} | Sample Data Point: {data[126]:.4f}")
    else:
        print(f"Could not find data for {action}")

check_sign("static", "I")
check_sign("static", "iloveyou")