import os
import pickle
from typing import List
import numpy as np
import pandas as pd
from datetime import datetime

def list_image_files(folder: str) -> List[str]:
    exts = (".jpg", ".jpeg", ".png")
    try:
        return [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)]
    except FileNotFoundError:
        return []

def save_encodings(encodings: List[np.ndarray], names: List[str], path: str):
    data = {"encodings": encodings, "names": names}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)

def load_encodings(path: str):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["encodings"], data["names"]

def ensure_data_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def mark_attendance(name: str, csv_path: str):
    ensure_data_dir(csv_path)
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
    if not ((df["Name"] == name) & (df["Date"] == date_str)).any():
        df = df.append({"Name": name, "Date": date_str, "Time": time_str}, ignore_index=True)
        df.to_csv(csv_path, index=False)
        return True
    return False
