# src/recognize_attendance.py
"""Real-time recognition using webcam and attendance logging."""
import cv2
import face_recognition
import numpy as np
import os
import imutils
from datetime import datetime
from src.utils import load_encodings, mark_attendance

ENCODINGS_PATH = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'encodings', 'encodings.pickle'))
ATTENDANCE_CSV = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'data', 'attendance.csv'))

TOLERANCE = 0.5  # lower is stricter
FRAME_RESIZE = 0.25  # scale frame for faster processing

def main():
    if not os.path.exists(ENCODINGS_PATH):
        raise FileNotFoundError(f"Encodings not found. Run src/encode_faces.py first to generate {ENCODINGS_PATH}")
    known_encodings, known_names = load_encodings(ENCODINGS_PATH)
    print(f"Loaded {len(known_encodings)} known faces")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    last_seen = {}
    cooldown_seconds = 30

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = imutils.resize(frame, width=800)
        small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE, fy=FRAME_RESIZE)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small, model='hog')
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=TOLERANCE)
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_index = np.argmin(face_distances) if len(face_distances) > 0 else None

            name = "Unknown"
            if best_match_index is not None and matches[best_match_index]:
                name = known_names[best_match_index]

                now_ts = datetime.now().timestamp()
                last = last_seen.get(name, 0)
                if now_ts - last > cooldown_seconds:
                    saved = mark_attendance(name, ATTENDANCE_CSV)
                    if saved:
                        print(f"Marked attendance for {name}")
                    last_seen[name] = now_ts

            top = int(top / FRAME_RESIZE)
            right = int(right / FRAME_RESIZE)
            bottom = int(bottom / FRAME_RESIZE)
            left = int(left / FRAME_RESIZE)

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(frame, (left, bottom - 20), (right, bottom), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        cv2.imshow('Face Recognition Attendance', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
