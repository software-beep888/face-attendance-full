# src/encode_faces.py
"""Create and save face encodings for images in known_faces/"""
import os
import face_recognition
from src.utils import list_image_files, save_encodings

KNOWN_FACES_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'known_faces'))
ENCODINGS_PATH = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'encodings', 'encodings.pickle'))

def main():
    image_paths = list_image_files(KNOWN_FACES_DIR)
    encodings = []
    names = []

    for img_path in image_paths:
        name = os.path.splitext(os.path.basename(img_path))[0]
        image = face_recognition.load_image_file(img_path)
        face_locations = face_recognition.face_locations(image, model='hog')
        if len(face_locations) == 0:
            print(f"Warning: no face found in {img_path}, skipping")
            continue
        face_enc = face_recognition.face_encodings(image, known_face_locations=face_locations)[0]
        encodings.append(face_enc)
        names.append(name)
        print(f"Encoded {name}")

    save_encodings(encodings, names, ENCODINGS_PATH)
    print(f"Saved {len(encodings)} encodings to {ENCODINGS_PATH}")

if __name__ == '__main__':
    main()
