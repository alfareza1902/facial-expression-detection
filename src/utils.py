import numpy as np
import cv2

EMOTIONS = ["Marah", "Jijik", "Takut", "Bahagia", "Sedih", "Terkejut", "Netral"]

def preprocess_face(face_img):
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    face_img = cv2.resize(face_img, (48,48))
    face_img = face_img.astype("float32") / 255
    face_img = np.expand_dims(face_img, axis=0)
    face_img = np.expand_dims(face_img, axis=-1)
    return face_img
