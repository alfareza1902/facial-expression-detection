import cv2
import numpy as np
from tensorflow.keras.models import load_model
from utils import preprocess_face, EMOTIONS

def main():
    model = load_model('./models/expression_model.h5')
    face_cascade = cv2.CascadeClassifier('./haarcascade/haarcascade_frontalface_default.xml')

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            face_img = frame[y:y+h, x:x+w]

            processed = preprocess_face(face_img)
            preds = model.predict(processed)[0]
            expression = EMOTIONS[np.argmax(preds)]
            confidence = np.max(preds)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, f"{expression} ({confidence:.2f})",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0,255,0), 2)

        cv2.imshow("Facial Expression Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
