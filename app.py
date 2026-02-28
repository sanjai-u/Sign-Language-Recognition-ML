from flask import Flask, render_template, Response
import cv2
import mediapipe as mp
import pickle
import numpy as np
from collections import deque, Counter

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

prediction_buffer = deque(maxlen=5)


def normalize_landmarks(hand_landmarks):
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.append([lm.x, lm.y])

    landmarks = np.array(landmarks)

    base_x, base_y = landmarks[0]

    normalized = []
    for x, y in landmarks:
        normalized.append(x - base_x)
        normalized.append(y - base_y)

    max_value = max(abs(np.array(normalized)))
    normalized = [val / max_value for val in normalized]

    return normalized


def generate_frames():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        predicted_letter = "..."

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:

                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                normalized = normalize_landmarks(hand_landmarks)

                prediction = model.predict([normalized])[0]
                prediction_buffer.append(prediction)

        if prediction_buffer:
            predicted_letter = Counter(prediction_buffer).most_common(1)[0][0]

        cv2.rectangle(frame, (10, 10), (350, 80), (0, 0, 0), -1)
        cv2.putText(frame, f"Prediction: {predicted_letter}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    print("🚀 Optimized Sign Recognition Running")
    app.run(debug=True)