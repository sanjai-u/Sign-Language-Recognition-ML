import cv2
import mediapipe as mp
import csv
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

label = input("Enter label (A, B, C, etc): ").strip().upper()

sample_count = 0

with open('dataset.csv', mode='a', newline='') as f:
    writer = csv.writer(f)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:

                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append([lm.x, lm.y])

                landmarks = np.array(landmarks)

                # Normalize using wrist (landmark 0)
                base_x, base_y = landmarks[0]

                normalized = []
                for x, y in landmarks:
                    normalized.append(x - base_x)
                    normalized.append(y - base_y)

                max_value = max(abs(np.array(normalized)))
                normalized = [val / max_value for val in normalized]

                normalized.append(label)
                writer.writerow(normalized)

                sample_count += 1

        cv2.putText(frame, f"Label: {label}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"Samples: {sample_count}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow("Collecting Data", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

print(f"Saved {sample_count} samples for label {label}")