import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

TIP_IDS = [4, 8, 12, 16, 20]

cap = cv2.VideoCapture(0)

def count_fingers(hand_landmarks, hand_label):
    fingers = []

    # Thumb logic (different for left & right hand)
    if hand_label == "Right":
        fingers.append(
            hand_landmarks.landmark[TIP_IDS[0]].x >
            hand_landmarks.landmark[TIP_IDS[0] - 1].x
        )
    else:
        fingers.append(
            hand_landmarks.landmark[TIP_IDS[0]].x <
            hand_landmarks.landmark[TIP_IDS[0] - 1].x
        )

    # Other 4 fingers
    for i in range(1, 5):
        fingers.append(
            hand_landmarks.landmark[TIP_IDS[i]].y <
            hand_landmarks.landmark[TIP_IDS[i] - 2].y
        )

    return fingers.count(True)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)  # Mirror for natural view
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    gesture = "No Hand"

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness):

            hand_label = handedness.classification[0].label  # Left / Right

            mp_draw.draw_landmarks(
                img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            fingers_up = count_fingers(hand_landmarks, hand_label)

            if fingers_up == 0:
                gesture = "one"
            elif fingers_up == 1:
                gesture = "two"
            elif fingers_up == 2:
                gesture = "three"
            elif fingers_up == 3:
                gesture = "four"
            elif fingers_up == 4:
                gesture = "open palm"
            elif fingers_up == 5:
                gesture = "four"

    cv2.putText(img, gesture, (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                (0, 255, 0), 3)

    cv2.imshow("Correct Hand Gesture Recognition", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
