import cv2
import mediapipe as mp
import numpy as np
import json
import socket
cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

client_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
ip = "127.0.0.1"
port = 4242

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
frame_data = {"hands": []}
#cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)   # width in pixels
#cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)   # height in pixels

while True:
    success, img = cap.read()
    handsOnly = np.zeros_like(img)
    if not success:
        break
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    frame_data = {
        "hands": []
    }

    if results.multi_hand_landmarks:
        for hand_id, hand_landmarks in enumerate(results.multi_hand_landmarks):

            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            mp_draw.draw_landmarks(
                handsOnly,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            hand_data = {
                "hand_id": hand_id,
                "landmarks": []
            }
            for lm in hand_landmarks.landmark:
                hand_data["landmarks"].append({
                    "x": lm.x,
                    "y": lm.y,
                    "z": lm.z
                })

            frame_data["hands"].append(hand_data)
        with open("../hand_landmarks.json", "w") as f:
            handJson = json.dumps(frame_data)
        client_socket.sendto(handJson.encode(), (ip, port))

    cv2.imshow("Hands Empty", handsOnly)
    cv2.imshow("Hands", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

