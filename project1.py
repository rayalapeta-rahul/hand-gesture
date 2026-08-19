import cv2
import mediapipe as mp
import math

# -----------------------------
# MediaPipe setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

# -----------------------------
# Distance function
# -----------------------------
def dist(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2
    )


# -----------------------------
# Gesture detection
# -----------------------------
def get_gesture(hand):

    lm = hand.landmark

    # Wrist
    wrist = lm[0]

    # Thumb
    thumb_tip = lm[4]
    thumb_ip = lm[3]
    thumb_mcp = lm[2]

    # Index
    index_tip = lm[8]
    index_pip = lm[6]
    index_mcp = lm[5]

    # Middle
    middle_tip = lm[12]
    middle_pip = lm[10]
    middle_mcp = lm[9]

    # Ring
    ring_tip = lm[16]
    ring_pip = lm[14]
    ring_mcp = lm[13]

    # Pinky
    pinky_tip = lm[20]
    pinky_pip = lm[18]
    pinky_mcp = lm[17]

    # --------------------------------
    # Finger detection
    # --------------------------------

    # For the four fingers:
    # tip should be farther from wrist than PIP
    index_open = dist(index_tip, wrist) > dist(index_pip, wrist)
    middle_open = dist(middle_tip, wrist) > dist(middle_pip, wrist)
    ring_open = dist(ring_tip, wrist) > dist(ring_pip, wrist)
    pinky_open = dist(pinky_tip, wrist) > dist(pinky_pip, wrist)

    # Thumb detection using distance from wrist
    thumb_open = dist(thumb_tip, wrist) > dist(thumb_ip, wrist) * 1.15

    fingers = [
        index_open,
        middle_open,
        ring_open,
        pinky_open
    ]

    count = sum(fingers)

    # --------------------------------
    # THUMBS UP
    # --------------------------------

    if (
        thumb_tip.y < thumb_ip.y
        and
        thumb_tip.y < thumb_mcp.y
        and
        count == 0
    ):
        return "THUMBS UP 👍"

    # --------------------------------
    # THUMBS DOWN
    # --------------------------------

    if (
        thumb_tip.y > thumb_ip.y
        and
        thumb_tip.y > thumb_mcp.y
        and
        count == 0
    ):
        return "THUMBS DOWN 👎"

    # --------------------------------
    # Five fingers
    # --------------------------------

    if count == 4 and thumb_open:
        return "FIVE 🖐️"

    # --------------------------------
    # Four fingers
    # --------------------------------

    if count == 4 and not thumb_open:
        return "FOUR"

    # --------------------------------
    # Three fingers
    # --------------------------------

    if count == 3:
        return "THREE"

    # --------------------------------
    # Two fingers
    # --------------------------------

    if count == 2:
        return "TWO ✌️"

    # --------------------------------
    # One finger
    # --------------------------------

    if count == 1:
        return "ONE ☝️"

    # --------------------------------
    # Fist
    # --------------------------------

    if count == 0:
        return "FIST ✊"

    return "UNKNOWN"


# -----------------------------
# Camera
# -----------------------------

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


while True:

    success, frame = cap.read()

    if not success:
        print("Camera error")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands
    results = hands.process(rgb)

    gesture = "NO HAND"

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        # Draw landmarks
        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        # Detect gesture
        gesture = get_gesture(hand)

    # -----------------------------
    # Display gesture
    # -----------------------------

    cv2.rectangle(
        frame,
        (20, 20),
        (650, 110),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        gesture,
        (40, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.6,
        (0, 255, 0),
        4
    )

    # -----------------------------
    # Display camera
    # -----------------------------

    cv2.imshow(
        "Hand Gesture Recognition",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()