import cv2
import mediapipe as mp


# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=4,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# Open the camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera could not be opened.")
    exit()

print("Camera opened successfully.")
print("Press q to close the program.")


def count_fingers(hand_landmarks, handedness):

    finger_states = []

    # Landmark numbers for fingertips
    tip_ids = [4, 8, 12, 16, 20]


    if handedness == "Right":
        if (
            hand_landmarks.landmark[tip_ids[0]].x
            < hand_landmarks.landmark[tip_ids[0] - 1].x
        ):
            finger_states.append(1)
        else:
            finger_states.append(0)

    else:
        if (
            hand_landmarks.landmark[tip_ids[0]].x
            > hand_landmarks.landmark[tip_ids[0] - 1].x
        ):
            finger_states.append(1)
        else:
            finger_states.append(0)

    # ---------------- OTHER FOUR FINGERS ----------------
    for tip_id in tip_ids[1:]:

        
        # the finger is considered raised
        if (
            hand_landmarks.landmark[tip_id].y
            < hand_landmarks.landmark[tip_id - 2].y
        ):
            finger_states.append(1)
        else:
            finger_states.append(0)

    total_fingers = finger_states.count(1)

    return finger_states, total_fingers


def recognize_gesture(finger_states):
    """
    Recognize simple hand gestures using finger states.

    Finger order:
    [thumb, index, middle, ring, little]
    """

    if finger_states == [0, 0, 0, 0, 0]:
        return "Fist"

    if finger_states == [1, 1, 1, 1, 1]:
        return "Open Palm"

    if finger_states == [1, 0, 0, 0, 0]:
        return "Thumbs Up"

    if finger_states == [0, 1, 1, 0, 0]:
        return "Peace Sign"

    if finger_states == [0, 1, 0, 0, 0]:
        return "One Finger"

    return "Hand Detected"


while True:
    # Read one frame
    success, frame = camera.read()

    if not success:
        print("Could not read camera frame.")
        break

    # Flip the image like a mirror
    frame = cv2.flip(frame, 1)

    # Convert BGR into RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands
    results = hands.process(rgb_frame)

    # Get frame size
    frame_height, frame_width, _ = frame.shape

    if results.multi_hand_landmarks and results.multi_handedness:

        for hand_number, hand_landmarks in enumerate(
            results.multi_hand_landmarks
        ):
            # Get Left or Right hand information
            handedness = (
                results.multi_handedness[hand_number]
                .classification[0]
                .label
            )

            # Count fingers
            finger_states, total_fingers = count_fingers(
                hand_landmarks,
                handedness
            )

            # Recognize gesture
            gesture = recognize_gesture(finger_states)

            # Draw hand landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Get wrist position for text placement
            wrist = hand_landmarks.landmark[0]

            text_x = int(wrist.x * frame_width)
            text_y = int(wrist.y * frame_height) - 30

            # Prevent text from going outside the screen
            text_x = max(10, text_x)
            text_y = max(40, text_y)

            # Display hand name
            cv2.putText(
                frame,
                handedness,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Display finger count
            cv2.putText(
                frame,
                f"Fingers: {total_fingers}",
                (text_x, text_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Display gesture
            cv2.putText(
                frame,
                f"Gesture: {gesture}",
                (text_x, text_y + 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

    else:
        cv2.putText(
            frame,
            "No hand detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    # Project title
    cv2.putText(
        frame,
        "Real-Time Hand Gesture Recognition",
        (20, frame_height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Show camera window
    cv2.imshow("Hand Gesture Recognition", frame)

    # Close when q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()
hands.close()

print("Program closed successfully.")