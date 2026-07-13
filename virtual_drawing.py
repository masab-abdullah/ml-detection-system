import cv2
import mediapipe as mp
import numpy as np



mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)



camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not camera.isOpened():
    print("Error: Camera could not be opened.")
    exit()


# Canvas stores our drawing permanently
canvas = None

# Previous index-finger position
previous_x = 0
previous_y = 0

# Drawing settings
draw_color = (255, 0, 255)
brush_thickness = 8


while True:
    success, frame = camera.read()

    if not success:
        print("Could not read camera frame.")
        break

    # Mirror the camera view
    frame = cv2.flip(frame, 1)

    frame_height, frame_width, _ = frame.shape

    # Create blank canvas once
    if canvas is None:
        canvas = np.zeros_like(frame)

    # OpenCV uses BGR, but MediaPipe expects RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect the hand
    results = hands.process(rgb_frame)

    drawing_status = "STOPPED"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw the hand skeleton
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Index fingertip = landmark 8
            index_tip = hand_landmarks.landmark[8]

            # Index lower joint = landmark 6
            index_joint = hand_landmarks.landmark[6]

            # Middle fingertip = landmark 12
            middle_tip = hand_landmarks.landmark[12]

            # Middle lower joint = landmark 10
            middle_joint = hand_landmarks.landmark[10]

            # Convert normalized landmark position into pixel coordinates
            index_x = int(index_tip.x * frame_width)
            index_y = int(index_tip.y * frame_height)

            # Check finger states
            index_finger_up = index_tip.y < index_joint.y
            middle_finger_up = middle_tip.y < middle_joint.y

            # Draw a circle on the index fingertip
            cv2.circle(
                frame,
                (index_x, index_y),
                10,
                draw_color,
                cv2.FILLED
            )

            # DRAWING MODE:
            # Index finger raised and middle finger lowered
            if index_finger_up and not middle_finger_up:

                drawing_status = "DRAWING"

                # First point: avoid drawing a line from position (0, 0)
                if previous_x == 0 and previous_y == 0:
                    previous_x = index_x
                    previous_y = index_y

                # Draw line on permanent canvas
                cv2.line(
                    canvas,
                    (previous_x, previous_y),
                    (index_x, index_y),
                    draw_color,
                    brush_thickness
                )

                previous_x = index_x
                previous_y = index_y

            else:
                # Reset previous point when drawing stops
                previous_x = 0
                previous_y = 0

    else:
        # Reset when hand disappears
        previous_x = 0
        previous_y = 0

    # Convert canvas to grayscale
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    # Convert drawing area into a mask
    _, inverse_mask = cv2.threshold(
        gray_canvas,
        20,
        255,
        cv2.THRESH_BINARY_INV
    )

    inverse_mask = cv2.cvtColor(inverse_mask, cv2.COLOR_GRAY2BGR)

    # Remove camera pixels where drawing exists
    frame = cv2.bitwise_and(frame, inverse_mask)

    # Add drawing canvas over camera frame
    frame = cv2.bitwise_or(frame, canvas)

    # Display instructions
    cv2.putText(
        frame,
        "Index finger: Draw",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Raise middle finger: Stop drawing",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press C: Clear | S: Save | Q: Quit",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        drawing_status,
        (frame_width - 210, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if drawing_status == "DRAWING" else (0, 0, 255),
        2
    )

    cv2.imshow("Virtual Drawing Board", frame)

    key = cv2.waitKey(1) & 0xFF

    # Press C to clear canvas
    if key == ord("c"):
        canvas = np.zeros_like(frame)
        previous_x = 0
        previous_y = 0
        print("Canvas cleared.")

    # Press S to save drawing
    elif key == ord("s"):
        cv2.imwrite("my_drawing.png", canvas)
        print("Drawing saved as my_drawing.png")

    # Press Q to close program
    elif key == ord("q"):
        break



camera.release()
hands.close()
cv2.destroyAllWindows()