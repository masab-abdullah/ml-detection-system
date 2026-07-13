import cv2
import mediapipe as mp
import math
import subprocess
import time


# ---------------- MEDIAPIPE SETUP ----------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# ---------------- CAMERA SETUP ----------------

camera = cv2.VideoCapture(0)

# Use a smaller camera resolution to reduce lag
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 30)

if not camera.isOpened():
    print("Camera could not be opened.")
    exit()


# ---------------- VOLUME FUNCTION ----------------

def set_mac_volume(volume):
    """
    Changes the actual MacBook system volume.
    """

    volume = max(0, min(100, int(volume)))

    command = f"set volume output volume {volume}"

    subprocess.Popen(
        ["osascript", "-e", command],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )


# Remember previous volume information
last_sent_volume = -1
display_volume = 0
last_update_time = 0
volume_status = "Move your fingers"


print("Finger volume controller started.")
print("Move thumb and index finger.")
print("Press q to close.")


# ---------------- MAIN PROGRAM LOOP ----------------

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read camera frame.")
        break

    # Mirror the camera
    frame = cv2.flip(frame, 1)

    frame_height, frame_width, _ = frame.shape

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # MediaPipe hand detection
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        # Draw the hand skeleton
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # Thumb tip landmark 4
        thumb_tip = hand_landmarks.landmark[4]

        # Index fingertip landmark 8
        index_tip = hand_landmarks.landmark[8]

        # Convert landmark coordinates into pixels
        thumb_x = int(thumb_tip.x * frame_width)
        thumb_y = int(thumb_tip.y * frame_height)

        index_x = int(index_tip.x * frame_width)
        index_y = int(index_tip.y * frame_height)

        # Draw circles on thumb and index fingertips
        cv2.circle(
            frame,
            (thumb_x, thumb_y),
            9,
            (255, 255, 255),
            cv2.FILLED
        )

        cv2.circle(
            frame,
            (index_x, index_y),
            9,
            (255, 255, 255),
            cv2.FILLED
        )

        # Draw a line between both fingertips
        cv2.line(
            frame,
            (thumb_x, thumb_y),
            (index_x, index_y),
            (255, 255, 255),
            3
        )

        # Calculate the distance
        distance = math.hypot(
            index_x - thumb_x,
            index_y - thumb_y
        )

        # Adjust these values if necessary
        minimum_distance = 30
        maximum_distance = 200

        # Convert finger distance into volume percentage
        calculated_volume = int(
            (
                (distance - minimum_distance)
                / (maximum_distance - minimum_distance)
            )
            * 100
        )

        calculated_volume = max(
            0,
            min(100, calculated_volume)
        )

        # Round volume to the nearest 5
        calculated_volume = round(calculated_volume / 5) * 5

        current_time = time.time()

        # Update actual Mac volume less frequently
        if (
            abs(calculated_volume - last_sent_volume) >= 5
            and current_time - last_update_time >= 0.30
        ):

            if calculated_volume > last_sent_volume:
                volume_status = "Volume Increasing"

            elif calculated_volume < last_sent_volume:
                volume_status = "Volume Decreasing"

            else:
                volume_status = "Volume Stable"

            set_mac_volume(calculated_volume)

            last_sent_volume = calculated_volume
            display_volume = calculated_volume
            last_update_time = current_time

        # Display volume percentage
        cv2.putText(
            frame,
            f"Volume: {display_volume}%",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        # Display whether volume is increasing or decreasing
        cv2.putText(
            frame,
            volume_status,
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        # Volume bar settings
        bar_left = 30
        bar_right = 65
        bar_top = 120
        bar_bottom = 400

        # Draw the empty volume bar
        cv2.rectangle(
            frame,
            (bar_left, bar_top),
            (bar_right, bar_bottom),
            (255, 255, 255),
            2
        )

        # Calculate filled part of volume bar
        filled_bar_y = int(
            bar_bottom
            - (display_volume / 100)
            * (bar_bottom - bar_top)
        )

        # Draw the filled volume bar
        cv2.rectangle(
            frame,
            (bar_left, filled_bar_y),
            (bar_right, bar_bottom),
            (255, 255, 255),
            cv2.FILLED
        )

    else:
        cv2.putText(
            frame,
            "Show one hand",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

    # Project title
    cv2.putText(
        frame,
        "Thumb and Index Volume Control",
        (130, frame_height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Finger Volume Controller",
        frame
    )

    # Press q to close
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ---------------- CLEANUP ----------------

camera.release()
cv2.destroyAllWindows()
hands.close()

print("Volume controller closed.")