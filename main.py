import cv2
import mediapipe as mp
import numpy as np

# ==============================
# MediaPipe Hand Landmarker Setup
# ==============================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)

# ==============================
# Webcam Setup
# ==============================

cap = cv2.VideoCapture(0)

# ==============================
# Drawing Canvas
# ==============================

canvas = np.zeros((480, 640, 3), dtype=np.uint8)
draw_color = (255, 0, 255)

# Previous finger position
prev_x = 0
prev_y = 0

# ==============================
# Main Loop
# ==============================

while True:

    success, frame = cap.read()

    if not success:
        break

    # mirror effect
    frame = cv2.flip(frame, 1)

    # convert BGR -> RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # convert to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # detect hand
    result = detector.detect(mp_image)

    # if hand detected
    if result.hand_landmarks:

        for hand_landmarks in result.hand_landmarks:

            h, w, c = frame.shape

            # ==============================
            # Index Finger Tip
            # landmark 8
            # ==============================

            index_finger = hand_landmarks[8]

            x = int(index_finger.x * w)
            y = int(index_finger.y * h)

            # ==============================
            # Middle Finger Tip
            # landmark 12
            # ==============================

            middle_finger = hand_landmarks[12]

            mx = int(middle_finger.x * w)
            my = int(middle_finger.y * h)

            # ==============================
            # Draw finger point
            # ==============================

            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
            # select colors

             # ==============================
# COLOR SELECTION
# ==============================

            if y < 60 and abs(y - my) < 40:

    # Purple
             if 10 < x < 110:
               draw_color = (255, 0, 255)

    # Blue
             elif 130 < x < 230:
               draw_color = (255, 0, 0)

    # Green
             elif 250 < x < 350:
               draw_color = (0, 255, 0)

    # Red
            elif 370 < x < 470:
             draw_color = (0, 0, 255)
             # Eraser
            elif 490 < x < 590:
             draw_color = (0, 0, 0)

            # ==============================
            # DRAW MODE
            # Draw only when index finger
            # is above middle finger
            # ==============================

            if abs(y - my) > 40:

                # draw line
                if prev_x != 0 and prev_y != 0:

                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (x, y),
                        draw_color,
                        5
                    )

                prev_x = x
                prev_y = y

            # ==============================
            # STOP DRAWING
            # ==============================

            else:
                prev_x = 0
                prev_y = 0

            # ==============================
            # CLEAR SCREEN GESTURE
            # ==============================

            if y < 150 and my < 150:
                canvas = np.zeros((480, 640, 3), dtype=np.uint8)
                draw_color = (255, 0, 255)

    # ==============================
    # Combine camera + drawing
    # ==============================
# color buttons

# Purple
    cv2.rectangle(frame, (10, 10), (110, 60), (255, 0, 255), -1)

# Blue
    cv2.rectangle(frame, (130, 10), (230, 60), (255, 0, 0), -1)

# Green
    cv2.rectangle(frame, (250, 10), (350, 60), (0, 255, 0), -1)

# Red
    cv2.rectangle(frame, (370, 10), (470, 60), (0, 0, 255), -1)
    # Eraser
    cv2.rectangle(frame, (490, 10), (590, 60), (0, 0, 0), -1)
    output = cv2.add(frame, canvas)

    cv2.imshow("Virtual Drawing Board", output)

    # ESC key to exit
    if cv2.waitKey(1) == 27:
        break

# ==============================
# Cleanup
# ==============================

cap.release()
cv2.destroyAllWindows()