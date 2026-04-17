import cv2
import mediapipe as mp
import winsound
import time

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)
distracted_counter = 0
eye_closed_start_time = None  # To track how long eyes are closed

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1)
    img_h, img_w, _ = frame.shape

    results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    status = "Focusing..."
    color = (0, 255, 0)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        # --- ၁။ Head & Iris Tracking (Existing Logic) ---
        nose_x = landmarks[1].x
        nose_y = landmarks[1].y
        upper_face_y = landmarks[10].y
        lower_face_y = landmarks[152].y
        face_height = abs(lower_face_y - upper_face_y)
        vertical_ratio = (nose_y - upper_face_y) / face_height

        left_eye_w = abs(landmarks[263].x - landmarks[362].x)
        iris_pos = (landmarks[473].x - landmarks[362].x) / left_eye_w

        # --- ၂။ Eye Closure Detection (EAR) ---
        # Right Eye Vertical distance (Indices 159 to 145)
        r_eye_top = landmarks[159].y
        r_eye_bottom = landmarks[145].y
        eye_open_dist = abs(r_eye_bottom - r_eye_top)

        # Normalize distance based on face height to avoid depth issues
        ear = eye_open_dist / face_height

        # --- LOGIC ---
        is_distracted = (nose_x < 0.38 or nose_x > 0.62 or
                         vertical_ratio < 0.35 or vertical_ratio > 0.58 or
                         iris_pos < 0.42 or iris_pos > 0.58)

        # Eye Closure Logic: Check if eye is nearly closed
        if ear < 0.025:  # Threshold for closed eye (adjust if needed)
            if eye_closed_start_time is None:
                eye_closed_start_time = time.time()

            eye_closed_duration = time.time() - eye_closed_start_time
            if eye_closed_duration > 2.0:
                status = "DANGER: EYES CLOSED!"
                color = (0, 0, 255)
                winsound.Beep(2000, 200)  # Higher pitch for drowsiness
        else:
            eye_closed_start_time = None

        if is_distracted:
            distracted_counter += 1
        else:
            distracted_counter = 0

        # Debugging Info
        cv2.putText(frame, f"EAR: {ear:.3f}", (20, 420), 1, 1.2, (255, 255, 0), 2)
    else:
        distracted_counter += 1

    # Distraction Alert
    if distracted_counter > 15:
        status = "ALERT: LOOK AT SCREEN!"
        color = (0, 0, 255)
        if distracted_counter % 8 == 0:
            winsound.Beep(1200, 100)

    cv2.putText(frame, status, (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, color, 2)
    cv2.imshow('3D Focus & Drowsiness Monitor', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()