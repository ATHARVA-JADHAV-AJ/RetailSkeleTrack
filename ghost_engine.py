import cv2
import mediapipe as mp
import numpy as np
import time

# --- CONFIGURATION (The Virtual Store) ---
SHELF_ZONE = [(50, 50), (350, 400)] 
DWELL_THRESHOLD = 3.0  # Seconds to count as "Interested"

# --- INITIALIZE AI ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# --- STATE VARIABLES ---
is_inside_zone = False
entry_time = 0
total_dwell_time = 0
customer_status = "PASSING"

cap = cv2.VideoCapture(0)

def is_in_zone(x, y, zone):
    (x1, y1), (x2, y2) = zone
    return x1 < x < x2 and y1 < y < y2

print("🟢 PHASE 2 ACTIVE. Walk into the Yellow Box!")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # --- FIX IS HERE: Get screen size immediately ---
    h, w, c = frame.shape

    # 1. Privacy Mode setup
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)
    ghost_canvas = np.zeros(frame.shape, dtype=np.uint8)

    # 2. Draw the "Premium Shelf" Zone
    cv2.rectangle(ghost_canvas, SHELF_ZONE[0], SHELF_ZONE[1], (0, 255, 255), 2)
    cv2.putText(ghost_canvas, "PREMIUM ITEM", (SHELF_ZONE[0][0], SHELF_ZONE[0][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # 3. The Logic Engine
    if results.pose_landmarks:
        # Calculate "Center of Mass" (Average of Hips)
        left_hip = results.pose_landmarks.landmark[23]
        right_hip = results.pose_landmarks.landmark[24]
        
        cx = int((left_hip.x + right_hip.x) / 2 * w)
        cy = int((left_hip.y + right_hip.y) / 2 * h)

        # Draw the Skeleton
        mp_drawing.draw_landmarks(
            ghost_canvas, 
            results.pose_landmarks, 
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
        )
        
        # Draw the "Tracking Point"
        cv2.circle(ghost_canvas, (cx, cy), 10, (255, 0, 255), -1)

        # CHECK: Are we inside the Zone?
        if is_in_zone(cx, cy, SHELF_ZONE):
            if not is_inside_zone:
                is_inside_zone = True
                entry_time = time.time()
            
            total_dwell_time = time.time() - entry_time
            
            if total_dwell_time > 5:
                customer_status = "HIGH INTEREST (BUYER?)"
                color = (0, 255, 0)
            elif total_dwell_time > 2:
                customer_status = "BROWSING"
                color = (0, 165, 255)
            else:
                customer_status = "ENTERED ZONE"
                color = (0, 0, 255)

            cv2.putText(ghost_canvas, f"{total_dwell_time:.1f}s", (cx + 20, cy), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        else:
            is_inside_zone = False
            customer_status = "PASSING"
            # Reset timer visualization (optional) if needed

    # 4. The Dashboard (HUD) - Now 'w' is definitely defined!
    cv2.rectangle(ghost_canvas, (0, 0), (w, 50), (30, 30, 30), -1)
    cv2.putText(ghost_canvas, f"STATUS: {customer_status}", (20, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow('Retail Ghost-Brain (Phase 2)', ghost_canvas)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()