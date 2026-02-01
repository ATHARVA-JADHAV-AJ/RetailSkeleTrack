import cv2
import mediapipe as mp
import numpy as np
import math
import csv
import time
from datetime import datetime
from ultralytics import YOLO
from collections import defaultdict

# --- CONFIGURATION ---
CART_ZONE_HEIGHT = 150
MAX_HANDS = 4
GRIP_DIST_THRESHOLD = 0.15 # Simple distance-based grip (proven reliability)

# --- INITIALIZE ENGINES ---
print("⚡ Loading V18 CLEAN CORE ENGINE...")
# 1. Body Tracker
body_model = YOLO('yolov8n-pose.pt')

# 2. Hand Inspector
mp_hands = mp.solutions.hands
hands_inspector = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=MAX_HANDS
)

# Skeleton Map (Shoulders, Arms, Hips, Legs)
BODY_CONNECTIONS = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), 
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)
]

# --- MEMORY & LOGGING ---
customer_db = defaultdict(lambda: {
    "hand_state": "IDLE", 
    "carrying_item": None,
    "cart": [],
    "last_seen": 0,
    "color": (255, 255, 255)
})

movement_log = [] 
session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
movement_csv_name = f"Movement_Log_{session_id}.csv"
summary_csv_name = f"Purchase_Summary_{session_id}.csv"

def setup_shelves(cap):
    """Dynamic Shelf Setup"""
    print("📸 SETUP: Draw Shelves. Press Enter to save. Press 'c' to finish.")
    for i in range(5): cap.read()
    ret, frame = cap.read()
    if not ret: return []
    shelves = []
    shelf_id = 1
    
    while True:
        roi = cv2.selectROI("SETUP", frame, showCrosshair=True)
        x, y, w, h = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
        if w==0 or h==0: break
        
        name = input(f"Shelf {shelf_id} Name: ") or f"Item_{shelf_id}"
        shelves.append({"name": name, "coords": (x,y,x+w,y+h), "color": (0,255,255)})
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        shelf_id += 1
    
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return shelves

def is_fist_closed(hand_landmarks):
    """
    Simple, Robust Grip Logic.
    Calculates average distance of finger tips to wrist.
    """
    wrist = hand_landmarks.landmark[0]
    tips = [8, 12, 16, 20]
    avg_dist = 0
    for tip_idx in tips:
        tip = hand_landmarks.landmark[tip_idx]
        dist = math.sqrt((wrist.x - tip.x)**2 + (wrist.y - tip.y)**2)
        avg_dist += dist
    avg_dist /= 4
    return avg_dist < GRIP_DIST_THRESHOLD

def draw_full_body_skeleton(img, keypoints, color):
    """Draws the Full Body Stick Figure (V14 Style)"""
    for start_idx, end_idx in BODY_CONNECTIONS:
        # Check confidence (YOLO returns 0 if not found)
        x1, y1 = int(keypoints[start_idx][0]), int(keypoints[start_idx][1])
        x2, y2 = int(keypoints[end_idx][0]), int(keypoints[end_idx][1])
        
        if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
            cv2.line(img, (x1, y1), (x2, y2), color, 2)
            cv2.circle(img, (x1, y1), 4, color, -1)
            cv2.circle(img, (x2, y2), 4, color, -1)

# --- MAIN EXECUTION ---
cap = cv2.VideoCapture(0)
defined_shelves = setup_shelves(cap)
if not defined_shelves:
    defined_shelves = [{"name": "Demo", "coords": (100,100,300,300), "color": (0,255,255)}]

print("🟢 SYSTEM LIVE. Press 'x' to STOP and SAVE data.")

window_name = 'Retail Brain V18 (Clean Core)'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    h, w, _ = frame.shape
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    
    # 1. MEDIA PIPE (Hands - Simple Mode)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hand_results = hands_inspector.process(frame_rgb)
    
    detected_hands = []
    if hand_results.multi_hand_landmarks:
        for hand_lms in hand_results.multi_hand_landmarks:
            fist = is_fist_closed(hand_lms)
            wrist = hand_lms.landmark[0]
            wx, wy = int(wrist.x * w), int(wrist.y * h)
            detected_hands.append({"pos": (wx, wy), "is_fist": fist})

    # 2. YOLO (Body - Full Skeleton)
    pose_results = body_model.track(frame, persist=True, verbose=False, conf=0.5)
    
    overlay = frame.copy()
    
    # Draw Environment
    for shelf in defined_shelves:
        sx1, sy1, sx2, sy2 = shelf["coords"]
        cv2.rectangle(overlay, (sx1,sy1), (sx2,sy2), shelf["color"], 2)
        cv2.putText(overlay, shelf["name"], (sx1, sy1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, shelf["color"], 2)
    
    cv2.line(overlay, (0, h-CART_ZONE_HEIGHT), (w, h-CART_ZONE_HEIGHT), (0,255,0), 2)
    cv2.putText(overlay, "CHECKOUT ZONE", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # 3. FUSION & LOGIC
    if pose_results[0].boxes and pose_results[0].keypoints:
        boxes = pose_results[0].boxes.xywh.cpu()
        track_ids = pose_results[0].boxes.id.int().cpu().tolist() if pose_results[0].boxes.id is not None else []
        keypoints = pose_results[0].keypoints.xy.cpu().numpy()

        for box, track_id, kp in zip(boxes, track_ids, keypoints):
            person = customer_db[track_id]
            person["last_seen"] = time.time()
            
            # Generate Color
            if person["color"] == (255, 255, 255):
                person["color"] = (np.random.randint(50, 255), np.random.randint(50, 255), np.random.randint(50, 255))
            
            # --- DRAW FULL BODY SKELETON (Restored) ---
            draw_full_body_skeleton(overlay, kp, person["color"])
            
            # Match Hand to Body
            hx, hy = int(kp[0][0]), int(kp[0][1]) # Head pos
            yolo_wrists = []
            if kp[9][0] > 0: yolo_wrists.append((int(kp[9][0]), int(kp[9][1])))
            if kp[10][0] > 0: yolo_wrists.append((int(kp[10][0]), int(kp[10][1])))
            
            active_hand_data = None
            min_dist = 150
            
            for d_hand in detected_hands:
                mhx, mhy = d_hand["pos"]
                for yx, yy in yolo_wrists:
                    dist = math.sqrt((mhx - yx)**2 + (mhy - yy)**2)
                    if dist < min_dist:
                        min_dist = dist
                        active_hand_data = d_hand
            
            # --- ACTION LOGIC ---
            status_text = "IDLE"
            status_color = (200, 200, 200)

            if active_hand_data:
                cx, cy = active_hand_data["pos"]
                is_fist = active_hand_data["is_fist"]
                
                # Simple Hand Visuals (No messy joints, just grip status)
                grip_col = (0,0,255) if is_fist else (0,255,0)
                cv2.circle(overlay, (cx, cy), 15, grip_col, -1)
                
                # Connection Line to Body
                cv2.line(overlay, (cx, cy), (hx, hy), person["color"], 1)

                # State Machine
                if person["hand_state"] == "IDLE":
                    for shelf in defined_shelves:
                        sx1, sy1, sx2, sy2 = shelf["coords"]
                        if sx1 < cx < sx2 and sy1 < cy < sy2:
                            if is_fist:
                                person["hand_state"] = "CARRYING"
                                person["carrying_item"] = shelf["name"]
                                print(f"ID {track_id}: GRABBED {shelf['name']}")

                elif person["hand_state"] == "CARRYING":
                    status_text = f"HOLDING: {person['carrying_item']}"
                    status_color = (0, 0, 255)
                    # Thicker line when holding
                    cv2.line(overlay, (cx, cy), (hx, hy), (0,0,255), 3)

                    if not is_fist and cy < (h - CART_ZONE_HEIGHT):
                        person["hand_state"] = "IDLE"
                        person["carrying_item"] = None
                        print(f"ID {track_id}: DROPPED ITEM")
                    elif cy > (h - CART_ZONE_HEIGHT):
                        if not is_fist:
                            person["cart"].append(person["carrying_item"])
                            print(f"ID {track_id}: BOUGHT {person['carrying_item']}")
                            person["hand_state"] = "IDLE"
                            person["carrying_item"] = None

            # --- LOGGING ---
            movement_log.append([
                timestamp, track_id, hx, hy, 
                person["hand_state"], 
                person["carrying_item"] if person["carrying_item"] else "None",
                len(person["cart"])
            ])

            # Labels
            cv2.putText(overlay, f"ID:{track_id}", (hx, hy-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, person["color"], 2)
            cv2.putText(overlay, status_text, (hx, hy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
            if len(person['cart']) > 0:
                 cv2.putText(overlay, f"CART: {len(person['cart'])}", (hx, hy+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

    cv2.imshow(window_name, overlay)
    
    # --- STOP TRIGGER (Press 'x') ---
    if cv2.waitKey(1) & 0xFF == ord('x'):
        print("🛑 STOP SIGNAL RECEIVED (User pressed 'x').")
        break

cap.release()
cv2.destroyAllWindows()

# --- DATA DUMP ---
print("💾 Saving All Data Logs...")

# 1. Summary
with open(summary_csv_name, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Customer ID", "Total Items", "Receipt"])
    for cid, data in customer_db.items():
        writer.writerow([cid, len(data['cart']), ", ".join(data['cart'])])

# 2. Detailed Movement
with open(movement_csv_name, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Timestamp", "PersonID", "Head_X", "Head_Y", "State", "Holding", "CartSize"])
    writer.writerows(movement_log)

print(f"✅ Data Saved Successfully:\n   1. {summary_csv_name}\n   2. {movement_csv_name}")