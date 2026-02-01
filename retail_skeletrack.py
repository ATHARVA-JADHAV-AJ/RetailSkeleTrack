import cv2
import numpy as np
import csv
import math
import time
from datetime import datetime
from collections import defaultdict, deque
from ultralytics import YOLO
import mediapipe as mp

# --- CONFIGURATION ---
MODEL_PATH = 'yolov8n-pose.pt' 
CART_ZONE_RATIO = 0.85          # Bottom 15% of screen is the "Cart/Basket"
PATH_HISTORY_LENGTH = 100       # Store last 100 steps
GRIP_DIST_THRESHOLD = 0.15      # Sensitivity for Hand Grip
MAX_HANDS = 4

class RetailSkeleTrack:
    def __init__(self):
        """
        Initialize the Privacy-First Retail Engine.
        """
        print("⚡ Initializing RetailSkeleTrack Engine...")
        
        # 1. AI Models
        print("   > Loading YOLOv8-Pose (Body & ID)...")
        self.body_model = YOLO(MODEL_PATH)
        
        print("   > Loading MediaPipe Hands (Fine Interaction)...")
        self.mp_hands = mp.solutions.hands
        self.hands_inspector = self.mp_hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            max_num_hands=MAX_HANDS
        )
        
        # 2. Environment
        self.shelves = [] 
        self.cart_zone_y = 0
        
        # 3. Customer Memory (The "Privacy-Safe" Database)
        # We DO NOT store images. We store only ID and Vector Data.
        self.customer_db = defaultdict(lambda: {
            "entry_time": time.time(),
            "last_seen": time.time(),
            "path": [],                 # List of (x,y) coordinates
            "hand_state": "IDLE",       # IDLE -> GRABBED -> CARRYING
            "carrying_item": None,      # Item currently in hand
            "items_picked": [],         # History of picked items
            "dwell_start": 0,           # Timestamp when they started looking at a shelf
            "current_shelf_dwell": None,
            "total_dwell_time": defaultdict(float), # {ShelfName: Seconds}
            "color": (255, 255, 255)    # Visualization color
        })
        
        # 4. Data Persistence
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_buffer = [] 
        
        # 5. Skeleton Map (YOLO Format)
        self.BODY_CONNECTIONS = [
            (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), 
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)
        ]
        
        print("✅ System Ready.")

    def setup_environment(self, cap):
        """Phase 1: ROI Setup for Shelves."""
        print("\n--- STORE SETUP MODE ---")
        print("1. Draw shelf boxes. Press ENTER to confirm.")
        print("2. Press 'c' to Finish.")
        
        # Warmup
        for _ in range(5): cap.read()
        ret, frame = cap.read()
        if not ret: return
        
        h, w, _ = frame.shape
        self.cart_zone_y = int(h * CART_ZONE_RATIO)
        shelf_count = 1

        while True:
            roi = cv2.selectROI("RetailSkeleTrack Setup", frame, showCrosshair=True)
            x, y, w_box, h_box = map(int, roi)
            
            if w_box == 0 or h_box == 0: break
                
            shelf_name = input(f"Shelf #{shelf_count} Name: ") or f"Item_{shelf_count}"
            self.shelves.append({
                "name": shelf_name,
                "coords": (x, y, x + w_box, y + h_box),
                "color": (0, 255, 255)
            })
            
            # Visual Feedback
            cv2.rectangle(frame, (x, y), (x+w_box, y+h_box), (0, 255, 0), 2)
            cv2.putText(frame, shelf_name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            shelf_count += 1
            
        cv2.destroyAllWindows()
        cv2.waitKey(1) # Flush events
        print(f"✅ Setup Complete. Monitoring {len(self.shelves)} shelves.")

    def _calculate_gaze(self, nose, l_ear, r_ear):
        """Approximates where the person is looking."""
        # Midpoint of ears = center of head
        head_cx = (l_ear[0] + r_ear[0]) / 2
        head_cy = (l_ear[1] + r_ear[1]) / 2
        
        # Vector from Head Center -> Nose
        dx = (nose[0] - head_cx) * 5
        dy = (nose[1] - head_cy) * 5
        return (int(nose[0] + dx), int(nose[1] + dy))

    def _is_fist(self, hand_landmarks):
        """V18 Grip Logic: Distance based."""
        wrist = hand_landmarks.landmark[0]
        tips = [8, 12, 16, 20]
        avg_dist = 0
        for tip_idx in tips:
            tip = hand_landmarks.landmark[tip_idx]
            dist = math.sqrt((wrist.x - tip.x)**2 + (wrist.y - tip.y)**2)
            avg_dist += dist
        avg_dist /= 4
        return avg_dist < GRIP_DIST_THRESHOLD

    def process_logic(self, person_id, wrist_pos, is_fist, head_pos, feet_pos, frame_shape):
        """
        The Logic Core:
        1. Update Dwell Time
        2. Update Path
        3. Check Action (Pick -> Carry -> Drop)
        """
        customer = self.customer_db[person_id]
        cx, cy = wrist_pos
        
        # --- PATH TRACKING ---
        # Add foot position to path
        customer['path'].append(feet_pos)

        # --- DWELL TIME LOGIC ---
        # Are they looking at/near a shelf?
        in_shelf_zone = False
        for shelf in self.shelves:
            sx1, sy1, sx2, sy2 = shelf['coords']
            # Check if Head or Wrist is near shelf
            if (sx1 < cx < sx2 and sy1 < cy < sy2) or (sx1 < head_pos[0] < sx2):
                in_shelf_zone = True
                if customer['current_shelf_dwell'] != shelf['name']:
                    customer['current_shelf_dwell'] = shelf['name']
                    customer['dwell_start'] = time.time()
                
                # Update total time
                elapsed = time.time() - customer['dwell_start']
                customer['total_dwell_time'][shelf['name']] += (1/30) # approx per frame
                customer['dwell_start'] = time.time() # reset delta
        
        if not in_shelf_zone:
            customer['current_shelf_dwell'] = None

        # --- ACTION RECOGNITION (Finite State Machine) ---
        status_text = "BROWSING"
        status_color = (200, 200, 200)

        # STATE 1: PICK UP (Hand in Shelf + Fist)
        if customer['hand_state'] == "IDLE":
            for shelf in self.shelves:
                sx1, sy1, sx2, sy2 = shelf['coords']
                if sx1 < cx < sx2 and sy1 < cy < sy2:
                    if is_fist:
                        customer['hand_state'] = "CARRYING"
                        customer['carrying_item'] = shelf['name']
                        print(f"✊ ID {person_id}: GRABBED {shelf['name']}")

        # STATE 2: CARRYING (Hand must stay Closed)
        elif customer['hand_state'] == "CARRYING":
            status_text = f"HOLDING: {customer['carrying_item']}"
            status_color = (0, 0, 255)
            
            # Logic: Dropped Mid-Air?
            if not is_fist and cy < self.cart_zone_y:
                print(f"❌ ID {person_id}: DROPPED ITEM")
                customer['hand_state'] = "IDLE"
                customer['carrying_item'] = None
            
            # Logic: Dropped in Cart Zone? (Success)
            elif cy > self.cart_zone_y:
                if not is_fist:
                    item = customer['carrying_item']
                    customer['items_picked'].append(item)
                    print(f"💰 ID {person_id}: PURCHASED {item}")
                    customer['hand_state'] = "IDLE"
                    customer['carrying_item'] = None

        return status_text, status_color

    def save_data(self):
        """
        Data Persistence Layer.
        Saves the aggregated session data to CSV.
        """
        filename = f"RetailAnalytics_{self.session_id}.csv"
        print(f"\n💾 Saving Data to {filename}...")
        
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            # --- THE REQUESTED CSV COLUMNS ---
            writer.writerow([
                "Timestamp", "Person_ID", "Shelf_Visited", 
                "Dwell_Time_Seconds", "Items_Picked_Count", "Path_Coordinates_List"
            ])
            
            for pid, data in self.customer_db.items():
                # Find most visited shelf
                most_visited = "None"
                max_time = 0
                if data['total_dwell_time']:
                    most_visited = max(data['total_dwell_time'], key=data['total_dwell_time'].get)
                    max_time = data['total_dwell_time'][most_visited]

                # Downsample path to save space
                path_sample = data['path'][::10] if len(data['path']) > 10 else data['path']
                
                writer.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    pid,
                    most_visited,
                    f"{max_time:.2f}",
                    len(data['items_picked']),
                    str(path_sample)
                ])
        print("✅ Data Export Successful.")

    def run(self):
        """Main Privacy-First Loop"""
        cap = cv2.VideoCapture(0)
        self.setup_environment(cap)
        
        print("🟢 STARTING PRIVACY LOOP. Press 'x' to Stop & Save.")
        
        # --- PRIVACY LAYER START ---
        # No images are stored. Only vectors are processed.
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break
            
            h, w, _ = frame.shape
            annotated_frame = frame.copy()
            
            # 1. MediaPipe Hands (Priority Processing)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand_results = self.hands_inspector.process(frame_rgb)
            
            detected_hands = []
            if hand_results.multi_hand_landmarks:
                for hand_lms in hand_results.multi_hand_landmarks:
                    fist = self._is_fist(hand_lms)
                    wrist = hand_lms.landmark[0]
                    wx, wy = int(wrist.x * w), int(wrist.y * h)
                    detected_hands.append({"pos": (wx, wy), "is_fist": fist})

            # 2. YOLO Pose (Body & ID)
            results = self.body_model.track(frame, persist=True, verbose=False, conf=0.5)
            
            # Draw Zones
            cv2.line(annotated_frame, (0, self.cart_zone_y), (w, self.cart_zone_y), (0, 255, 0), 2)
            cv2.putText(annotated_frame, "CART ZONE", (10, self.cart_zone_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
            
            for shelf in self.shelves:
                sx1, sy1, sx2, sy2 = shelf['coords']
                cv2.rectangle(annotated_frame, (sx1, sy1), (sx2, sy2), shelf['color'], 2)
                cv2.putText(annotated_frame, shelf['name'], (sx1, sy1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, shelf['color'], 2)

            # 3. Processing & Visualization
            if results[0].boxes and results[0].keypoints:
                track_ids = results[0].boxes.id.int().cpu().tolist() if results[0].boxes.id is not None else []
                keypoints = results[0].keypoints.xy.cpu().numpy()
                
                for track_id, kps in zip(track_ids, keypoints):
                    customer = self.customer_db[track_id]
                    customer['last_seen'] = time.time()
                    
                    # Color Gen
                    if customer['color'] == (255, 255, 255):
                        customer['color'] = (np.random.randint(50, 255), np.random.randint(50, 255), np.random.randint(50, 255))

                    # Extract Key Landmarks
                    nose = (int(kps[0][0]), int(kps[0][1]))
                    l_ear = (int(kps[3][0]), int(kps[3][1]))
                    r_ear = (int(kps[4][0]), int(kps[4][1]))
                    l_ankle = (int(kps[15][0]), int(kps[15][1]))
                    r_ankle = (int(kps[16][0]), int(kps[16][1]))
                    
                    # Calc Feet Center (Path)
                    feet_pos = (0,0)
                    if l_ankle[0] > 0 and r_ankle[0] > 0:
                        feet_pos = (int((l_ankle[0]+r_ankle[0])/2), int((l_ankle[1]+r_ankle[1])/2))

                    # 1. Draw Path
                    if len(customer['path']) > 1:
                        # Draw last 20 points
                        pts = np.array(list(customer['path'])[-20:], np.int32).reshape((-1, 1, 2))
                        cv2.polylines(annotated_frame, [pts], False, customer['color'], 2)

                    # 2. Draw Gaze
                    if nose[0] > 0 and l_ear[0] > 0:
                        gaze_end = self._calculate_gaze(nose, l_ear, r_ear)
                        cv2.arrowedLine(annotated_frame, nose, gaze_end, (0, 255, 255), 2)

                    # 3. Hand Fusion Logic
                    # Match YOLO Wrist to MediaPipe Wrist
                    yolo_wrists = []
                    if kps[9][0] > 0: yolo_wrists.append((int(kps[9][0]), int(kps[9][1])))
                    if kps[10][0] > 0: yolo_wrists.append((int(kps[10][0]), int(kps[10][1])))
                    
                    active_hand = None
                    min_dist = 150
                    for d_hand in detected_hands:
                        dhx, dhy = d_hand["pos"]
                        for yx, yy in yolo_wrists:
                            dist = math.sqrt((dhx - yx)**2 + (dhy - yy)**2)
                            if dist < min_dist:
                                min_dist = dist
                                active_hand = d_hand
                    
                    status_text = "BROWSING"
                    status_color = (200, 200, 200)

                    if active_hand:
                        cx, cy = active_hand['pos']
                        is_fist = active_hand['is_fist']
                        
                        # EXECUTE LOGIC
                        status_text, status_color = self.process_logic(track_id, (cx, cy), is_fist, nose, feet_pos, (h, w))
                        
                        # Draw Hand
                        grip_col = (0, 0, 255) if is_fist else (0, 255, 0)
                        cv2.circle(annotated_frame, (cx, cy), 15, grip_col, -1)
                        if customer['hand_state'] == "CARRYING":
                             cv2.line(annotated_frame, (cx, cy), nose, (0,0,255), 3)

                    # Labels
                    hx, hy = nose
                    cv2.putText(annotated_frame, f"ID:{track_id}", (hx, hy-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, customer['color'], 2)
                    cv2.putText(annotated_frame, status_text, (hx, hy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
                    if customer['items_picked']:
                        cv2.putText(annotated_frame, f"CART: {len(customer['items_picked'])}", (hx, hy+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)

            cv2.imshow("RetailSkeleTrack (Admin View)", annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('x'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        self.save_data()

if __name__ == "__main__":
    app = RetailSkeleTrack()
    app.run()