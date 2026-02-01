import cv2

# Initialize the webcam (0 is usually the default camera)
cap = cv2.VideoCapture(0)

# Check if it opened correctly
if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

print("✅ Camera active! Press 'q' to quit.")

while True:
    # Read a frame from the camera
    success, frame = cap.read()
    
    if not success:
        print("❌ Failed to read frame.")
        break

    # Show the frame in a window
    cv2.imshow('Ghost Brain - Test', frame)

    # Listen for the 'q' key to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()