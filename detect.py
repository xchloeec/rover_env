from ultralytics import YOLO
from picamera2 import Picamera2
import cv2

# Load the Pose model (n for Nano is best for Pi 5)
model = YOLO('yolov8n-pose.pt') 
# Replace 'yolov8n.pt' with your downloaded specialized model


picam2 = Picamera2()
# Configure for fast processing
picam2.configure(picam2.create_video_configuration(main={"format": "RGB888", "size": (640, 480)}))
picam2.start()

while True:
    frame = picam2.capture_array()
    results = model(frame, stream=True)
    
    for r in results:
        annotated_frame = r.plot()
        # Save a frame to check if it's working
        cv2.imwrite("rover_test.jpg", annotated_frame)

    # Break with Ctrl+C in terminal

while True:
    success, frame = cap.read()
    results = model(frame, stream=True)
    
    for r in results:
        # Get keypoints (x, y coordinates)
        if r.keypoints:
            # Keypoint 0 is the nose, 15/16 are ankles
            nose = r.keypoints.xy[0][0] 
            ankle = r.keypoints.xy[0][15]
            
            # Simple math: If nose Y is close to ankle Y, they are lying down
            if abs(nose[1] - ankle[1]) < 100: # Adjust pixels based on distance
                status = "Unconscious/Fallen"
                color = (0, 0, 255) # Red
            else:
                status = "Conscious/Standing"
                color = (0, 255, 0) # Green
                
            # Draw the status on the frame
            cv2.putText(frame, status, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)