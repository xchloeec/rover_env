from ultralytics import YOLO
from picamera2 import Picamera2
import cv2
import numpy as np

# Load pose model
model = YOLO("yolov8n-pose.pt")

# Setup Picamera2
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"format": "RGB888", "size": (640, 480)}
)
picam2.configure(config)
picam2.start()

saved_test_frame = False

try:
    while True:
        # Capture frame from Pi camera
        frame = picam2.capture_array()

        # Run pose inference
        results = model(frame, verbose=False)

        # Start with original frame
        annotated_frame = frame.copy()

        for r in results:
            # Draw YOLO annotations
            annotated_frame = r.plot()

            # Check if keypoints exist
            if r.keypoints is not None and len(r.keypoints.xy) > 0:
                # First detected person
                person_kpts = r.keypoints.xy[0].cpu().numpy()

                # COCO keypoint indices:
                # 0 = nose, 15 = left ankle, 16 = right ankle
                nose = person_kpts[0]
                left_ankle = person_kpts[15]
                right_ankle = person_kpts[16]

                # Use lower ankle as body bottom estimate
                ankle_y = max(left_ankle[1], right_ankle[1])

                # Simple experimental rule
                if abs(nose[1] - ankle_y) < 100:
                    status = "Unconscious / Fallen"
                    color = (0, 0, 255)
                else:
                    status = "Conscious / Standing"
                    color = (0, 255, 0)

                cv2.putText(
                    annotated_frame,
                    status,
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    color,
                    2
                )

        # Save only once for testing
        if not saved_test_frame:
            cv2.imwrite("rover_test.jpg", annotated_frame)
            saved_test_frame = True

        # Show live window
        cv2.imshow("Pose Detection", annotated_frame)

        # Press q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    picam2.stop()
    cv2.destroyAllWindows()