import cv2
from ultralytics import YOLO
from flask import Flask, Response

# 1. Initialize Flask and YOLO
app = Flask(__name__)
model = YOLO('yolov8n.pt') # Use Nano for speed
cap = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Run YOLO on the frame (smaller imgsz = faster stream)
        results = model(frame, imgsz=320, conf=0.4)
        
        # Draw the boxes on the frame
        annotated_frame = results[0].plot()
        
        # Encode the frame as JPEG for the web stream
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def video_feed():
    # This route serves the live video stream
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    # Start the server on port 5000
    app.run(host='0.0.0.0', port=5000, threaded=True)
