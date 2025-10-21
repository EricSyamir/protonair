import cv2
import numpy as np

# Initialize the video stream and the model
def initialize_rtmp_stream(rtmp_url):
    # Open the RTMP stream
    cap = cv2.VideoCapture(rtmp_url)
    
    if not cap.isOpened():
        raise ValueError("Unable to open RTMP stream. Check the URL.")
    
    # Load the pre-trained MobileNet SSD model
    net = cv2.dnn.readNetFromCaffe(
        'deploy.prototxt', 
        'mobilenet_iter_73000.caffemodel'
    )
    
    # Only keep detections for the 'person' class (15 in COCO dataset)
    CLASSES = ["person"]
    
    return cap, net, CLASSES

def process_frame(frame, net, CLASSES):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
    
    # Pass the blob through the network
    net.setInput(blob)
    detections = net.forward()
    
    human_count = 0
    
    # Loop over the detections
    for i in np.arange(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        # Filter out weak detections
        if confidence > 0.5:  # Confidence threshold
            idx = int(detections[0, 0, i, 1])
            
            # Only count 'person' class
            if idx == 15:  # COCO dataset 'person' class index
                human_count += 1
                
                # Draw bounding box (optional)
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                cv2.putText(frame, f"Person {human_count}", (startX, startY - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Display human count on frame
    cv2.putText(frame, f"Total Humans: {human_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    return frame, human_count

def main():
    # RTMP stream URL (replace with your actual RTMP URL)
    RTMP_URL = "rtmp://x.rtmp.youtube.com/live2/x8p0-xbhj-dgaz-qbe3-0613"

    try:
        cap, net, CLASSES = initialize_rtmp_stream(RTMP_URL)
        print("RTMP stream initialized successfully. Starting human tracking...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame. Reconnecting...")
                cap.release()
                cap, net, CLASSES = initialize_rtmp_stream(RTMP_URL)
                continue
            
            # Process the frame
            processed_frame, human_count = process_frame(frame, net, CLASSES)
            
            # Display the processed frame
            cv2.imshow("Human Tracking", processed_frame)
            
            # Print human count to console
            print(f"Humans detected: {human_count}")
            
            # Exit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"Error: {str(e)}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()