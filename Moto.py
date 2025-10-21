import cv2
import mediapipe as mp
import numpy as np
import vgamepad as vg

# Initialize virtual gamepad
gamepad = vg.VX360Gamepad()

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Initialize video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open camera!")
    exit()

# Configuration
# For joystick (shoulder control)
MAX_LEAN_ANGLE = 45      # Degrees for full left/right lean
JOYSTICK_SMOOTHING = 0.2
JOYSTICK_DEADZONE = 0.1

# For triggers (hand height control)
TRIGGER_ACTIVATION_HEIGHT = 0.2  # Normalized height (0-1) above shoulder to start triggering
FULL_TRIGGER_HEIGHT = 0.5        # Normalized height for full trigger press
TRIGGER_SMOOTHING = 0.1

# State variables
smoothed_angle = 0.0
last_joystick_value = 0.0
left_trigger_value = 0.0
right_trigger_value = 0.0

def calculate_shoulder_angle(left_shoulder, right_shoulder):
    shoulder_vector = np.array([right_shoulder.x - left_shoulder.x, 
                               right_shoulder.y - left_shoulder.y])
    angle = np.degrees(np.arctan2(shoulder_vector[1], shoulder_vector[0]))
    return angle - 180 if angle > 90 else angle + 180 if angle < -90 else angle

def angle_to_joystick(angle):
    joystick_value = np.clip(angle / MAX_LEAN_ANGLE, -1.0, 1.0)
    return 0.0 if abs(joystick_value) < JOYSTICK_DEADZONE else joystick_value

def calculate_hand_height(hand, shoulder):
    # Returns normalized height (0-1) of hand relative to shoulder
    return max(0, (shoulder.y - hand.y) / FULL_TRIGGER_HEIGHT)

print("Starting enhanced shoulder-angle joystick with trigger controls")
print(f"Joystick: ±{MAX_LEAN_ANGLE}° = full left/right")
print(f"Triggers: Raise hands {TRIGGER_ACTIVATION_HEIGHT*100}% above shoulders to activate")
print("Right hand = R2, Left hand = L2")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        continue
    
    # Flip image horizontally for mirror effect
    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Process the image and detect pose
    results = pose.process(image_rgb)
    
    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        
        # Get key points
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        left_hand = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
        right_hand = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
        
        # Calculate joystick from shoulder angle
        raw_angle = calculate_shoulder_angle(left_shoulder, right_shoulder)
        smoothed_angle = JOYSTICK_SMOOTHING * smoothed_angle + (1 - JOYSTICK_SMOOTHING) * raw_angle
        joystick_value = angle_to_joystick(smoothed_angle)
        
        # Calculate triggers from hand height (CORRECTED VERSION)
        right_hand_height = calculate_hand_height(right_hand, right_shoulder)  # Right hand controls R2
        left_hand_height = calculate_hand_height(left_hand, left_shoulder)    # Left hand controls L2
        
        # Smooth trigger values
        right_trigger_value = TRIGGER_SMOOTHING * right_trigger_value + (1 - TRIGGER_SMOOTHING) * right_hand_height
        left_trigger_value = TRIGGER_SMOOTHING * left_trigger_value + (1 - TRIGGER_SMOOTHING) * left_hand_height
        
        # Clamp trigger values
        right_trigger_value = np.clip(right_trigger_value, 0.0, 1.0)
        left_trigger_value = np.clip(left_trigger_value, 0.0, 1.0)
        
        # Update virtual gamepad
        if abs(joystick_value - last_joystick_value) > 0.01:
            gamepad.left_joystick_float(x_value_float=joystick_value, y_value_float=0.0)
            last_joystick_value = joystick_value
        
        # CORRECTED TRIGGER ASSIGNMENTS
        gamepad.right_trigger_float(value_float=right_trigger_value)  # Right hand -> R2
        gamepad.left_trigger_float(value_float=left_trigger_value)   # Left hand -> L2
        gamepad.update()
        
        # Visualization
        # Draw shoulder landmarks and angle
        cv2.circle(image, (int(left_shoulder.x * image.shape[1]), int(left_shoulder.y * image.shape[0])), 
                   10, (0, 255, 255), -1)
        cv2.circle(image, (int(right_shoulder.x * image.shape[1]), int(right_shoulder.y * image.shape[0])), 
                   10, (0, 255, 255), -1)
        cv2.line(image, 
                (int(left_shoulder.x * image.shape[1]), int(left_shoulder.y * image.shape[0])),
                (int(right_shoulder.x * image.shape[1]), int(right_shoulder.y * image.shape[0])),
                (0, 255, 255), 2)
        
        # Draw hand landmarks and trigger indicators (with correct colors)
        # Left hand (L2) - Blue
        hand_radius = int(15 + 15 * left_trigger_value)
        cv2.circle(image, (int(left_hand.x * image.shape[1]), int(left_hand.y * image.shape[0])), 
                   hand_radius, (255, 0, 0), -1)
        # Right hand (R2) - Red
        hand_radius = int(15 + 15 * right_trigger_value)
        cv2.circle(image, (int(right_hand.x * image.shape[1]), int(right_hand.y * image.shape[0])), 
                   hand_radius, (0, 0, 255), -1)
        
        # Display info (with correct labels)
        cv2.putText(image, f"Joystick X: {joystick_value:.2f}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(image, f"L2 (Left Hand): {left_trigger_value:.2f}", (20, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(image, f"R2 (Right Hand): {right_trigger_value:.2f}", (20, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Draw joystick and trigger visualizations
        joystick_pos = int((joystick_value + 1) * image.shape[1] / 2)
        cv2.circle(image, (joystick_pos, image.shape[0] - 50), 20, (255, 255, 255), -1)
        
        # Left trigger bar (L2 - Blue)
        cv2.rectangle(image, (50, image.shape[0] - 50), 
                      (50 + int(100 * left_trigger_value), image.shape[0] - 30), 
                      (255, 0, 0), -1)
        # Right trigger bar (R2 - Red)
        cv2.rectangle(image, (image.shape[1] - 150, image.shape[0] - 50), 
                      (image.shape[1] - 150 + int(100 * right_trigger_value), image.shape[0] - 30), 
                      (0, 0, 255), -1)
    
    # Display the image
    cv2.imshow('Full Body Game Controller (Corrected Triggers)', image)
    
    # Exit on 'q' key
    if cv2.waitKey(5) & 0xFF == ord('q'):
        # Reset controls before exiting
        gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
        gamepad.left_trigger_float(value_float=0.0)
        gamepad.right_trigger_float(value_float=0.0)
        gamepad.update()
        break

# Clean up
gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
gamepad.left_trigger_float(value_float=0.0)
gamepad.right_trigger_float(value_float=0.0)
gamepad.update()
cap.release()
cv2.destroyAllWindows()