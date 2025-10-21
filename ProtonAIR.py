import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
import pygame
import time
import random
from pygame.locals import *
import mediapipe as mp
from collections import deque

# Initialize pygame
pygame.init()
screen_width, screen_height = 1280, 720
screen = pygame.display.set_mode((screen_width, screen_height))
pygame.display.set_caption("Proton Air AI Dashboard")

# Colors and fonts
WHITE, BLACK = (255,255,255), (0,0,0)
RED, GREEN, BLUE = (255,0,0), (0,255,0), (0,0,255)
YELLOW, ORANGE = (255,255,0), (255,165,0)
font_large = pygame.font.SysFont('Arial', 32)
font_medium = pygame.font.SysFont('Arial', 24)
font_small = pygame.font.SysFont('Arial', 18)

# Initialize dlib for microsleep detection
dlib_detector = dlib.get_frontal_face_detector()
dlib_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
(lStart, lEnd) = (42, 48)  # Left eye landmarks
(rStart, rEnd) = (36, 42)  # Right eye landmarks

# Microsleep detection constants
EYE_AR_THRESH = 0.25
FPS = 30
MICROSLEEP_SECONDS = 1
CONSECUTIVE_FRAMES = int(FPS * MICROSLEEP_SECONDS)

# Initialize MediaPipe for other features
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# System state with stabilization
class StabilizedValue:
    def __init__(self, update_interval=3):
        self.value = None
        self.last_update = 0
        self.update_interval = update_interval
        self.candidate_values = []
    
    def update(self, new_value):
        current_time = time.time()
        self.candidate_values.append(new_value)
        
        if current_time - self.last_update >= self.update_interval:
            if self.candidate_values:
                self.value = max(set(self.candidate_values), key=self.candidate_values.count)
                self.candidate_values = []
                self.last_update = current_time
        return self.value

# Stabilized outputs
current_mood = StabilizedValue()
drowsiness_level = StabilizedValue()
occupancy_status = StabilizedValue()
seat_position = StabilizedValue()
mirror_position = StabilizedValue()
gesture_command = StabilizedValue(update_interval=1)

# Alert system
alert_message = ""
last_alert_time = 0
ALARM_ON = False
microsleep_counter = 0

# Mood options
mood_labels = ['Happy', 'Neutral', 'Focused', 'Tired']

# Video capture
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Initialize MediaPipe detectors
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

def eye_aspect_ratio(eye):
    """Calculate eye aspect ratio using dlib landmarks"""
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def detect_microsleep(frame):
    """Enhanced microsleep detection using dlib"""
    global microsleep_counter, ALARM_ON
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = dlib_detector(gray, 0)
    
    for rect in rects:
        shape = dlib_predictor(gray, rect)
        shape = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])
        
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0
        
        if ear < EYE_AR_THRESH:
            microsleep_counter += 1
            if microsleep_counter >= CONSECUTIVE_FRAMES and not ALARM_ON:
                ALARM_ON = True
                return True, ear
        else:
            microsleep_counter = 0
            ALARM_ON = False
    
    return False, 0

def detect_mood(face_roi):
    """Simplified mood detection"""
    return random.choice(mood_labels)

def detect_hand_gesture(hand_landmarks):
    """Detect basic hand gestures"""
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    
    thumb_index_dist = np.linalg.norm(
        np.array([thumb_tip.x, thumb_tip.y]) - 
        np.array([index_tip.x, index_tip.y])
    )
    
    if thumb_index_dist < 0.05:
        return "Volume Up" if index_tip.y < thumb_tip.y else "Volume Down"
    return "None"

def adjust_seat_mirror(face_landmarks):
    """Adjust seat and mirror based on face position"""
    nose_tip = face_landmarks.landmark[4]
    if nose_tip.y < 0.4:
        return "High", "High"
    elif nose_tip.y > 0.6:
        return "Low", "Low"
    return "Standard", "Standard"

def play_alert_sound():
    """Play alert sound"""
    try:
        alert_sound = pygame.mixer.Sound('alert.wav')
        alert_sound.play()
    except:
        pass

def draw_dashboard():
    """Render the dashboard interface"""
    screen.fill(BLACK)
    
    # Camera view (right side)
    if camera_surface:
        screen.blit(camera_surface, (screen_width - 640, 0))
    
    # Dashboard panel (left side)
    panel_rect = pygame.Rect(0, 0, screen_width - 640, screen_height)
    pygame.draw.rect(screen, (30, 30, 30), panel_rect)
    
    # Header
    pygame.draw.rect(screen, (0, 100, 200), (0, 0, panel_rect.width, 60))
    screen.blit(font_large.render("PROTON AIR AI SYSTEM", True, WHITE), (20, 15))
    
    # Driver status
    pygame.draw.rect(screen, (50, 50, 50), (20, 80, panel_rect.width-40, 180))
    screen.blit(font_medium.render("DRIVER STATUS", True, WHITE), (30, 85))
    
    mood_color = (GREEN if current_mood.value == "Happy" else
                 BLUE if current_mood.value == "Neutral" else
                 YELLOW if current_mood.value == "Focused" else
                 RED)
    screen.blit(font_medium.render(f"Mood: {current_mood.value}", True, mood_color), (30, 120))
    
    drowsiness_color = (RED if drowsiness_level.value > 70 else
                       YELLOW if drowsiness_level.value > 30 else
                       GREEN)
    screen.blit(font_medium.render(f"Drowsiness: {drowsiness_level.value}%", True, drowsiness_color), (30, 160))
    
    # Microsleep warning
    if ALARM_ON:
        screen.blit(font_medium.render("MICROSLEEP DETECTED!", True, RED), (30, 200))
    
    # Vehicle status
    pygame.draw.rect(screen, (50, 50, 50), (20, 280, panel_rect.width-40, 180))
    screen.blit(font_medium.render("VEHICLE STATUS", True, WHITE), (30, 285))
    screen.blit(font_medium.render(f"Occupancy: {occupancy_status.value}", True, WHITE), (30, 320))
    screen.blit(font_medium.render(f"Seat: {seat_position.value}", True, WHITE), (30, 360))
    screen.blit(font_medium.render(f"Mirror: {mirror_position.value}", True, WHITE), (30, 400))
    
    # Gesture status
    pygame.draw.rect(screen, (50, 50, 50), (20, 480, panel_rect.width-40, 60))
    screen.blit(font_medium.render(f"Command: {gesture_command.value}", True, BLUE), (30, 495))
    
    pygame.display.flip()

# Main loop
system_active = True
sign_language_mode = False

while system_active:
    ret, frame = cap.read()
    if not ret:
        continue
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Microsleep detection with dlib
    microsleep_detected, ear = detect_microsleep(frame)
    if microsleep_detected:
        alert_message = "MICROSLEEP DETECTED!"
        last_alert_time = time.time()
        play_alert_sound()
        drowsiness_level.update(100)  # Max drowsiness when microsleep detected
    else:
        drowsiness_level.update(min(100, microsleep_counter * 3))
    
    # Process frame with MediaPipe for other features
    face_results = face_mesh.process(rgb_frame)
    hand_results = hands.process(rgb_frame)
    
    # Face detection for mood and adjustments
    if face_results.multi_face_landmarks:
        for face_landmarks in face_results.multi_face_landmarks:
            landmarks = face_landmarks.landmark
            
            # Extract face ROI for mood detection
            h, w = frame.shape[:2]
            x_coords = [int(lm.x * w) for lm in landmarks]
            y_coords = [int(lm.y * h) for lm in landmarks]
            face_roi = frame[max(0, min(y_coords)-20):min(h, max(y_coords)+20),
                           max(0, min(x_coords)-20):min(w, max(x_coords)+20)]
            
            # Mood detection
            current_mood.update(detect_mood(face_roi))
            
            # Seat/mirror adjustment
            seat_pos, mirror_pos = adjust_seat_mirror(face_landmarks)
            seat_position.update(seat_pos)
            mirror_position.update(mirror_pos)
    
    # Hand gesture detection
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            gesture = detect_hand_gesture(hand_landmarks)
            if gesture != "None":
                gesture_command.update(gesture)
    
    # Occupancy detection
    occupancy_status.update(
        f"{len(face_results.multi_face_landmarks)} Occupants" 
        if face_results.multi_face_landmarks 
        else "No Occupant"
    )
    
    # Convert frame for display
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = np.rot90(frame)
    camera_surface = pygame.transform.scale(pygame.surfarray.make_surface(frame), (640, 480))
    
    # Handle events
    for event in pygame.event.get():
        if event.type == QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
            system_active = False
        elif event.type == KEYDOWN and event.key == K_s:
            sign_language_mode = not sign_language_mode
            alert_message = "SIGN LANGUAGE MODE" if sign_language_mode else "STANDARD MODE"
            last_alert_time = time.time()
    
    draw_dashboard()
    pygame.time.delay(30)

# Cleanup
cap.release()
cv2.destroyAllWindows()
pygame.quit()