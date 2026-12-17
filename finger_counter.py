import cv2
import mediapipe as mp
import time

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options = BaseOptions(
        model_asset_path = "hand_landmarker.task"
    ),
    running_mode =
    
    RunningMode.VIDEO,
    num_hands = 2
)

finger_tips = [4, 8, 12, 16, 20]
finger_pips = [3, 6, 10, 14, 18]

def count_fingers(hand_landmarks, handedness):
    fingers = []
    
    if handedness == "Right":
        fingers.append(
            hand_landmarks[4].x < hand_landmarks[3].x
        )
    else:
        fingers.append(
            hand_landmarks[4].x > hand_landmarks[3].x
        )
        
    for tip, pip in zip(finger_tips[1:], finger_pips[1:]):
        fingers.append(
            hand_landmarks[tip].y < hand_landmarks[pip].y
        )
        
    return sum(fingers)

cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as detector:
    
    while cap.isOpened():
        
        success, frame = cap.read()
        
        
        if not success:
            break
            
        # frame = cv2.flip(frame)
        
        
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )
        
        mp_image = mp.Image(
            image_format = mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        
        timestamp = int(time.time()*1000)
        
        result = detector.detect_for_video(
            mp_image, timestamp
        )

        total_fingers = 0
        
        if result.hand_landmarks:
            
            for i, landmarks in enumerate(result.hand_landmarks):
                
                hand = result.handedness[i][0].category_name
                
                count = count_fingers(landmarks, hand)
                
                total_fingers += count
                
                h, w, _ = frame.shape
                
                for point in landmarks:
                    
                    cx = int(point.x*w)
                    cy = int(point.y*h)
                    
                    cv2.circle(
                        frame, (cx, cy), 5,
                        (0, 255, 0), -1
                    )
        
        cv2.rectangle(
            frame, (10, 10), (350, 100),
            (30, 30, 30), -1
        )
        
        cv2.putText(
            frame, 
            f"Fingers: {total_fingers}",
            
            (25, 70),
            cv2.FONT_HERSHEY_COMPLEX,
            1.3,
            (0, 255, 0),
            3
        )
        
        cv2.imshow("Finger Counter", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
cap.release()
cv2.destroyAllWindows()
        