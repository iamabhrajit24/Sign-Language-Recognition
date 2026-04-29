import copy
import csv
import os
import pyttsx3
import threading 
from collections import deque, Counter
import numpy as np
import cv2 as cv
import mediapipe as mp
from dotenv import load_dotenv

from slr.model.classifier import KeyPointClassifier
from slr.utils.args import get_args
from slr.utils.cvfpscalc import CvFpsCalc
from slr.utils.landmarks import draw_landmarks
from slr.utils.draw_debug import draw_bounding_rect
from slr.utils.pre_process import calc_bounding_rect, calc_landmark_list, pre_process_landmark
from slr.utils.logging import log_keypoints, get_dict_form_list

# --- CONFIGURATION ---
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# --- WORD SHORTCUTS (LEFT HAND MAPPING) ---
LEFT_HAND_WORDS = {
    "A": "Hello", "B": "Yes", "C": "No", "D": "Please",
    "E": "Thank you", "F": "Sorry", "G": "Good Morning",
    "H": "Help", "I": "I love you", "L": "Later",
    "O": "Okay", "S": "Stop", "W": "What", "Y": "Why"
}

def speak_text(text):
    def _speak():
        try:
            engine.say(text)
            engine.runAndWait()
        except: pass
    thread = threading.Thread(target=_speak)
    thread.start()

def main():
    load_dotenv()
    args = get_args()
    
    # --- SETUP ---
    # Try index 0 (default) or 1 if you have multiple cameras
    cap = cv.VideoCapture(args.device)
    
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=args.use_static_image_mode,
        max_num_hands=2,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence
    )

    keypoint_classifier = KeyPointClassifier()
    
    # Load Labels
    with open("slr/model/label.csv", encoding="utf-8-sig") as f:
        key_points = csv.reader(f)
        keypoint_classifier_labels = [row[0] for row in key_points]

    # Stabilization History
    history_length = 15
    point_history = deque(maxlen=history_length) 
    
    current_sentence = ""
    last_confirmed_term = "" 

    print("INFO: System Ready.")
    print("RIGHT HAND = Spelling | LEFT HAND = Word Shortcuts")

    while True:
        key = cv.waitKey(1)
        if key == 27: break
        elif key == ord('c'): current_sentence = ""
        elif key == ord('s'): speak_text(current_sentence)
        elif key == 32: current_sentence += " "
        elif key == 8: current_sentence = current_sentence[:-1]

        success, image = cap.read()
        if not success: 
            print("Ignoring empty camera frame.")
            continue

        image = cv.flip(image, 1) 
        debug_image = copy.deepcopy(image)
        
        # UI Bar
        h, w, c = debug_image.shape
        bottom_bar = np.ones((100, w, c), dtype=np.uint8) * 255
        
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = hands.process(image)
        image.flags.writeable = True

        detected_term = "" 

        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                
                hand_label = handedness.classification[0].label 
                
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                pre_processed_landmark_list = pre_process_landmark(landmark_list)

                # --- THE LEFT HAND MIRROR TRICK ---
                if hand_label == "Left":
                    for i in range(len(pre_processed_landmark_list)):
                        if i % 2 == 0: 
                            pre_processed_landmark_list[i] *= -1

                # Predict
                hand_sign_id = keypoint_classifier(pre_processed_landmark_list)

                # --- SAFETY CHECK ---
                if 0 <= hand_sign_id < len(keypoint_classifier_labels):
                    predicted_char = keypoint_classifier_labels[hand_sign_id]
                else:
                    predicted_char = "" 

                # --- DECISION LOGIC ---
                if predicted_char != "":
                    if hand_label == "Right":
                        detected_term = predicted_char 
                        color = (0, 0, 0)
                        mode_text = "Spelling"
                    else:
                        detected_term = LEFT_HAND_WORDS.get(predicted_char, "") 
                        if detected_term == "": detected_term = "..." 
                        color = (255, 0, 0) 
                        mode_text = "Word Shortcut"

                    # Draw Visuals
                    debug_image = draw_bounding_rect(debug_image, True, brect)
                    debug_image = draw_landmarks(debug_image, landmark_list)
                    
                    cv.putText(debug_image, f"{mode_text}: {detected_term}", (brect[0], brect[1] - 10),
                               cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv.LINE_AA)

                    # --- STABILIZATION ---
                    point_history.append(detected_term)
                    if len(point_history) == history_length:
                        most_common = Counter(point_history).most_common(1)[0]
                        if most_common[1] > (history_length * 0.8):
                            stable_term = most_common[0]
                            
                            if stable_term != last_confirmed_term and stable_term != "..." and stable_term != "":
                                if len(stable_term) > 1: 
                                    current_sentence += " " + stable_term + " "
                                else:
                                    current_sentence += stable_term
                                
                                last_confirmed_term = stable_term

        # --- UPDATE UI ---
        full_display = cv.vconcat([debug_image, bottom_bar])
        cv.putText(full_display, f"Sentence: {current_sentence}", (10, h + 50), 
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv.LINE_AA)
        cv.putText(full_display, "Right: Spell | Left: Shortcuts | 's': Speak", (10, h + 85), 
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1, cv.LINE_AA)

        cv.imshow("Smart SLR Dual-Mode", full_display)

    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()