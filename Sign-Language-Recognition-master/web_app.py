import streamlit as st
import cv2 as cv
import mediapipe as mp
import numpy as np
import pyttsx3
import threading
from collections import deque, Counter
import csv
from slr.model.classifier import KeyPointClassifier
from slr.utils.pre_process import calc_bounding_rect, calc_landmark_list, pre_process_landmark
from slr.utils.landmarks import draw_landmarks
from slr.utils.draw_debug import draw_bounding_rect

st.set_page_config(page_title="Sign Language Translator", layout="wide")

st.markdown("""
<style>
    .main-title {font-size: 3rem; color: #4CAF50; text-align: center;}
    .sentence-box {
        padding: 20px; background-color: #f0f2f6; border-radius: 10px; 
        border-left: 5px solid #4CAF50; font-size: 24px; font-weight: bold; color: #333;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD RESOURCES ---
@st.cache_resource
def load_resources():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    )
    classifier = KeyPointClassifier()
    with open("slr/model/label.csv", encoding="utf-8-sig") as f:
        key_points = csv.reader(f)
        labels = [row[0] for row in key_points]
    return hands, classifier, labels

try:
    hands, keypoint_classifier, keypoint_classifier_labels = load_resources()
except Exception as e:
    st.error(f"Error loading resources: {e}")
    st.stop()

engine = pyttsx3.init()

def speak_text(text):
    def _speak():
        try:
            engine.say(text)
            engine.runAndWait()
        except: pass
    thread = threading.Thread(target=_speak)
    thread.start()

LEFT_HAND_WORDS = {
    "A": "Hello", "B": "Yes", "C": "No", "D": "Please",
    "E": "Thank you", "F": "Sorry", "G": "Good Morning",
    "H": "Help", "I": "I love you", "L": "Later",
    "O": "Okay", "S": "Stop", "W": "What", "Y": "Why"
}

# --- UI ---
st.markdown('<h1 class="main-title">🖐️ Sign Language AI</h1>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])
with col2:
    run = st.checkbox('Start Camera', value=False) # Default to False to prevent auto-crash
    clear_btn = st.button('Clear Sentence')
    speak_btn = st.button('Speak')
    sentence_placeholder = st.empty()

if 'sentence' not in st.session_state: st.session_state['sentence'] = ""
if clear_btn: st.session_state['sentence'] = ""
if speak_btn: speak_text(st.session_state['sentence'])

# --- MAIN LOOP ---
FRAME_WINDOW = col1.image([])

if run:
    cap = cv.VideoCapture(0)
    # Check if camera opened successfully
    if not cap.isOpened():
        st.error("⚠️ Camera could not be opened. It might be in use by another app (Zoom, Teams, or previous Python script). Please close them and uncheck/check 'Start Camera'.")
    else:
        # Lower resolution for speed
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)

        history_length = 15
        point_history = deque(maxlen=history_length)
        last_confirmed_term = ""
        frame_count = 0

        while run:
            ret, frame = cap.read()
            if not ret:
                st.warning("Frame read failed. Camera might have disconnected.")
                break
            
            frame = cv.flip(frame, 1)
            
            # Skip frames for performance (Every 2nd frame)
            frame_count += 1
            if frame_count % 2 != 0:
                FRAME_WINDOW.image(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
                continue

            debug_image = frame.copy()
            frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    hand_label = handedness.classification[0].label
                    
                    brect = calc_bounding_rect(debug_image, hand_landmarks)
                    debug_image = draw_bounding_rect(debug_image, True, brect)
                    debug_image = draw_landmarks(debug_image, calc_landmark_list(debug_image, hand_landmarks))

                    landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                    pre_processed_landmark_list = pre_process_landmark(landmark_list)

                    if hand_label == "Left":
                        for i in range(len(pre_processed_landmark_list)):
                            if i % 2 == 0: pre_processed_landmark_list[i] *= -1

                    hand_sign_id = keypoint_classifier(pre_processed_landmark_list)
                    
                    if 0 <= hand_sign_id < len(keypoint_classifier_labels):
                        predicted_char = keypoint_classifier_labels[hand_sign_id]
                        
                        if hand_label == "Right":
                            term = predicted_char
                            color = (0, 255, 0)
                        else:
                            term = LEFT_HAND_WORDS.get(predicted_char, "")
                            color = (255, 0, 0)
                        
                        cv.putText(debug_image, term, (brect[0], brect[1]-10), cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                        point_history.append(term)
                        if len(point_history) == history_length:
                            most_common = Counter(point_history).most_common(1)[0]
                            if most_common[1] > (history_length * 0.8):
                                stable_term = most_common[0]
                                if stable_term != last_confirmed_term and stable_term != "":
                                    if len(stable_term) > 1: st.session_state['sentence'] += " " + stable_term + " "
                                    else: st.session_state['sentence'] += stable_term
                                    last_confirmed_term = stable_term

            FRAME_WINDOW.image(cv.cvtColor(debug_image, cv.COLOR_BGR2RGB))
            sentence_placeholder.markdown(f'<div class="sentence-box">{st.session_state["sentence"]}</div>', unsafe_allow_html=True)

        cap.release()
else:
    st.info("Click 'Start Camera' to begin.")