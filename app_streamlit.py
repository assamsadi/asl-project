import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os
import time
from textblob import TextBlob
from gtts import gTTS
import base64

# ══════════════════════════════════════════════════════════════════
# ✅ CONFIGURATION & STYLE (COPIE DE APP.PY)
# ══════════════════════════════════════════════════════════════════
st.set_page_config(page_title="ASL Vision Pro", layout="wide", page_icon="🤟")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;700&display=swap');
    
    .stApp {
        background: radial-gradient(circle at top right, #1a1f35, #080a0f) !important;
        color: white !important;
        font-family: 'Outfit', sans-serif !important;
    }
    
    .main-title {
        background: linear-gradient(90deg, #00FF64, #00D1FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        margin-top: -60px;
        padding: 20px;
    }
    
    [data-testid="stImage"] img {
        border: 4px solid #00FF64 !important;
        border-radius: 20px !important;
        box-shadow: 0 0 30px rgba(0, 255, 100, 0.3) !important;
    }
    
    .info-card {
        background: rgba(255, 255, 255, 0.05) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 15px;
        padding: 20px;
        margin-bottom: 20px;
    }

    .prediction-value {
        color: #00FF64 !important;
        font-size: 5rem !important;
        font-weight: 900 !important;
        text-align: center;
        margin: 0;
    }
    
    .history-scroll {
        background: rgba(0, 0, 0, 0.3) !important;
        border-radius: 10px;
        padding: 10px;
        height: 300px;
        overflow-y: auto;
        border: 1px solid rgba(0, 209, 255, 0.2);
    }
    
    .history-entry {
        padding: 8px;
        border-bottom: 1px solid rgba(255,255,255,0.05);
        color: #ccd0d6;
    }

    .stSlider label, .stRadio label, .stToggle label {
        color: white !important;
        font-weight: bold !important;
    }
    </style>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# ✅ LOGIQUE IDENTIQUE À APP.PY
# ══════════════════════════════════════════════════════════════════

@st.cache_resource
def load_my_model():
    for path in ['models/asl_finetuned', 'models/asl_finetuned.h5']:
        if os.path.exists(path):
            return tf.keras.models.load_model(path)
    return None

model = load_my_model()
class_names = [chr(i) for i in range(65, 91)] + ['del', 'nothing', 'space']

def speak(text):
    if text.strip():
        try:
            tts = gTTS(text=text, lang='en')
            tts.save("speech.mp3")
            with open("speech.mp3", "rb") as f:
                data = f.read()
                b64 = base64.b64encode(data).decode()
                st.markdown(f'<audio src="data:audio/mp3;base64,{b64}" autoplay></audio>', unsafe_allow_html=True)
        except: pass

def get_word_meaning(word):
    definitions = {
        "HELLO": "A common greeting used to begin a conversation.",
        "THANK": "To express gratitude to someone.",
        "YOU": "The person that the speaker is addressing.",
        "WATER": "A clear, colorless, odorless liquid essential for life.",
        "FOOD": "Any nutritious substance that people or animals eat."
    }
    return definitions.get(word.upper(), "Signification disponible pour les mots courants.")

st.markdown('<h1 class="main-title">🤟 ASL VISION PRO</h1>', unsafe_allow_html=True)

if 'current_text' not in st.session_state: st.session_state.current_text = ""
if 'sentence' not in st.session_state: st.session_state.sentence = ""
if 'history' not in st.session_state: st.session_state.history = []
if 'last_pred' not in st.session_state: st.session_state.last_pred = ""
if 'last_time' not in st.session_state: st.session_state.last_time = time.time()
if 'pred_buffer' not in st.session_state: st.session_state.pred_buffer = []

def get_stable_prediction(new_probs):
    st.session_state.pred_buffer.append(new_probs)
    if len(st.session_state.pred_buffer) > 10:
        st.session_state.pred_buffer.pop(0)
    avg_probs = np.mean(st.session_state.pred_buffer, axis=0)
    idx = np.argmax(avg_probs)
    return class_names[idx], np.max(avg_probs)

col_left, col_mid, col_right = st.columns([1, 2, 1])

with col_left:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("### ⚙️ Paramètres")
    mode = st.radio("Mode de Reconnaissance", ["Lettre unique", "Former des Mots", "Former des Phrases"])
    use_audio = st.toggle("Synthèse Vocale (TTS)", value=True)
    min_conf = st.slider("Seuil de Confiance", 50, 95, 85) / 100
    if st.button("🗑️ Réinitialiser Tout", use_container_width=True):
        st.session_state.current_text = ""
        st.session_state.sentence = ""
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center; color:#a0a8b5; margin:0;">DERNIER SIGNE</p>', unsafe_allow_html=True)
    pred_label = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center; color:#a0a8b5; margin:0;">PRÉCISION</p>', unsafe_allow_html=True)
    conf_bar = st.progress(0)
    conf_text = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

with col_mid:
    st.markdown('<div class="info-card" style="padding:10px; border:4px solid #00FF64; border-radius:20px;">', unsafe_allow_html=True)
    run_cam = st.toggle("🎥 Activer la Caméra", value=True)
    video_feed = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-card" style="margin-top:20px;">', unsafe_allow_html=True)
    st.markdown("### 📝 Traduction")
    display_text = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("### 📖 Signification")
    meaning_box = st.empty()
    meaning_box.info("En attente d'un mot complet...")
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("### 📜 Historique")
    history_placeholder = st.empty()
    
    def update_history():
        h_html = '<div class="history-scroll">'
        for item in reversed(st.session_state.history):
            h_html += f'<div class="history-entry">🔹 {item}</div>'
        h_html += '</div>'
        history_placeholder.markdown(h_html, unsafe_allow_html=True)
    
    update_history()
    st.markdown('</div>', unsafe_allow_html=True)

if run_cam and model is not None:
    cap = cv2.VideoCapture(0)
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

    while run_cam:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        letter = "..."
        prob = 0.0

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]
            x_ = [l.x * w for l in lm.landmark]
            y_ = [l.y * h for l in lm.landmark]
            x1, y1, x2, y2 = int(min(x_)), int(min(y_)), int(max(x_)), int(max(y_))
            
            padding = 80
            side = max(x2-x1, y2-y1) + padding
            cx, cy = (x1+x2)//2, (y1+y2)//2
            nx1, ny1 = max(0, cx-side//2), max(0, cy-side//2)
            nx2, ny2 = min(w, nx1 + side), min(h, ny1 + side)
            if nx2 == w: nx1 = max(0, nx2 - side)
            if ny2 == h: ny1 = max(0, ny2 - side)
            
            crop = frame[ny1:ny2, nx1:nx2]
            if crop.size > 0:
                cv2.rectangle(frame, (nx1, ny1), (nx2, ny2), (0, 255, 100), 3)
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(crop_rgb, (224, 224))
                img_preprocessed = preprocess_input(img_resized.astype(np.float32))
                
                pred = model.predict(np.expand_dims(img_preprocessed, 0), verbose=0)[0]
                letter, prob = get_stable_prediction(pred)

                if prob > min_conf:
                    current_time = time.time()
                    can_add = False
                    if letter != 'nothing':
                        if letter != st.session_state.last_pred:
                            can_add = True
                        elif current_time - st.session_state.last_time > 3.0:
                            can_add = True

                    if can_add:
                        if letter == 'space':
                            if (mode == "Former des Phrases" or mode == "Former des Mots") and st.session_state.current_text:
                                corrected = str(TextBlob(st.session_state.current_text.lower()).correct()).upper()
                                meaning = get_word_meaning(corrected)
                                meaning_box.success(f"**{corrected}**: {meaning}")
                                st.session_state.sentence += corrected + " "
                                st.session_state.history.append(f"Mot: {corrected}")
                                update_history()
                                if use_audio: speak(corrected)
                                st.session_state.current_text = ""
                        elif letter == 'del':
                            st.session_state.current_text = st.session_state.current_text[:-1]
                        else:
                            st.session_state.current_text += letter
                            if use_audio: 
                                precision_msg = f"{letter}, precision {int(prob*100)} percent"
                                speak(precision_msg)
                        st.session_state.last_pred = letter
                        st.session_state.last_time = current_time
                
                if letter == 'nothing' or prob < 0.3:
                    st.session_state.last_pred = ""

        video_feed.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pred_label.markdown(f'<p class="prediction-value">{letter}</p>', unsafe_allow_html=True)
        conf_bar.progress(float(prob))
        conf_text.markdown(f"Précision: **{prob*100:.1f}%**")
        
        if mode == "Former des Phrases":
            display_text.success(f"Phrase : **{st.session_state.sentence}** | Mot: {st.session_state.current_text}")
        else:
            display_text.info(f"Texte : **{st.session_state.current_text}**")

    cap.release()