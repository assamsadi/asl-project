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
# ✅ OPTIMIZED TACTICAL BLUE LAYOUT
# ══════════════════════════════════════════════════════════════════
st.set_page_config(page_title="SIGHT_NEURAL Pro", layout="wide", page_icon="🤟")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;700&family=Orbitron:wght@400;700;900&display=swap');
    
    /* Global Reset */
    [data-testid="stAppViewContainer"] {
        background-color: #050b1a !important;
        background-image: radial-gradient(circle at 50% 50%, #0a192f 0%, #050b1a 100%) !important;
        font-family: 'JetBrains+Mono', monospace !important;
        color: #00d2ff !important;
    }
    
    [data-testid="stHeader"], [data-testid="stToolbar"] { display: none !important; }
    .block-container { padding-top: 1rem !important; padding-bottom: 0rem !important; }

    /* Top Navigation Compact */
    .top-nav {
        display: flex; gap: 30px; padding: 10px 20px;
        border-bottom: 1px solid rgba(0, 210, 255, 0.2);
        margin-bottom: 15px; font-family: 'Orbitron', sans-serif; font-size: 0.75rem;
    }
    .top-nav .active { color: #00d2ff; text-shadow: 0 0 10px rgba(0, 210, 255, 0.5); }

    /* Tactical Panels */
    .panel {
        background: rgba(10, 25, 47, 0.8);
        border: 1px solid rgba(0, 210, 255, 0.2);
        border-radius: 4px; padding: 15px; margin-bottom: 10px;
    }
    .panel-title {
        font-family: 'Orbitron', sans-serif; font-size: 0.65rem;
        color: #00d2ff; text-transform: uppercase; letter-spacing: 1px;
        margin-bottom: 10px; border-left: 3px solid #00d2ff; padding-left: 8px;
    }

    /* Video Frame */
    .video-container {
        border: 1px solid #00d2ff; background: #000;
        position: relative; overflow: hidden; border-radius: 4px;
    }
    .video-stats {
        position: absolute; top: 10px; right: 10px; text-align: right;
        font-size: 0.55rem; color: #00d2ff; z-index: 5;
    }

    /* Detection Card */
    .det-card {
        border: 1px solid #00d2ff; border-radius: 8px;
        text-align: center; padding: 10px; background: rgba(0, 210, 255, 0.05);
    }
    .det-letter { font-family: 'Orbitron', sans-serif; font-size: 4rem; font-weight: 900; line-height: 1; }
    .det-badge { background: #00d2ff; color: #000; font-size: 0.6rem; padding: 2px 8px; border-radius: 10px; font-weight: bold; }

    /* Translation Area */
    .trans-box {
        background: rgba(0, 210, 255, 0.05); border: 1px solid rgba(0, 210, 255, 0.3);
        border-radius: 4px; padding: 15px; min-height: 80px;
        font-family: 'Orbitron', sans-serif; font-size: 1.5rem; color: #fff;
    }

    /* Metrics */
    .m-grid { display: flex; gap: 10px; margin-bottom: 10px; }
    .m-box { flex: 1; border: 1px solid rgba(0, 210, 255, 0.1); padding: 10px; text-align: center; border-radius: 4px; }
    .m-val { font-size: 1.2rem; font-weight: bold; color: #fff; }
    .m-lab { font-size: 0.5rem; color: #444; text-transform: uppercase; }

    /* Buttons */
    .stButton > button {
        background: transparent !important; border: 1px solid #00d2ff !important;
        color: #00d2ff !important; font-size: 0.65rem !important; border-radius: 2px !important;
        padding: 5px 10px !important; height: auto !important; width: 100% !important;
    }
    .stButton > button:hover { background: rgba(0, 210, 255, 0.1) !important; }
    .btn-action > button { background: #00d2ff !important; color: #000 !important; font-weight: bold !important; }
    
    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #040a18 !important; border-right: 1px solid #00d2ff; }
    </style>
    """, unsafe_allow_html=True)

# ── HEADER ──
st.markdown('<div class="top-nav"><span class="active">SIGHT_NEURAL PRO</span><span>|</span><span class="active">LIVE FEED</span><span>|</span><span>ANALYTICS</span><span>|</span><span>LOGS</span></div>', unsafe_allow_html=True)

# ── LOGIC ──
@st.cache_resource
def load_model():
    for p in ['models/asl_finetuned', 'models/asl_finetuned.h5']:
        if os.path.exists(p): return tf.keras.models.load_model(p)
    return None

model = load_model()
classes = [chr(i) for i in range(65, 91)] + ['del', 'nothing', 'space']

def speak(text):
    try:
        f = f"v_{int(time.time()*1000)}.mp3"
        tts = gTTS(text=text, lang='en')
        tts.save(f)
        with open(f, "rb") as a:
            b64 = base64.b64encode(a.read()).decode()
            st.markdown(f'<audio src="data:audio/mp3;base64,{b64}" autoplay></audio>', unsafe_allow_html=True)
    except: pass

if 'text' not in st.session_state: st.session_state.update({'text':"", 'history':[], 'last_p':"", 'last_t':time.time(), 'buf':[], 'cnt':0})

# ── LAYOUT ──
c_left, c_mid, c_right = st.columns([1, 2.5, 1], gap="small")

with c_left:
    st.markdown('<div class="panel"><div class="panel-title">System Config</div>', unsafe_allow_html=True)
    mode = st.selectbox("Mode", ["Lettre unique", "Mots", "Phrases"], label_visibility="collapsed")
    st.toggle("AUDIO", value=True, key="use_audio")
    if st.button("UNBLOCK SOUND"): speak("Online")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel"><div class="panel-title">Neural Stats</div>', unsafe_allow_html=True)
    st.markdown(f'''<div class="m-grid">
        <div class="m-box"><div class="m-val">{st.session_state.cnt}</div><div class="m-lab">Signs</div></div>
        <div class="m-box"><div class="m-val">{len(st.session_state.history)}</div><div class="m-lab">Words</div></div>
    </div>''', unsafe_allow_html=True)
    st.button("RESET SESSION", on_click=lambda: st.session_state.update({'text':"", 'history':[], 'cnt':0}))
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel"><div class="panel-title">Current Detection</div>', unsafe_allow_html=True)
    det_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

with c_mid:
    st.markdown('<div class="video-container">', unsafe_allow_html=True)
    st.markdown('<div class="video-stats">FPS: 60.0<br>LATENCY: 12ms</div>', unsafe_allow_html=True)
    run_cam = st.toggle("ACTIVATE SENSOR", value=True)
    video_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

    # Translation Control
    st.markdown('<div style="display:flex; justify-content:space-between; align-items:center; margin-top:10px;">'
                '<div style="font-size:0.6rem; font-family:Orbitron;">NEURAL STREAM</div>'
                '<div style="display:flex; gap:5px; width:200px;">', unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1: 
        if st.button("EFFACER"): st.session_state.text = ""
    with bc2:
        st.markdown('<div class="btn-action">', unsafe_allow_html=True)
        if st.button("SUIVANT"):
            if st.session_state.text: st.session_state.history.append(st.session_state.text); st.session_state.text = ""
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div></div>', unsafe_allow_html=True)
    
    trans_placeholder = st.empty()

with c_right:
    st.markdown('<div class="panel"><div class="panel-title">Analysis</div>', unsafe_allow_html=True)
    insight_area = st.empty()
    st.markdown('<div class="btn-action">', unsafe_allow_html=True)
    if st.button("ANALYZE WORD"):
        w = st.session_state.text if st.session_state.text else st.session_state.history[-1] if st.session_state.history else ""
        if w:
            import requests
            try:
                r = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{w.lower()}", timeout=1)
                st.session_state.last_m = (w, r.json()[0]['meanings'][0]['definitions'][0]['definition'] if r.status_code==200 else "No data found.")
            except: pass
    st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="panel" style="height:250px; overflow-y:auto;"><div class="panel-title">History</div>', unsafe_allow_html=True)
    history_area = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

# ── CAMERA LOOP ──
if run_cam and model is not None:
    if 'cap' not in st.session_state: st.session_state.cap = cv2.VideoCapture(0)
    cap = st.session_state.cap
    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

    while run_cam:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        let = "..."; prob = 0.0

        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            x_ = [l.x * w for l in lm.landmark]; y_ = [l.y * h for l in lm.landmark]
            nx1, ny1, nx2, ny2 = max(0, int(min(x_))-50), max(0, int(min(y_))-50), min(w, int(max(x_))+50), min(h, int(max(y_))+50)
            
            cv2.rectangle(frame, (nx1, ny1), (nx2, ny2), (255, 210, 0), 1)
            crop = frame[ny1:ny2, nx1:nx2]
            if crop.size > 0:
                img = preprocess_input(cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32))
                pred = model.predict(np.expand_dims(img, 0), verbose=0)[0]
                st.session_state.buf.append(pred)
                if len(st.session_state.buf) > 5: st.session_state.buf.pop(0)
                avg = np.mean(st.session_state.buf, axis=0)
                idx = np.argmax(avg); prob = np.max(avg); let = classes[idx]

                if prob > 0.8:
                    ct = time.time()
                    if let != 'nothing' and (let != st.session_state.last_p or ct - st.session_state.last_t > 1.2):
                        if let == 'space':
                            if mode != "Lettre unique" and st.session_state.text:
                                corr = str(TextBlob(st.session_state.text.lower()).correct()).upper()
                                st.session_state.history.append(corr)
                                if st.session_state.use_audio: speak(f"{corr}, {int(prob*100)} percent")
                                st.session_state.text = ""
                        elif let == 'del': st.session_state.text = st.session_state.text[:-1]
                        else:
                            st.session_state.text += let; st.session_state.cnt += 1
                            if mode == "Lettre unique" and st.session_state.use_audio: speak(f"{let}, {int(prob*100)} percent")
                        st.session_state.last_p = let; st.session_state.last_t = ct
                if let == 'nothing': st.session_state.last_p = ""

        # UI Updates
        video_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width='stretch')
        det_placeholder.markdown(f'<div class="det-card"><div class="det-letter">{let}</div><div class="det-badge">{int(prob*100)}%</div></div>', unsafe_allow_html=True)
        trans_placeholder.markdown(f'<div class="trans-box">{st.session_state.text if st.session_state.text else "..."}</div>', unsafe_allow_html=True)
        
        if 'last_m' in st.session_state:
            w, m = st.session_state.last_m
            insight_area.markdown(f"<div style='color:#00d2ff; font-size:0.8rem;'><b>{w}</b></div><div style='font-size:0.65rem; color:#555;'>{m}</div>", unsafe_allow_html=True)
        
        h_txt = "".join([f"<div style='font-size:0.65rem; border-bottom:1px solid rgba(0,210,255,0.1); padding:3px 0;'>🔹 {h}</div>" for h in reversed(st.session_state.history[-10:])])
        history_area.markdown(h_txt if h_txt else "Empty", unsafe_allow_html=True)

    cap.release()
    if 'cap' in st.session_state: del st.session_state.cap
