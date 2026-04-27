import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import mediapipe as mp
from gtts import gTTS
import pygame
import tempfile
import os
import threading
import time
import collections

# ═══════════════════════════════════════
# ✅ CONFIGURATION
# ═══════════════════════════════════════
MODEL_PATH = './models/asl_finetuned'
CONFIDENCE_THRESH = 0.85
PREDICTION_DELAY  = 1.5

class_names = ['A','B','C','D','E','F','G','H','I','J','K','L','M',
               'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
               'del','nothing','space']

# ═══════════════════════════════════════
# ✅ CHARGEMENT MODÈLE
# ═══════════════════════════════════════
print("⏳ Chargement du modèle...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Modèle chargé !")

# ═══════════════════════════════════════
# ✅ MEDIAPIPE
# ═══════════════════════════════════════
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands      = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

# ═══════════════════════════════════════
# ✅ AUDIO (gTTS + pygame)
# ═══════════════════════════════════════
pygame.mixer.init()

def speak(text):
    if not text.strip():
        return
    def _speak():
        try:
            tts = gTTS(text=text, lang='en', slow=False)
            tmp = tempfile.NamedTemporaryFile(
                suffix='.mp3', delete=False
            )
            tts.save(tmp.name)
            pygame.mixer.music.load(tmp.name)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
            os.unlink(tmp.name)
        except Exception as e:
            print(f"⚠️ TTS Error: {e}")
    threading.Thread(target=_speak, daemon=True).start()

# ═══════════════════════════════════════
# ✅ FONCTIONS
# ═══════════════════════════════════════
prediction_buffer = collections.deque(maxlen=10)

def preprocess_hand(img, bbox, padding=30):
    x, y, w, h = bbox
    H, W = img.shape[:2]
    
    # 1. Créer un recadrage CARRE pour éviter la distorsion (important pour CNN)
    side = max(w, h) + (padding * 2)
    center_x, center_y = x + w // 2, y + h // 2
    
    x1 = max(0, center_x - side // 2)
    y1 = max(0, center_y - side // 2)
    x2 = min(W, x1 + side)
    y2 = min(H, y1 + side)
    
    hand_crop = img[y1:y2, x1:x2]
    
    if hand_crop.size == 0:
        return None, (0,0,0,0)

    # 2. Convertir en RGB (OpenCV est en BGR)
    hand_rgb = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2RGB)
    
    # 3. Redimensionner sans déformer
    hand_resized = cv2.resize(hand_rgb, (224, 224))
    hand_array = np.expand_dims(hand_resized, axis=0)
    
    # 4. Normalisation MobileNetV2 (plage -1 à 1)
    hand_array = preprocess_input(hand_array.astype(np.float32))
    return hand_array, (x1, y1, x2, y2)

def get_stable_prediction(probs, buffer):
    buffer.append(probs)
    avg_probs  = np.mean(buffer, axis=0)
    pred_idx   = np.argmax(avg_probs)
    confidence = avg_probs[pred_idx]
    return class_names[pred_idx], confidence

def correct_word(word):
    try:
        from textblob import TextBlob
        if len(word) > 2:
            return str(TextBlob(word.lower()).correct()).upper()
    except:
        pass
    return word

def draw_overlay(frame, predicted, confidence,
                 current_word, current_sentence, fps):

    if predicted == 'del'     : color = (0, 0, 255)
    elif predicted == 'space' : color = (255, 165, 0)
    elif predicted == 'nothing': color = (128, 128, 128)
    else                      : color = (0, 255, 100)

    # Panneau signe
    cv2.rectangle(frame, (980, 50), (1270, 220), (20,20,20), -1)
    cv2.rectangle(frame, (980, 50), (1270, 220), color, 3)
    display_text = {
        'del':'DEL','space':'SPC','nothing':'...'
    }.get(predicted, predicted.upper())
    cv2.putText(frame, display_text,
        (1060,175), cv2.FONT_HERSHEY_SIMPLEX, 3.5, color, 6)

    # Barre confiance
    cv2.rectangle(frame, (980,230), (1270,260), (40,40,40), -1)
    cv2.rectangle(frame, (980,230),
        (980+int(290*confidence),260), color, -1)
    cv2.putText(frame, f"Confiance: {confidence*100:.1f}%",
        (990,255), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    # Panneau bas
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,580), (1280,720), (15,15,15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, f"MOT    : {current_word}",
        (20,620), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)
    cv2.putText(frame, f"PHRASE : {current_sentence[-50:]}",
        (20,665), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 2)

    # FPS + état
    cv2.circle(frame, (30,30), 10, (0,255,0), -1)
    cv2.putText(frame, f"ACTIF | FPS: {fps}",
        (50,38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(frame,
        "Q: Quitter | S: Lire phrase | C: Effacer | P: Stop audio",
        (200,38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

    return frame

# ═══════════════════════════════════════
# ✅ PIPELINE TEMPS RÉEL
# ═══════════════════════════════════════
current_word      = ""
current_sentence  = ""
last_prediction   = ""
last_time         = time.time()
fps = fps_counter = 0
fps_start         = time.time()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("🚀 Pipeline démarré !")
print("   Q → Quitter | S → Lire | C → Effacer | P → Stop audio")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Caméra introuvable")
        break

    frame   = cv2.flip(frame, 1)
    display = frame.copy()

    fps_counter += 1
    if time.time() - fps_start >= 1.0:
        fps         = fps_counter
        fps_counter = 0
        fps_start   = time.time()

    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    predicted  = "nothing"
    confidence = 0.0

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                display, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=2),
                mp_drawing.DrawingSpec(color=(255,0,0), thickness=2)
            )
            h_img, w_img = frame.shape[:2]
            x_list = [lm.x * w_img for lm in hand_landmarks.landmark]
            y_list = [lm.y * h_img for lm in hand_landmarks.landmark]
            bbox   = (int(min(x_list)), int(min(y_list)),
                      int(max(x_list)-min(x_list)),
                      int(max(y_list)-min(y_list)))

            hand_input, (x1,y1,x2,y2) = preprocess_hand(frame, bbox)
            if hand_input is not None:
                probs = model.predict(hand_input, verbose=0)[0]
                predicted, confidence = get_stable_prediction(
                    probs, prediction_buffer
                )
            color = (0,255,0) if confidence >= CONFIDENCE_THRESH \
                              else (0,165,255)
            cv2.rectangle(display, (x1,y1), (x2,y2), color, 2)

    current_time = time.time()
    if (predicted != "nothing"
            and confidence >= CONFIDENCE_THRESH
            and current_time - last_time >= PREDICTION_DELAY
            and predicted != last_prediction):

        if predicted == "del":
            current_word = current_word[:-1]
            print(f"⌫  Suppression → mot : {current_word}")

        elif predicted == "space":
            if current_word:
                corrected         = correct_word(current_word)
                current_sentence += corrected + " "
                speak(corrected)
                print(f"✅ Mot : {corrected}")
                print(f"📝 Phrase : {current_sentence}")
                current_word = ""

        else:
            current_word += predicted
            print(f"🔤 {predicted} → {current_word}")

        last_prediction = predicted
        last_time       = current_time

    display = draw_overlay(
        display, predicted, confidence,
        current_word, current_sentence, fps
    )

    cv2.imshow("ASL Traduction Temps Reel — MobileNetV2", display)

    key = cv2.waitKey(1) & 0xFF
    if   key == ord('q'): break
    elif key == ord('s'): speak(current_sentence)
    elif key == ord('c'):
        current_word = ""
        current_sentence = ""
        print("🗑️ Effacé !")
    elif key == ord('p'):
        pygame.mixer.music.stop()

cap.release()
cv2.destroyAllWindows()
print(f"✅ Terminé ! Dernière phrase : {current_sentence}")