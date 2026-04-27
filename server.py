from flask import Flask, render_template
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Cache les avertissements CPU de TensorFlow
import tensorflow as tf
import mediapipe as mp
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import base64
import os
from textblob import TextBlob

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app, cors_allowed_origins="*")


@socketio.on('analyze_phrase')
def handle_analyze_phrase(data):
    phrase = data.get('phrase', '')
    if not phrase:
        return
    
    try:
        blob = TextBlob(phrase)
        # Sentiment
        sentiment = blob.sentiment
        
        # Simple intent detection
        intent = "Statement"
        if phrase.strip().endswith('?'): intent = "Question"
        elif any(word in phrase.lower() for word in ['hello', 'hi', 'hey']): intent = "Greeting"
        elif any(word in phrase.lower() for word in ['thank', 'thanks']): intent = "Gratitude"
        
        # Build a semantic summary
        sentiment_label = 'positive' if sentiment.polarity > 0.1 else 'negative' if sentiment.polarity < -0.1 else 'neutral'
        
        summary = f"The system interprets this as a {sentiment_label} {intent.lower()}."
        if intent == "Greeting": summary = f"You are offering a {sentiment_label} greeting."
        elif intent == "Gratitude": summary = f"You are expressing {sentiment_label} thanks."
        elif intent == "Question": summary = f"You are asking a {sentiment_label} question."
        
        emit('phrase_analysis_result', {
            'original': phrase,
            'sentiment': sentiment_label.capitalize(),
            'subjectivity': 'Subjective' if sentiment.subjectivity > 0.5 else 'Objective',
            'intent': intent,
            'summary': summary
        })
    except Exception as e:
        print("Error analyzing phrase:", e)

def load_my_model():
    for path in ['models/asl_finetuned', 'models/asl_finetuned.h5']:
        if os.path.exists(path):
            return tf.keras.models.load_model(path)
    return None

model = load_my_model()
class_names = [chr(i) for i in range(65, 91)] + ['del', 'nothing', 'space']

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

pred_buffer = []

@app.route('/')
def index():
    return render_template('index.html')

@socketio.on('process_frame')
def handle_process_frame(data):
    global pred_buffer
    
    if model is None:
        emit('prediction_result', {'letter': 'Error', 'prob': 0.0})
        return

    try:
        # data is a base64 string "data:image/jpeg;base64,..."
        header, encoded = data.split(",", 1)
        nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Frame processing
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        letter = "..."
        prob = 0.0

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]
            x_ = [l.x * w for l in lm.landmark]
            y_ = [l.y * h for l in lm.landmark]
            
            # Simple bounding box
            nx1 = max(0, int(min(x_)) - 50)
            ny1 = max(0, int(min(y_)) - 50)
            nx2 = min(w, int(max(x_)) + 50)
            ny2 = min(h, int(max(y_)) + 50)

            crop = frame[ny1:ny2, nx1:nx2]
            
            if crop.size > 0:
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(crop_rgb, (224, 224))
                img_preprocessed = preprocess_input(img_resized.astype(np.float32))
                
                pred = model.predict(np.expand_dims(img_preprocessed, 0), verbose=0)[0]
                
                pred_buffer.append(pred)
                if len(pred_buffer) > 5:
                    pred_buffer.pop(0)
                
                avg_probs = np.mean(pred_buffer, axis=0)
                idx = np.argmax(avg_probs)
                prob = float(np.max(avg_probs))
                letter = class_names[idx]
        else:
            # Clear buffer if no hand detected
            pred_buffer = []

        emit('prediction_result', {'letter': letter, 'prob': prob})
        
    except Exception as e:
        print("Error processing frame:", e)
        emit('prediction_result', {'letter': 'Error', 'prob': 0.0})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Serveur ASL VISION PRO prêt et en écoute !")
    print("👉 Ouvrez votre navigateur et allez sur : http://127.0.0.1:5000")
    print("="*50 + "\n")
    # Utilisation de 127.0.0.1 explicitement et désactivation du debug pour éviter les conflits Windows/Gevent
    socketio.run(app, host='127.0.0.1', port=5000, debug=False)
