import cv2
import os
import numpy as np
import mediapipe as mp

class ASLDataCollector:
    def __init__(self):
        # Configuration des classes et dossiers
        self.class_names = ['A']
        self.nb_images = 200  # Nombre d'images par dossier
        self.padding = 40     # Marge pour ne pas couper les doigts
        self.base_path = "./data/custom_train"
        
        # Initialisation MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, 
            max_num_hands=1, 
            min_detection_confidence=0.7
        )
        self.cap = cv2.VideoCapture(0)

    def get_hand_crop(self, frame):
        """Détecte la main et renvoie un carré parfait de 224x224 (évite la distorsion)."""
        h_img, w_img, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            
            # 1. Récupérer les coordonnées min/max
            x_coords = [lm.x * w_img for lm in landmarks.landmark]
            y_coords = [lm.y * h_img for lm in landmarks.landmark]
            
            x_min, x_max = int(min(x_coords)), int(max(x_coords))
            y_min, y_max = int(min(y_coords)), int(max(y_coords))

            # 2. Créer un CARRE parfait (side = côté le plus long)
            width = x_max - x_min
            height = y_max - y_min
            side = max(width, height) + (self.padding * 2)

            # 3. Centrer le carré sur la main
            center_x, center_y = (x_min + x_max) // 2, (y_min + y_max) // 2

            nx1 = max(0, center_x - side // 2)
            ny1 = max(0, center_y - side // 2)
            nx2 = min(w_img, nx1 + side)
            ny2 = min(h_img, ny1 + side)

            crop = frame[ny1:ny2, nx1:nx2]
            
            if crop.size > 0:
                # Redimensionnement vers 224x224 (standard MobileNet)
                return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA), (nx1, ny1, nx2, ny2)
                
        return None, None

    def run_collection(self):
        """Boucle principale pour créer les dossiers et capturer."""
        for lettre in self.class_names:
            # Création du dossier si inexistant
            path = os.path.join(self.base_path, lettre)
            os.makedirs(path, exist_ok=True)
            count = 0

            print(f"\n📸 Préparez-vous pour la lettre : {lettre}")
            
            # --- PHASE 1 : POSITIONNEMENT ---
            while True:
                ret, frame = self.cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                
                _, bbox = self.get_hand_crop(frame)
                color = (0, 255, 0) if bbox else (0, 0, 255)
                
                if bbox:
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)

                cv2.putText(frame, f"Lettre: {lettre} | ESPACE pour lancer", (10, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.imshow('Collecte ASL (Touche Q pour quitter)', frame)
                
                key = cv2.waitKey(1)
                if key == ord(' '): break
                if key == ord('q'): return

            # --- PHASE 2 : CAPTURE AUTOMATIQUE ---
            print(f"🚀 Capture en cours : {lettre}...")
            while count < self.nb_images:
                ret, frame = self.cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                
                hand_final, bbox = self.get_hand_crop(frame)

                if hand_final is not None:
                    # Enregistrement de l'image carrée 224x224
                    cv2.imwrite(f"{path}/{count}.jpg", hand_final)
                    count += 1
                    
                    # Feedback visuel sur le flux principal
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
                    cv2.putText(frame, f"Captures: {count}/{self.nb_images}", (10, 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Fenêtre séparée pour voir exactement ce que le modèle verra
                    cv2.imshow('Apercu Modele (224x224)', hand_final)
                else:
                    cv2.putText(frame, "⚠️ RECADRE TA MAIN", (10, 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                cv2.imshow('Collecte ASL (Touche Q pour quitter)', frame)
                if cv2.waitKey(10) == ord('q'): return # Permet de quitter pendant la capture

        self.cap.release()
        cv2.destroyAllWindows()
        print(f"\n✅ Collecte terminée ! Données stockées dans : {self.base_path}")

if __name__ == "__main__":
    collector = ASLDataCollector()
    collector.run_collection()