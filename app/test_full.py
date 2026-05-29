import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from collections import deque

from app.detector import FaceDetector
from model.age_model import AgeModel
from model.gender_model import GenderModel
from model.emotion_model import EmotionModel

# ---------------- DEVICE ----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- MODELS ----------------
age_model = AgeModel().to(DEVICE)
age_model.load_state_dict(torch.load("weights/age_model.pth", map_location=DEVICE))
age_model.eval()

gender_model = GenderModel().to(DEVICE)
gender_model.load_state_dict(torch.load("weights/gender_model.pth", map_location=DEVICE))
gender_model.eval()

emotion_model = EmotionModel().to(DEVICE)
emotion_model.load_state_dict(torch.load("weights/emotion_model.pth", map_location=DEVICE))
emotion_model.eval()

detector = FaceDetector()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------- LABELS ----------------
gender_labels = {0: "Male", 1: "Female"}

emotion_labels = {
    0: "Angry", 1: "Disgust", 2: "Fear",
    3: "Happy", 4: "Sad", 5: "Surprise", 6: "Neutral"
}

# ---------------- LIGHT NORMALIZATION ----------------
def improve_lighting(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)

    lab = cv2.merge((l,a,b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

# ---------------- FACE TRACKER ----------------
class FaceTracker:
    def __init__(self):
        self.faces = {}
        self.next_id = 0

    def update(self, detections):
        updated = {}

        for (x, y, w, h) in detections:
            center = np.array([x + w/2, y + h/2])

            best_id = None
            min_dist = 100000

            for fid, data in self.faces.items():
                dist = np.linalg.norm(center - data["center"])
                if dist < min_dist and dist < 100:
                    min_dist = dist
                    best_id = fid

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1

                updated[best_id] = {
                    "center": center,
                    "age_buffer": deque(maxlen=30),
                    "gender_buffer": deque(maxlen=15),
                    "emotion_buffer": deque(maxlen=15),
                    "gender": None
                }
            else:
                updated[best_id] = self.faces[best_id]
                updated[best_id]["center"] = center

        self.faces = updated
        return self.faces

tracker = FaceTracker()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

print("🚀 AI PRO SYSTEM RUNNING...")

frame_id = 0
FRAME_SKIP = 3   # 🔥 IMPORTANT

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    detections = detector.detect_faces(frame)
    tracked_faces = tracker.update(detections)

    for fid, data in tracked_faces.items():
        center = data["center"]

        for (x, y, w, h) in detections:

            if abs(center[0] - (x + w/2)) < 10:

                crop = frame[y:y+h, x:x+w]
                if crop.size == 0:
                    continue

                # 🔥 LIGHT FIX
                crop = improve_lighting(crop)

                img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                img = transform(img).unsqueeze(0).to(DEVICE)

                # ---------------- AGE ----------------
                with torch.no_grad():
                    age = age_model(img).item() * 116

                data["age_buffer"].append(age)
                stable_age = np.mean(data["age_buffer"])

                # ---------------- SKIP LOGIC ----------------
                if frame_id % FRAME_SKIP == 0:

                    # ---------------- GENDER ----------------
                    with torch.no_grad():
                        g = gender_model(img)
                        gender = torch.argmax(g, dim=1).item()
                        data["gender"] = gender

                    # ---------------- EMOTION ----------------
                    with torch.no_grad():
                        e = emotion_model(img)
                        emotion = torch.argmax(e, dim=1).item()

                    data["emotion"] = emotion

                # ---------------- DEFAULT SAFE ----------------
                if data.get("gender") is None:
                    data["gender"] = 0
                if data.get("emotion") is None:
                    data["emotion"] = 6

                # ---------------- LABEL ----------------
                label = f"ID {fid} | {gender_labels[data['gender']]} | Age: {int(stable_age)} | {emotion_labels[data['emotion']]}"

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("AI PRO SYSTEM", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()