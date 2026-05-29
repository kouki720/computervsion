import cv2
import torch
from torchvision import transforms
from PIL import Image

from model.gender_model import GenderModel
from app.detector import FaceDetector

# 🔵 CONFIG
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GenderModel().to(DEVICE)
model.load_state_dict(torch.load("weights/gender_model.pth", map_location=DEVICE))
model.eval()

detector = FaceDetector()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

LABELS = ["Male", "Female"]

# 🎥 webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detector.detect_faces(frame)

    for face in faces:
        x, y, w, h = face
        crop = frame[y:y+h, x:x+w]

        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        img = transform(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(img)
            pred = torch.argmax(outputs, dim=1).item()

        label = LABELS[pred]

        # draw
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Gender Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()