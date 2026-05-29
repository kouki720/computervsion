import cv2
import mediapipe as mp

class FaceDetector:
    def __init__(self):
        # Initialisation MediaPipe Face Detection
        self.mp_face = mp.solutions.face_detection
        self.detector = self.mp_face.FaceDetection(
            model_selection=0,  # 0 = proche, 1 = loin
            min_detection_confidence=0.5
        )

    def detect_faces(self, frame):
        # Convert BGR -> RGB (obligatoire MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.detector.process(rgb_frame)

        faces = []

        if results.detections:
            h, w, _ = frame.shape

            for detection in results.detections:
                box = detection.location_data.relative_bounding_box

                x = int(box.xmin * w)
                y = int(box.ymin * h)
                w_box = int(box.width * w)
                h_box = int(box.height * h)

                # sécurité (éviter valeurs négatives)
                x = max(0, x)
                y = max(0, y)

                faces.append((x, y, w_box, h_box))

        return faces

    def extract_face(self, frame, face):
        x, y, w, h = face
        return frame[y:y+h, x:x+w]

    def draw_faces(self, frame, faces):
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        return frame