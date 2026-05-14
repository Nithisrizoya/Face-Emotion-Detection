import cv2
import torch
import time
from PIL import Image, ImageEnhance
from facenet_pytorch import MTCNN
from transformers import pipeline
from collections import deque, Counter

MODEL_NAME = "trpakov/vit-face-expression"

FACE_CONFIDENCE = 0.90
EMOTION_CONFIDENCE = 0.25
PROCESS_EVERY_N_FRAMES = 2
SMOOTHING_FRAMES = 10

SAD_MIN_SCORE = 0.18
SAD_NEUTRAL_MARGIN = 0.15

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading MTCNN face detector...")
face_detector = MTCNN(
    keep_all=True,
    device=device,
    min_face_size=60,
    thresholds=[0.6, 0.7, 0.7]
)

print("Loading emotion model...")
emotion_model = pipeline(
    "image-classification",
    model=MODEL_NAME,
    top_k=None,
    device=0 if torch.cuda.is_available() else -1
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected")
    exit()

history = deque(maxlen=SMOOTHING_FRAMES)

frame_count = 0
last_box = None
last_label = "No Face"
last_score = 0.0
prev_time = time.time()

print("System started. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to read camera")
        break

    frame = cv2.flip(frame, 1)
    display = frame.copy()

    h, w, _ = frame.shape
    frame_count += 1

    if frame_count % PROCESS_EVERY_N_FRAMES == 0:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(rgb_frame)

        boxes, probs = face_detector.detect(pil_frame)

        if boxes is None or probs is None:
            last_box = None
            last_label = "No Face"
            last_score = 0.0
            history.clear()
        else:
            valid_faces = []

            for box, prob in zip(boxes, probs):
                if prob >= FACE_CONFIDENCE:
                    x1, y1, x2, y2 = box.astype(int)

                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(w, x2)
                    y2 = min(h, y2)

                    area = (x2 - x1) * (y2 - y1)

                    if area > 0:
                        valid_faces.append((area, x1, y1, x2, y2, prob))

            if not valid_faces:
                last_box = None
                last_label = "No Face"
                last_score = 0.0
                history.clear()
            else:
                valid_faces.sort(reverse=True)
                _, x1, y1, x2, y2, face_prob = valid_faces[0]

                pad_x = int((x2 - x1) * 0.20)
                pad_y = int((y2 - y1) * 0.25)

                x1p = max(0, x1 - pad_x)
                y1p = max(0, y1 - pad_y)
                x2p = min(w, x2 + pad_x)
                y2p = min(h, y2 + pad_y)

                face_crop = rgb_frame[y1p:y2p, x1p:x2p]

                if face_crop.size != 0:
                    face_img = Image.fromarray(face_crop).resize((224, 224))

                    face_img = ImageEnhance.Contrast(face_img).enhance(1.25)
                    face_img = ImageEnhance.Sharpness(face_img).enhance(1.15)

                    preds = emotion_model(face_img)

                    scores = {
                        p["label"].lower(): float(p["score"])
                        for p in preds
                    }

                    happy = scores.get("happy", 0.0)
                    sad = scores.get("sad", 0.0)
                    neutral = scores.get("neutral", 0.0)

                    required_scores = {
                        "happy": happy,
                        "sad": sad,
                        "neutral": neutral
                    }

                    label = max(required_scores, key=required_scores.get)
                    score = required_scores[label]

                    if sad >= SAD_MIN_SCORE and sad >= neutral - SAD_NEUTRAL_MARGIN:
                        label = "sad"
                        score = sad

                    # No uncertain option
                    if score < EMOTION_CONFIDENCE:
                        label = "neutral"
                        score = neutral

                    history.append(label)
                    final_label = Counter(history).most_common(1)[0][0]

                    last_box = (x1p, y1p, x2p, y2p)
                    last_label = final_label
                    last_score = score

    if last_box is not None:
        x1, y1, x2, y2 = last_box

        if last_label == "happy":
            color = (0, 255, 0)
        elif last_label == "sad":
            color = (255, 0, 0)
        else:
            color = (255, 255, 0)

        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            display,
            f"{last_label.upper()} ({last_score:.2f})",
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2
        )
    else:
        cv2.putText(
            display,
            "NO FACE DETECTED",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )

    now = time.time()
    fps = 1 / max(now - prev_time, 1e-6)
    prev_time = now

    cv2.putText(
        display,
        f"FPS: {int(fps)}",
        (30, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow("Real-Time Face Emotion Detection", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()