from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageEnhance
from facenet_pytorch import MTCNN
from transformers import pipeline
import torch
import io

app = FastAPI(title="Facial Expression Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_NAME = "trpakov/vit-face-expression"

FACE_CONFIDENCE = 0.90
EMOTION_CONFIDENCE = 0.25

SAD_MIN_SCORE = 0.18
SAD_NEUTRAL_MARGIN = 0.15

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading face detector...")
face_detector = MTCNN(
    keep_all=True,
    device=device,
    min_face_size=60,
    thresholds=[0.6, 0.7, 0.7],
)

print("Loading emotion model...")
emotion_model = pipeline(
    "image-classification",
    model=MODEL_NAME,
    top_k=None,
    device=0 if torch.cuda.is_available() else -1,
)


@app.get("/")
def home():
    return {
        "message": "Facial Expression Detection API is running"
    }


@app.post("/predict")
async def predict_expression(image: UploadFile = File(...)):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    try:
        image_bytes = await image.read()

        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        width, height = pil_image.size

        boxes, probs = face_detector.detect(pil_image)

        if boxes is None or probs is None:
            return {
                "face_detected": False,
                "label": "no_face",
                "confidence": 0.0,
                "face": None,
                "scores": {}
            }

        valid_faces = []

        for box, prob in zip(boxes, probs):
            if prob >= FACE_CONFIDENCE:
                x1, y1, x2, y2 = box.astype(int)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)

                area = (x2 - x1) * (y2 - y1)

                if area > 0:
                    valid_faces.append(
                        (area, x1, y1, x2, y2, float(prob))
                    )

        if not valid_faces:
            return {
                "face_detected": False,
                "label": "no_face",
                "confidence": 0.0,
                "face": None,
                "scores": {}
            }

        valid_faces.sort(reverse=True)

        _, x1, y1, x2, y2, face_confidence = valid_faces[0]

        pad_x = int((x2 - x1) * 0.20)
        pad_y = int((y2 - y1) * 0.25)

        x1p = max(0, x1 - pad_x)
        y1p = max(0, y1 - pad_y)
        x2p = min(width, x2 + pad_x)
        y2p = min(height, y2 + pad_y)

        face_crop = pil_image.crop((x1p, y1p, x2p, y2p))
        face_crop = face_crop.resize((224, 224))

        face_crop = ImageEnhance.Contrast(face_crop).enhance(1.25)
        face_crop = ImageEnhance.Sharpness(face_crop).enhance(1.15)

        predictions = emotion_model(face_crop)

        scores = {
            item["label"].lower(): float(item["score"])
            for item in predictions
        }

        happy = scores.get("happy", 0.0)
        sad = scores.get("sad", 0.0)
        neutral = scores.get("neutral", 0.0)

        selected_scores = {
            "happy": happy,
            "sad": sad,
            "neutral": neutral,
        }

        label = max(selected_scores, key=selected_scores.get)
        confidence = selected_scores[label]

        if sad >= SAD_MIN_SCORE and sad >= neutral - SAD_NEUTRAL_MARGIN:
            label = "sad"
            confidence = sad

        if confidence < EMOTION_CONFIDENCE:
            label = "uncertain"

        return {
            "face_detected": True,
            "label": label,
            "confidence": round(float(confidence), 4),
            "face": {
                "box": [int(x1p), int(y1p), int(x2p), int(y2p)],
                "confidence": round(float(face_confidence), 4),
            },
            "scores": scores,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        await image.close()