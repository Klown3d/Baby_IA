from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
import base64
import numpy as np
import cv2
import json
import os
import time
import shutil

from models.feature_extractor import FeatureExtractor
from classifier import KnowledgeBase
from storage.db_manager import DBManager

app = FastAPI(title="Baby_IA Backend")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve dataset images
if not os.path.exists("dataset"): os.makedirs("dataset")
app.mount("/dataset", StaticFiles(directory="dataset"), name="dataset")

# Global instances
extractor = FeatureExtractor()
kb = KnowledgeBase(knowledge_dir="knowledge")
db = DBManager(db_path="knowledge/baby_ia.db")

# Previous frame for motion detection
last_gray = None

def decode_base64_image(base64_string):
    try:
        header, encoded = base64_string.split(",", 1)
        image_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(image_bytes, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Error decoding image: {e}")
        return None

def apply_augmentations(image):
    """Generates 6 augmented versions. Expects 224x224 image."""
    augs = []
    h, w = 224, 224
    center = (112, 112)
    for angle in [-15, 15]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        augs.append(cv2.warpAffine(image, M, (w, h)))
    for factor in [1.2, 0.8]:
        aug = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        augs.append(aug)
    noise = (np.random.randn(h, w, 3) * 10).astype(np.uint8)
    augs.append(cv2.add(image, noise))
    M = cv2.getRotationMatrix2D(center, 0, 1.1)
    augs.append(cv2.warpAffine(image, M, (w, h)))
    return augs

def detect_motion(frame):
    global last_gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)
    if last_gray is None:
        last_gray = gray
        return False, None
    frame_delta = cv2.absdiff(last_gray, gray)
    thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    motion_detected = False
    best_roi = None
    for contour in contours:
        if cv2.contourArea(contour) < 800: continue
        motion_detected = True
        (x, y, w, h) = cv2.boundingRect(contour)
        height, width = frame.shape[:2]
        center_x, center_y = x + w//2, y + h//2
        if (width*0.1 < center_x < width*0.9) and (height*0.1 < center_y < height*0.9):
            best_roi = frame[y:y+h, x:x+w]
            break
    last_gray = gray
    return motion_detected, best_roi

@app.get("/stats")
async def get_stats():
    return db.get_stats()

@app.get("/objects")
async def get_objects():
    objects = db.get_all_objects()
    # Add first image preview for each object
    for obj in objects:
        label = obj['label']
        label_dir = os.path.join("dataset", label)
        if os.path.exists(label_dir):
            imgs = sorted(os.listdir(label_dir))
            if imgs:
                obj['preview_url'] = f"/dataset/{label}/{imgs[0]}"
    return objects

@app.delete("/objects/{label}")
async def delete_object(label: str):
    # 1. Remove from DB
    db.delete_object(label)
    # 2. Remove from KnowledgeBase
    kb.delete_object(label)
    # 3. Remove from Dataset (disk)
    label_dir = os.path.join("dataset", label)
    if os.path.exists(label_dir):
        shutil.rmtree(label_dir)
    return {"status": "deleted", "label": label}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Client connected")
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            msg_type = message.get("type", "frame")
            frame_data = message.get("frame")
            if not frame_data: continue
            frame = decode_base64_image(frame_data)
            if frame is None: continue

            if msg_type == "learn":
                label = message.get("label", "Unknown").strip()
                shot_index = message.get("shot", 0)
                batch_features, batch_labels = [], []
                frame_small = cv2.resize(frame, (224, 224))
                
                features = extractor.extract_from_preprocessed(frame_small)
                if features is not None:
                    batch_features.append(features)
                    batch_labels.append(label)
                    aug_images = apply_augmentations(frame_small)
                    for aug_img in aug_images:
                        aug_features = extractor.extract_from_preprocessed(aug_img)
                        if aug_features is not None:
                            batch_features.append(aug_features)
                            batch_labels.append(label)
                    kb.add_examples(batch_features, batch_labels)
                    db.register_object(label)
                    db.log_learning_event(label, shot_index, len(kb.labels))
                    label_dir = os.path.join("dataset", label)
                    if not os.path.exists(label_dir): os.makedirs(label_dir)
                    img_name = f"{label}_{int(time.time())}_{shot_index}.jpg"
                    cv2.imwrite(os.path.join(label_dir, img_name), frame)
                    await websocket.send_json({"status": "learned_shot", "label": label, "shot": shot_index, "total_examples": len(kb.labels)})
            else:
                motion, roi = detect_motion(frame)
                target_img = roi if roi is not None else frame
                features = extractor.extract(target_img)
                label, confidence = kb.predict(features) if features is not None else ("Unknown", 0.0)
                await websocket.send_json({"status": "success", "label": label, "confidence": float(confidence), "motion": motion})
    except WebSocketDisconnect:
        print("Client disconnected")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
