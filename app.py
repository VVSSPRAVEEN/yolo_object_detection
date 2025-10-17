import io
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from ultralytics import YOLO

app = FastAPI()
model = YOLO('yolov8n.pt')
class_names = model.model.names
TARGET_CLASSES = ["car", "truck"]
target_class_ids = [k for k, v in class_names.items() if v in TARGET_CLASSES]

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')

    results = model(img)
    detections = []
    for r in results:
        for box, conf, cls in zip(r.boxes.xyxy.cpu().numpy(),
                                  r.boxes.conf.cpu().numpy(),
                                  r.boxes.cls.cpu().numpy().astype(int)):
            if cls in target_class_ids:
                out = {
                    "class_name": class_names[cls],
                    "confidence": float(conf),
                    "bbox": [float(c) for c in box]  # [x_min, y_min, x_max, y_max]
                }
                detections.append(out)
    return JSONResponse(content={"detections": detections})