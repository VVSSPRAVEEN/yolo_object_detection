from ultralytics import YOLO
from PIL import Image, ImageDraw
import os

# Target classes—edit if you want more classes!
TARGET_CLASSES = ["person", "car", "truck"]

# Load model and class names
model = YOLO('yolov8n.pt')
class_names = model.model.names
target_class_ids = [k for k, v in class_names.items() if v in TARGET_CLASSES]

os.makedirs('outputs', exist_ok=True)

for i, img_path in enumerate(sorted(os.listdir('test_images'))[:5]):  # processes 5 images
    img_full_path = os.path.join('test_images', img_path)
    results = model(img_full_path)
    im = Image.open(img_full_path).convert('RGB')
    draw = ImageDraw.Draw(im)

    # Draw boxes for our classes
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)

        for box, score, class_id in zip(boxes, scores, classes):
            if class_id in target_class_ids:
                label = f"{class_names[class_id]} {score:.2f}"
                draw.rectangle(list(box), outline="red", width=3)
                draw.text((box[0], box[1] - 10), label, fill="red")
        if all(class_id not in target_class_ids for class_id in classes):
            draw.text((10, 10), "NO TARGET DETECTED", fill="red")
    # Save every image, even if no detection
    out_path = f"outputs/result{i+1}.jpg"
    im.save(out_path)
    print(f"Saved {out_path}")