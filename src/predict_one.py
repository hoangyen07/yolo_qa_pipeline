"""Run YOLO on an image and print out the detected bounding boxes."""
import sys
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import ASSETS

image = sys.argv[1] if len(sys.argv) > 1 else ASSETS / "bus.jpg"

model = YOLO("yolo26n.pt")  # lần đầu sẽ tự tải model
result = model.predict(image, device="cpu", conf=0.25)[0]

for box in result.boxes:
    name = result.names[int(box.cls)]
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(f"{name:10} conf={float(box.conf):.2f}  box=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")

output_dir = Path("result")
output_dir.mkdir(exist_ok=True)
output_path = output_dir / f"result_{datetime.now():%Y%m%d_%H%M%S}.jpg"
result.save(str(output_path))
print(f"Output saved {output_path}")
