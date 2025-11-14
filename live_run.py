from ultralytics import YOLO
from itertools import islice

# Load model
model = YOLO("best.pt")

# Run inference
results = model(source=0, stream=True)

for r in islice(results, 1):
    r.show()