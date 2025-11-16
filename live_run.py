from ultralytics import YOLO
from itertools import islice
from huggingface_hub import hf_hub_download

repo_id = "iam-tsr/yolov8n-helmet-detection"
filename = "best.pt"

local_filepath = hf_hub_download(repo_id=repo_id, filename=filename)

# Load model
model = YOLO(local_filepath)

# Run inference
results = model(source=0, stream=True)

for r in islice(results, 1):
    r.show()