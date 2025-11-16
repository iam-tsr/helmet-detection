from ultralytics import YOLO
from huggingface_hub import hf_hub_download

repo_id = "iam-tsr/yolov8n-helmet-detection"
filename = "best.pt"

local_filepath = hf_hub_download(repo_id=repo_id, filename=filename)

# Load downloaded model
model = YOLO(local_filepath)

# Run inference
result_many = model.predict(
    source="images/image.png",
    save=False,
    show=True,
)
