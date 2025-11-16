## Helmet Detection with YOLOv8n

<p align="center">
    <img src="images/thumbnail.jpg" width=500>
</p>

A lightweight, real-time object detector for “helmet” vs “no_helmet” built with Ultralytics YOLOv8n. The model is fine-tuned, and evaluated with the result of 90% accuracy.

### Model

Model repository - [HuggingFace](https://huggingface.co/iam-tsr/yolov8n-helmet-detection)

### Usage

```bash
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
```

### Contributor
- [Ansh Chauhan](https://github.com/Anshchauhanhub)
- [Harshit Saini](https://github.com/sainiharshit322)
- [Tushar Soni](https://github.com/iam-tsr)
