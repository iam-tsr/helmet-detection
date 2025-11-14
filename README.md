## Helmet Detection with YOLOv8n

<p align="center">
    <img src="image/image1.jpg" width=500>
</p>

A lightweight, real-time object detector for “helmet” vs “no_helmet” built with Ultralytics YOLOv8n. The project includes data download [Roboflow](https://universe.roboflow.com/learning-evidence/helmet-detection_yolov8), fine-tuning, and evaluation.

### Model

Model is available on [HuggingFace](https://huggingface.co/iam-tsr/yolov8n-helmet-detection)

### Usage
Download model manually in machine

```bash
from ultralytics import YOLO

# Load downloaded model
model = YOLO("best.pt")

result_many = model.predict(
    source="image.jpg",
    save=False,
    show=True,
)
```

### Contributor
- [Ansh Chauhan](https://github.com/Anshchauhanhub)
- [Harshit Saini](https://github.com/sainiharshit322)
- [Tushar Soni](https://github.com/iam-tsr)