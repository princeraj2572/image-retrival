# ImageVisualSearch

Give it a photo. It finds the objects, reads the text, shows similar images and searches the web.

The code is in [`ImageVisualSearch/`](ImageVisualSearch), which has its own [README](ImageVisualSearch/README.md) and [install guide](ImageVisualSearch/INSTALL.md).

## How it works

1. YOLOv8 lists the objects in the photo.
2. Tesseract reads any text, after the image is cleaned up.
3. ResNet50 turns the image into an embedding, and FAISS finds the closest images in your own collection.
4. The objects and text become a web search query.

## Built with

Python, PyTorch, YOLOv8, ResNet50, FAISS, Tesseract OCR, OpenCV and Gradio.

## Run it

Install [Tesseract](https://github.com/tesseract-ocr/tesseract) first, then:

```bash
cd ImageVisualSearch
pip install -r requirements.txt
cp .env.example .env
python ui/app.py
```

Open <http://localhost:7860>.

`modules/train_yolo.py` fine-tunes YOLO on your own data, and `evaluate_all.py` measures detection, OCR and similarity. No accuracy results are saved in this repo yet.

## Licence

[MIT](LICENSE)
