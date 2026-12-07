# Image Enhancer API

A FastAPI service that sharpens and upscales low-quality images (super-resolution) using an **RRDB network**, the architecture behind ESRGAN / Real-ESRGAN. Packaged with Docker.

| Before | After |
|---|---|
| ![Original](0014.jpg) | ![Enhanced](enhanced_0014.jpg) |

## Features

- **4× super-resolution** with an RRDBNet model (23 Residual-in-Residual Dense Blocks) built in PyTorch.
- **Tiled processing** (`tile_size`, default 400) so large images fit in memory.
- **REST API** with a simple upload page at `/` and an `/enhance/` endpoint that returns the enhanced image.
- **Docker** image that serves the API on port 80.
- `test_api.py` client to send an image, time the request and show a before/after comparison.

## Run it

**With Docker**

```bash
docker build -t image-enhancer .
docker run -p 80:80 image-enhancer
```

**Locally**

```bash
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 80
```

Then open http://localhost/ in a browser, or call the API.

## API

`POST /enhance/` (multipart form)

| Field | Type | Description |
|---|---|---|
| `image` | file | The image to enhance |
| `tile_size` | int, optional | Tile size in pixels (default `400`, `0` = no tiling) |

```bash
curl -X POST "http://localhost/enhance/" \
  -F "image=@0014.jpg" \
  -F "tile_size=400" \
  --output enhanced.jpg
```

Or with the test client:

```bash
python test_api.py 0014.jpg --url http://localhost:80 --tile_size 400
```

## Tech

Python · FastAPI · PyTorch · OpenCV · NumPy · Pillow · Docker

See `Documentation.pdf` for more detail.
