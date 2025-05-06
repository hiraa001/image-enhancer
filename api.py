import os
import io
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import uvicorn
from collections import OrderedDict
import requests
import urllib.request
from typing import Optional

# ------------------------------ MODEL DEFINITION ------------------------------

class ResidualDenseBlock(nn.Module):
    """Residual Dense Block for RRDB."""
    
    def __init__(self, num_feat=64, num_grow_ch=32):
        super(ResidualDenseBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, num_feat, num_grow_ch=32):
        super(RRDB, self).__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Networks consisting of Residual in Residual Dense Block, used in Real-ESRGAN."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4):
        super(RRDBNet, self).__init__()
        self.scale = scale
        
        # If scale is 2 or 1, use pixel unshuffle to reduce resolution first
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16
            
        # First convolution
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        
        # RRDB blocks
        self.body = nn.ModuleList()
        for i in range(num_block):
            self.body.append(RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch))
        
        # Convolution after body blocks
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        
        # Upsampling layers
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        
        # Final layers
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        
        # Activation function
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        # Pixel unshuffle for scale = 1 or 2
        if self.scale == 2:
            feat = pixel_unshuffle(x, scale=2)
        elif self.scale == 1:
            feat = pixel_unshuffle(x, scale=4)
        else:
            feat = x
            
        # First convolution
        feat = self.conv_first(feat)
        
        # RRDB blocks
        body_feat = feat.clone()
        for i, block in enumerate(self.body):
            body_feat = block(body_feat)
        
        # Conv after body with skip connection
        body_feat = self.conv_body(body_feat)
        feat = feat + body_feat
        
        # Upsample 2x
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        # Upsample 2x again (4x total)
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        
        # Final processing
        out = self.lrelu(self.conv_hr(feat))
        out = self.conv_last(out)
        
        return out


def pixel_unshuffle(x, scale):
    """Pixel unshuffle."""
    b, c, h, w = x.size()
    out_channel = c * (scale**2)
    assert h % scale == 0 and w % scale == 0
    h = h // scale
    w = w // scale
    x_view = x.view(b, c, h, scale, w, scale)
    return x_view.permute(0, 1, 3, 5, 2, 4).reshape(b, out_channel, h, w)


# ------------------------------ INFERENCE ENGINE ------------------------------

class RealESRGANer:
    """Real-ESRGAN inference engine"""
    
    def __init__(self, model_path, device=None, scale=4, tile_size=0, tile_pad=10):
        self.scale = scale
        self.tile_size = tile_size
        self.tile_pad = tile_pad
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Create model
        self.model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)
        
        try:
            # Load weights
            self.load_model(model_path)
        except Exception as e:
            raise RuntimeError(f"Error loading model: {e}")
    
    def load_model(self, model_path):
        """Load model weights from file"""
        # Load pretrained weights
        loadnet = torch.load(model_path, map_location=torch.device('cpu'))
        
        # Handle different model weight formats
        if 'params_ema' in loadnet:
            keyname = 'params_ema'
            print("Loading EMA parameters")
        elif 'params' in loadnet:
            keyname = 'params'
            print("Loading regular parameters")
        else:
            # Direct state dict
            model_params = loadnet
            keyname = None
            print("Loading direct state dictionary")
        
        if keyname is not None:
            model_params = loadnet[keyname]
        
        # Remove 'module.' prefix in state_dict keys
        new_state_dict = OrderedDict()
        for k, v in model_params.items():
            if k.startswith('module.'):
                name = k[7:]  # remove 'module.'
            else:
                name = k
            new_state_dict[name] = v
        
        # Try to load state dict with strict=False
        incompatible = self.model.load_state_dict(new_state_dict, strict=False)
        
        # Log any missing keys or unexpected keys
        if incompatible.missing_keys:
            print(f"Missing keys: {incompatible.missing_keys}")
        if incompatible.unexpected_keys:
            print(f"Unexpected keys: {incompatible.unexpected_keys}")
        
        # Move model to device and set to eval mode
        self.model.eval()
        self.model = self.model.to(self.device)
        print("Model loaded successfully")
    
    def pre_process(self, img):
        """Convert an image to tensor and pre-process for model input"""
        # BGR to RGB
        img = img.astype(np.float32) / 255.
        img = img[:, :, [2, 1, 0]]  # BGR to RGB
        
        # Add batch dimension and convert to tensor
        img = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
        img = img.to(self.device)
        return img
        
    def post_process(self, output):
        """Convert model output to image"""
        # Clamp to valid range and convert to CPU
        output = output.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        
        # RGB to BGR for OpenCV
        output = np.transpose(output[[2, 1, 0], :, :], (1, 2, 0))  # RGB to BGR
        
        # Scale to 8-bit range
        output = (output * 255.0).round().astype(np.uint8)
        return output
    
    def process_tile(self, img, tile_size, tile_pad):
        """Process image in tiles to avoid CUDA out-of-memory errors"""
        batch, channel, height, width = img.shape
        output_height = height * self.scale
        output_width = width * self.scale
        output = torch.zeros((batch, channel, output_height, output_width), device=self.device)
        
        # Start tile processing
        tiles_x = (width - 1) // tile_size + 1
        tiles_y = (height - 1) // tile_size + 1
        
        # For each tile
        for y in range(tiles_y):
            for x in range(tiles_x):
                # Calculate tile boundaries with padding
                ofs_x = x * tile_size
                ofs_y = y * tile_size
                
                # Input tile boundaries
                input_start_x = max(ofs_x - tile_pad, 0)
                input_end_x = min(ofs_x + tile_size + tile_pad, width)
                input_start_y = max(ofs_y - tile_pad, 0)
                input_end_y = min(ofs_y + tile_size + tile_pad, height)
                
                # Input tile
                input_tile = img[:, :, input_start_y:input_end_y, input_start_x:input_end_x]
                
                # Process tile
                with torch.no_grad():
                    output_tile = self.model(input_tile)
                
                # Output tile boundaries (no padding)
                output_start_x = input_start_x * self.scale
                output_end_x = input_end_x * self.scale
                output_start_y = input_start_y * self.scale
                output_end_y = input_end_y * self.scale
                
                # Place tile in output image
                output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] = output_tile
        
        return output
        
    def enhance(self, img):
        """Enhance an image"""
        # Check for empty or invalid input
        if img is None or img.shape[0] == 0 or img.shape[1] == 0:
            return None
            
        with torch.no_grad():
            try:
                # Convert to tensor
                img_tensor = self.pre_process(img)
                
                # Use tile processing if enabled and image is large enough
                if self.tile_size > 0 and (img.shape[0] > self.tile_size or img.shape[1] > self.tile_size):
                    print(f"Processing image in tiles (tile size: {self.tile_size}, padding: {self.tile_pad})")
                    output = self.process_tile(img_tensor, self.tile_size, self.tile_pad)
                else:
                    output = self.model(img_tensor)
                
                # Convert back to numpy image
                output_img = self.post_process(output)
                return output_img
                
            except Exception as e:
                print(f"Error during enhancement: {str(e)}")
                # Return upscaled original image as fallback
                return cv2.resize(img, (img.shape[1] * self.scale, img.shape[0] * self.scale), 
                                 interpolation=cv2.INTER_LANCZOS4)


# ------------------------------ API SERVER ------------------------------

# Constants
MODEL_DIR = "models"
MODEL_NAME = "RealESRGAN_x4plus"
MODEL_PATH = os.path.join(MODEL_DIR, f"{MODEL_NAME}.pth")
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

# Initialize FastAPI
app = FastAPI(
    title="RealESRGAN API",
    description="API for enhancing images using RealESRGAN_x4plus model",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create model directory
os.makedirs(MODEL_DIR, exist_ok=True)

# Global variable for model
enhancer = None

def download_model():
    """Download the model if it doesn't exist"""
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading {MODEL_NAME} model...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Model downloaded to {MODEL_PATH}")

@app.on_event("startup")
async def startup_event():
    """Initialize the model when the server starts"""
    global enhancer
    
    try:
        # Download model if it doesn't exist
        download_model()
        
        # Load the model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading {MODEL_NAME} on {device}...")
        
        enhancer = RealESRGANer(
            model_path=MODEL_PATH,
            device=device,
            scale=4,
            tile_size=400,  # Default tile size
            tile_pad=10
        )
        
        print("Model initialized successfully!")
        
    except Exception as e:
        print(f"Error initializing model: {e}")
        enhancer = None

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Simple HTML interface for uploading images"""
    html_content = """
    <!DOCTYPE html>
    <html>
        <head>
            <title>RealESRGAN Image Enhancer</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    max-width: 800px;
                    margin: 0 auto;
                    padding: 20px;
                }
                h1 {
                    color: #333;
                }
                form {
                    background-color: #f5f5f5;
                    padding: 20px;
                    border-radius: 5px;
                    margin-bottom: 20px;
                }
                input, button {
                    margin: 10px 0;
                }
                button {
                    background-color: #4CAF50;
                    color: white;
                    padding: 10px 15px;
                    border: none;
                    border-radius: 4px;
                    cursor: pointer;
                }
                button:hover {
                    background-color: #45a049;
                }
                .options {
                    margin: 15px 0;
                }
                label {
                    margin-right: 10px;
                }
            </style>
        </head>
        <body>
            <h1>RealESRGAN Image Enhancer</h1>
            <p>Upload an image to enhance it using RealESRGAN_x4plus (4x upscaler)</p>
            
            <form action="/enhance/" enctype="multipart/form-data" method="post" target="_blank">
                <div>
                    <input type="file" name="image" accept="image/*" required>
                </div>
                <div class="options">
                    <label for="tile_size">Tile Size (for large images):</label>
                    <select name="tile_size" id="tile_size">
                        <option value="0">No tiling</option>
                        <option value="400" selected>400px</option>
                        <option value="800">800px</option>
                        <option value="1200">1200px</option>
                    </select>
                </div>
                <div>
                    <button type="submit">Enhance Image</button>
                </div>
            </form>
            
            <h2>API Usage</h2>
            <p>Endpoint: <code>/enhance/</code></p>
            <p>Method: POST</p>
            <p>Parameters:</p>
            <ul>
                <li><code>image</code>: The image file to enhance</li>
                <li><code>tile_size</code>: Tile size for processing large images (optional, default: 400)</li>
            </ul>
        </body>
    </html>
    """
    return html_content

@app.post("/enhance/")
async def enhance_image(image: UploadFile = File(...), tile_size: int = Form(400)):
    """Enhance an uploaded image using RealESRGAN"""
    global enhancer
    
    # Check if model is loaded
    if enhancer is None:
        raise HTTPException(status_code=500, detail="Model not initialized. Please try again later.")
    
    try:
        # Read and validate the input image
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Get image info
        h, w, c = img.shape
        print(f"Processing image: {image.filename}, size: {w}x{h}, tile size: {tile_size}")
        
        # Configure tile size based on input
        enhancer.tile_size = tile_size if tile_size > 0 else 0
        
        # Process the image
        result = enhancer.enhance(img)
        
        # Convert the result to bytes
        is_success, buffer = cv2.imencode(".png", result)
        if not is_success:
            raise HTTPException(status_code=500, detail="Failed to encode output image")
        
        # Return the image
        return StreamingResponse(
            io.BytesIO(buffer.tobytes()), 
            media_type="image/png",
            headers={"Content-Disposition": f"attachment; filename=enhanced_{image.filename}"}
        )
        
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

# Run the server directly if the script is executed
if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=80, reload=True)