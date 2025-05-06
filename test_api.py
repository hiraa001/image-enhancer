import requests
import argparse
import os
import time
import sys
from PIL import Image
import io
import matplotlib.pyplot as plt

def test_realesrgan_api(image_path, api_url="http://localhost:80", tile_size=400, show_comparison=True):
    """
    Test the RealESRGAN API by sending an image and saving the enhanced result.
    
    Args:
        image_path: Path to the input image
        api_url: URL of the API server
        tile_size: Tile size for processing (0 for no tiling)
        show_comparison: Whether to display a comparison of original and enhanced images
    """
    # Check if the image exists
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        return False
    
    # Extract filename and create output path
    filename = os.path.basename(image_path)
    output_path = f"enhanced_{filename}"
    
    # Start timer
    start_time = time.time()
    
    # Print status
    print(f"Sending image '{filename}' to {api_url}/enhance/")
    print(f"Tile size: {tile_size}")
    
    try:
        # Open the image file
        with open(image_path, 'rb') as image_file:
            # Prepare the request
            files = {'image': (filename, image_file, 'image/jpeg')}
            data = {'tile_size': tile_size}
            
            # Send the request
            print("Sending request...")
            response = requests.post(f"{api_url}/enhance/", files=files, data=data)
            
            # Check for success
            if response.status_code == 200:
                # Save the enhanced image
                with open(output_path, 'wb') as f:
                    f.write(response.content)
                
                elapsed_time = time.time() - start_time
                print(f"Success! Enhanced image saved to '{output_path}'")
                print(f"Processing time: {elapsed_time:.2f} seconds")
                
                # Show comparison if requested
                if show_comparison:
                    # Load original and enhanced images
                    original_img = Image.open(image_path)
                    enhanced_img = Image.open(io.BytesIO(response.content))
                    
                    # Create a figure with two subplots
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
                    
                    # Display original image
                    ax1.imshow(original_img)
                    ax1.set_title(f"Original ({original_img.width}x{original_img.height})")
                    ax1.axis('off')
                    
                    # Display enhanced image
                    ax2.imshow(enhanced_img)
                    ax2.set_title(f"Enhanced ({enhanced_img.width}x{enhanced_img.height})")
                    ax2.axis('off')
                    
                    # Add a title to the figure
                    fig.suptitle(f"RealESRGAN Enhancement (Processing time: {elapsed_time:.2f}s)")
                    plt.tight_layout()
                    plt.show()
                
                return True
            else:
                print(f"Error: API returned status code {response.status_code}")
                print(f"Response: {response.text}")
                return False
                
    except requests.exceptions.ConnectionError:
        print(f"Error: Could not connect to the API at {api_url}")
        print("Make sure the server is running and the URL is correct.")
        return False
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Test RealESRGAN API")
    parser.add_argument("image_path", help="Path to the input image")
    parser.add_argument("--url", default="http://localhost:80", help="URL of the API server")
    parser.add_argument("--tile_size", type=int, default=400, 
                        help="Tile size for processing (0 for no tiling, 400 is default)")
    parser.add_argument("--no-display", action="store_true", 
                        help="Don't display comparison images")
    
    args = parser.parse_args()
    
    # Call the test function
    test_realesrgan_api(
        args.image_path, 
        api_url=args.url, 
        tile_size=args.tile_size,
        show_comparison=not args.no_display
    )