import requests
import json
import base64
import os
import time
from pathlib import Path

class OCRClient:
    def __init__(self, base_url="http://127.0.0.1:8000"):
        self.base_url = base_url
        self.ocr_endpoint = f"{base_url}/ocr/"
        
    def check_health(self):
        """Check if OCR service is available"""
        try:
            response = requests.get(self.ocr_endpoint)
            return response.json()
        except Exception as e:
            return {"error": str(e), "status": "error"}
    
    def process_images_multipart(self, image_paths):
        """Send images using multipart/form-data"""
        files = {}
        
        for i, path in enumerate(image_paths):
            if os.path.exists(path):
                files[f'image_{i}'] = open(path, 'rb')
            else:
                print(f"Warning: File {path} not found")
        
        try:
            response = requests.post(self.ocr_endpoint, files=files)
            return response.json()
        except Exception as e:
            return {"error": str(e), "status": "error"}
        finally:
            # Close all opened files
            for file in files.values():
                file.close()
    
    def process_images_json(self, image_paths):
        """Send images as base64 encoded JSON"""
        images_data = []
        
        for path in image_paths:
            if os.path.exists(path):
                try:
                    with open(path, 'rb') as img_file:
                        img_base64 = base64.b64encode(img_file.read()).decode('utf-8')
                        images_data.append({
                            'filename': os.path.basename(path),
                            'data': img_base64
                        })
                except Exception as e:
                    print(f"Error reading {path}: {e}")
            else:
                print(f"Warning: File {path} not found")
        
        payload = {'images': images_data}
        
        try:
            response = requests.post(
                self.ocr_endpoint, 
                json=payload,
                headers={'Content-Type': 'application/json'}
            )
            return response.json()
        except Exception as e:
            return {"error": str(e), "status": "error"}
    
    def process_single_image(self, image_path):
        """Process a single image"""
        return self.process_images_multipart([image_path])
    
    def print_results(self, response):
        """Pretty print the API response"""
        print("="*80)
        print(f"STATUS: {response.get('status', 'unknown')}")
        print(f"MESSAGE: {response.get('message', 'No message')}")
        
        if 'summary' in response:
            summary = response['summary']
            print(f"\nSUMMARY:")
            print(f"  Total Images: {summary.get('total_images', 0)}")
            print(f"  Successful: {summary.get('successful', 0)}")
            print(f"  Failed: {summary.get('failed', 0)}")
            print(f"  Processing Time: {summary.get('processing_time_seconds', 0)}s")
            if 'average_time_per_image' in summary:
                print(f"  Avg Time/Image: {summary.get('average_time_per_image', 0)}s")
        
        if 'results' in response:
            print(f"\nRESULTS:")
            for result in response['results']:
                print(f"  📁 {result.get('filename', 'unknown')}")
                print(f"     Status: {result.get('status', 'unknown')}")
                if result.get('text'):
                    print(f"     Text: {result['text']}")
                if result.get('error'):
                    print(f"     Error: {result['error']}")
                print()
        
        if 'all_text' in response:
            print(f"ALL EXTRACTED TEXT:")
            for i, text in enumerate(response['all_text'], 1):
                print(f"  {i}. {text}")
        
        print("="*80)

def main():
    # Configuration
    API_BASE_URL = "http://127.0.0.1:8000"  # Change this to your Django server URL
    IMAGE_FOLDER = "./test_imgs"  # Change this to your test images folder
    
    client = OCRClient(API_BASE_URL)
    
    # 1. Health Check
    print("🔍 Checking OCR service health...")
    health_response = client.check_health()
    print(f"Service Status: {health_response.get('status')}")
    print(f"Model Available: {health_response.get('model_available')}")
    print(f"Model Name: {health_response.get('model_name')}")
    print(f"Device: {health_response.get('device')}")
    print()
    
    if health_response.get('status') != 'success':
        print("❌ OCR service is not available. Exiting...")
        return
    
    # 2. Get test images
    if os.path.exists(IMAGE_FOLDER):
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
        image_files = [
            os.path.join(IMAGE_FOLDER, f) 
            for f in sorted(os.listdir(IMAGE_FOLDER))
            if f.lower().endswith(image_extensions)
        ]
    else:
        print(f"❌ Test image folder '{IMAGE_FOLDER}' not found.")
        print("Please create the folder and add some test images, or update the IMAGE_FOLDER path.")
        return
    
    if not image_files:
        print(f"❌ No image files found in '{IMAGE_FOLDER}'")
        return
    
    print(f"📸 Found {len(image_files)} images to process:")
    for img in image_files:
        print(f"  - {os.path.basename(img)}")
    print()
    
    # 3. Test single image processing
    if image_files:
        print("🔄 Testing single image processing (multipart)...")
        single_response = client.process_single_image(image_files[0])
        client.print_results(single_response)
        time.sleep(1)
    
    # 4. Test multiple images - multipart method
    if len(image_files) > 1:
        print("🔄 Testing multiple images processing (multipart)...")
        multi_response = client.process_images_multipart(image_files[:5])  # Limit to 5 images
        client.print_results(multi_response)
        time.sleep(1)
    
    # 5. Test multiple images - JSON method
    if len(image_files) > 1:
        print("🔄 Testing multiple images processing (JSON base64)...")
        json_response = client.process_images_json(image_files[:3])  # Limit to 3 images for base64
        client.print_results(json_response)
    
    print("✅ All tests completed!")

def test_with_sample_data():
    """Test function that doesn't require actual image files"""
    client = OCRClient("http://localhost:8000")
    
    # Health check
    print("🔍 Health Check:")
    health = client.check_health()
    client.print_results(health)
    
    # You can add sample base64 image data here for testing
    print("\n💡 To test with actual images:")
    print("1. Create a 'test_images' folder")
    print("2. Add some image files (.png, .jpg, etc.)")
    print("3. Run the main() function")

if __name__ == "__main__":
    # Choose which test to run
    choice = input("Run with actual images? (y/n): ").strip().lower()
    
    if choice == 'y':
        main()
    else:
        test_with_sample_data()