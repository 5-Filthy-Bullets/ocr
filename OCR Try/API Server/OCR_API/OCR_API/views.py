import os
import time
import platform
import psutil
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch
from concurrent.futures import ThreadPoolExecutor, as_completed
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.utils.decorators import method_decorator
from django.views import View
import json
import base64
from io import BytesIO

# ----------- Global Configuration -----------
MAX_WORKERS = 6
device = None
processor = None
model = None

def initialize_model():
    global device, processor, model
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten",use_fast=True)
        model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to(device)
        return True
    except Exception as e:
        print(f"Model initialization failed: {e}")
        return False

model_loaded = initialize_model()

def process_single_image(image_data, filename):
    try:
        if isinstance(image_data, str):
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
        else:
            image = Image.open(image_data).convert("RGB")
        
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
        generated_ids = model.generate(pixel_values)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return {
            'filename': filename,
            'text': text.strip(),
            'status': 'success',
            'error': None
        }
    except Exception as e:
        return {
            'filename': filename,
            'text': None,
            'status': 'error',
            'error': str(e)
        }

def get_system_info():
    return {
        'platform': platform.system(),
        'platform_version': platform.version(),
        'architecture': platform.architecture()[0],
        'processor': platform.processor(),
        'cpu_cores': psutil.cpu_count(),
        'memory_total_gb': round(psutil.virtual_memory().total / (1024**3), 2),
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'cuda_device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'device_used': str(device)
    }


@method_decorator(csrf_exempt, name='dispatch')
class OCRView(View):
    
    def get(self, request):
        """Health check endpoint"""
        return JsonResponse({
            'status': 'success' if model_loaded else 'error',
            'model_available': model_loaded,
            'model_name': 'microsoft/trocr-large-handwritten' if model_loaded else None,
            'device': str(device) if device else None,
            'system_info': get_system_info(),
            'message': 'OCR model is ready' if model_loaded else 'OCR model failed to load'
        })
    
    def post(self, request):
        """Process OCR on uploaded images"""
        if not model_loaded:
            return JsonResponse({
                'status': 'error',
                'message': 'OCR model is not available',
                'results': [],
                'summary': {
                    'total_images': 0,
                    'successful': 0,
                    'failed': 0,
                    'processing_time_seconds': 0
                }
            }, status=500)
        
        start_time = time.time()
        
        try:
            images_to_process = []
            
            if request.FILES:
                for key, file in request.FILES.items():
                    if file.content_type.startswith('image/'):
                        images_to_process.append({
                            'data': file,
                            'filename': file.name,
                            'type': 'file'
                        })
                        
            elif request.content_type == 'application/json':
                try:
                    json_data = json.loads(request.body)
                    
                    if 'images' in json_data:
                        for i, img_data in enumerate(json_data['images']):
                            if isinstance(img_data, dict):
                                images_to_process.append({
                                    'data': img_data.get('data', ''),
                                    'filename': img_data.get('filename', f'image_{i+1}.jpg'),
                                    'type': 'base64'
                                })
                            else:
                                images_to_process.append({
                                    'data': img_data,
                                    'filename': f'image_{i+1}.jpg',
                                    'type': 'base64'
                                })
                
                except json.JSONDecodeError:
                    return JsonResponse({
                        'status': 'error',
                        'message': 'Invalid JSON format'
                    }, status=400)
            
            if not images_to_process:
                return JsonResponse({
                    'status': 'error',
                    'message': 'No images provided. Send images via form-data or JSON with base64 encoded images.'
                }, status=400)
            
            results = []
            
            if len(images_to_process) == 1:
                img = images_to_process[0]
                result = process_single_image(img['data'], img['filename'])
                results.append(result)
            else:
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                    future_to_image = {
                        executor.submit(process_single_image, img['data'], img['filename']): img 
                        for img in images_to_process
                    }
                    
                    for future in as_completed(future_to_image):
                        result = future.result()
                        results.append(result)
            
            results.sort(key=lambda x: x['filename'])
            
            successful = len([r for r in results if r['status'] == 'success'])
            failed = len([r for r in results if r['status'] == 'error'])
            processing_time = time.time() - start_time
            
            all_text = [r['text'] for r in results if r['text']]
            
            return JsonResponse({
                'status': 'success',
                'message': f'Processed {len(images_to_process)} images successfully',
                'results': results,
                'all_text': all_text,
                'summary': {
                    'total_images': len(images_to_process),
                    'successful': successful,
                    'failed': failed,
                    'processing_time_seconds': round(processing_time, 2),
                    'average_time_per_image': round(processing_time / len(images_to_process), 2)
                },
                'system_info': get_system_info()
            })
            
        except Exception as e:
            processing_time = time.time() - start_time
            return JsonResponse({
                'status': 'error',
                'message': f'Processing failed: {str(e)}',
                'results': [],
                'summary': {
                    'total_images': 0,
                    'successful': 0,
                    'failed': 0,
                    'processing_time_seconds': round(processing_time, 2)
                }
            }, status=500)