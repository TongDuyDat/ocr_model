import sys
import os
import numpy as np
import torch
import onnxruntime as ort

# Add parent directory to path to import project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.image_processing import load_image_from_file

def main():
    # Path to your exported ONNX model
    onnx_path = '../path/to/your/model.onnx'
    
    # Create ONNX Runtime session
    ort_session = ort.InferenceSession(onnx_path)
    
    # Load and process image
    image_path = '../path/to/your/image.jpg'
    img = load_image_from_file(image_path)
    
    # Convert to numpy for ONNX Runtime
    img_np = img.numpy()
    
    # Run inference
    ort_inputs = {ort_session.get_inputs()[0].name: img_np}
    memory = ort_session.run(None, ort_inputs)
    
    print(f"Memory shape: {memory[0].shape}")
    
    # At this point, you would typically pass this memory to a decoder
    # or perform further processing to get the final recognition result

if __name__ == "__main__":
    main()