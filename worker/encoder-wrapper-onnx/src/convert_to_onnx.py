import os
import argparse
import torch
from PIL import Image
import yaml

from model.encoder_wrapper import EncoderWrapper
from utils.image_processing import load_image_from_file
from model.onnx_export import export_to_onnx

def parse_config(config_file):
    """Parse YAML configuration file"""
    with open(config_file, 'r', encoding='utf8') as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description="Convert VietOCR model to ONNX format")
    parser.add_argument("--config", required=True, help="Path to VietOCR config yaml file")
    parser.add_argument("--weights", required=True, help="Path to VietOCR model weights (.pth file)")
    parser.add_argument("--vocab", required=True, help="Path to vocabulary file")
    parser.add_argument("--output", required=True, help="Output path for ONNX model")
    parser.add_argument("--sample_image", required=True, help="Sample image for tracing")
    parser.add_argument("--image_height", type=int, default=32, help="Image height for preprocessing")
    parser.add_argument("--min_width", type=int, default=32, help="Minimum image width")
    parser.add_argument("--max_width", type=int, default=512, help="Maximum image width")
    parser.add_argument("--device", default="cpu", help="Device to use (cuda or cpu)")
    
    args = parser.parse_args()
    
    # Check if files exist
    for path_arg in ['config', 'weights', 'vocab', 'sample_image']:
        if not os.path.exists(getattr(args, path_arg)):
            raise FileNotFoundError(f"File not found: {getattr(args, path_arg)}")
    
    # Load configuration
    config = parse_config(args.config)
    device = torch.device(args.device)
    
    print(f"Creating EncoderWrapper model...")
    # Initialize encoder wrapper
    model_config = {
        'backbone': config.get('backbone', 'vgg19_bn'),
        'cnn': config.get('cnn', {'pretrained': True}),
        'transformer': config.get('transformer', {
            'd_model': 512,
            'nhead': 8,
            'num_encoder_layers': 6,
            'num_decoder_layers': 6,
            'dim_feedforward': 2048,
            'dropout': 0.1
        }),
        'seq_modeling': config.get('seq_modeling', 'transformer')
    }
    
    encoder = EncoderWrapper(model_config, args.vocab)
    
    print(f"Loading weights from {args.weights}...")
    encoder.load_weights(args.weights)
    encoder = encoder.to(device)
    encoder.eval()
    
    # Prepare sample input for tracing
    print(f"Loading sample image from {args.sample_image}...")
    img = load_image_from_file(
        args.sample_image, 
        image_height=args.image_height,
        image_min_width=args.min_width,
        image_max_width=args.max_width
    )
    img = img.to(device)
    
    # Configure dynamic axes for variable batch size and image dimensions
    dynamic_axes = {
        "input_image": {0: "batch_size", 2: "height", 3: "width"},
        "encoder_memory": {0: "sequence_length", 1: "batch_size"}
    }
    
    print(f"Exporting model to ONNX format...")
    # Export model to ONNX
    export_to_onnx(
        encoder, 
        img,
        args.output,
        input_names=["input_image"],
        output_names=["encoder_memory"],
        dynamic_axes=dynamic_axes
    )
    
    print(f"Model successfully converted to ONNX and saved at {args.output}")
    print(f"Input shape: {img.shape}")
    
    # Verify with a forward pass
    with torch.no_grad():
        memory = encoder(img)
        print(f"Output memory shape: {memory.shape}")
    
if __name__ == "__main__":
    main()