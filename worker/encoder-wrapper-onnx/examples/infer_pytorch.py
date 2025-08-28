import torch
import sys
import os
from PIL import Image

# Add parent directory to path to import project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model.encoder_wrapper import EncoderWrapper
from src.utils.image_processing import load_image_from_file
from vietocr.tool.translate import translate

def main():
    # Model configuration
    model_config = {
        'backbone': 'vgg19_bn',
        'cnn': {
            'pretrained': True
        },
        'transformer': {
            'd_model': 512,
            'nhead': 8,
            'num_encoder_layers': 6,
            'num_decoder_layers': 6,
            'dim_feedforward': 2048,
            'dropout': 0.1
        },
        'seq_modeling': 'transformer'
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vocab_path = '../path/to/your/vocab.txt'
    weights_path = '../path/to/your/weights.pth'
    
    # Initialize encoder wrapper
    encoder = EncoderWrapper(model_config, vocab_path)
    encoder.load_weights(weights_path)
    encoder = encoder.to(device)
    
    # Load and process image
    image_path = '../path/to/your/image.jpg'
    img = load_image_from_file(image_path)
    img = img.to(device)
    
    # Get memory from encoder
    memory = encoder(img)
    
    # Use memory for recognition (similar to translate function)
    # This part would typically be implemented in your decoder or another component
    print(f"Memory shape: {memory.shape}")
    
    # Example of how you might use this with the existing translate function:
    # result, probs = translate(img, encoder.model)
    # print(f"Recognition result: {result}")

if __name__ == "__main__":
    main()