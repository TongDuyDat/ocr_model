import torch
import torch.nn as nn
from vietocr.model.transformerocr import VietOCR
from vietocr.model.vocab import Vocab

class EncoderWrapper(nn.Module):
    """
    Wrapper model for the encoder part of VietOCR.
    Implements the image->cnn->encode pipeline to obtain memory.
    """
    
    def __init__(self, model_config, vocab_path):
        super(EncoderWrapper, self).__init__()
        self.vocab = Vocab(vocab_path)
        self.model = VietOCR(
            len(self.vocab),
            model_config['backbone'],
            model_config['cnn'],
            model_config['transformer'],
            model_config['seq_modeling'],
        )
        
    def forward(self, img):
        """
        Process image through CNN and encoder
        
        Args:
            img: tensor of shape (batch_size, channels, height, width)
            
        Returns:
            memory: encoder output (memory)
        """
        # Extract features using CNN
        src = self.model.cnn(img)
        
        # Process through encoder
        memory = self.model.transformer.forward_encoder(src)
        
        return memory
    
    def load_weights(self, checkpoint_path):
        """Load weights from a checkpoint file"""
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
        self.model.load_state_dict(checkpoint)
        self.eval()
        
    @torch.no_grad()
    def get_memory(self, img):
        """Helper function to get memory with no_grad context"""
        return self(img)