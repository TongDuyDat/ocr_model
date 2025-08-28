import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
from torch.onnx import dynamo_export
sys.path.append("vietocr")

from export.export_encode import EncoderWrapper
from model.transformerocr import VietOCR
from model.vocab import Vocab
from tool.translate import process_input
from tool.config import Cfg
from PIL import Image

class DecoderWrapper(nn.Module):
    """
    Simple decoder wrapper that only performs one forward step.
    The translation loop will be handled externally.
    """
    
    def __init__(self, model_config):
        super(DecoderWrapper, self).__init__()
        self.vocab = Vocab(model_config['vocab'])
        self.model = VietOCR(
            len(self.vocab),
            model_config['backbone'],
            model_config['cnn'],
            model_config['transformer'],
            model_config['seq_modeling'],
        )
        
    def forward(self, memory, tgt_inp):
        """
        Single forward pass through decoder
        
        Args:
            memory: encoder output (memory) - shape: (T, N, E)
            tgt_inp: target input sequence - shape: (seq_len, N)
            
        Returns:
            output: decoder output logits - shape: (seq_len, N, vocab_size)
        """
        decoder_outputs, memory = self.model.transformer.forward_decoder(tgt_inp, memory)
        return decoder_outputs, memory
    
    def load_weights(self, checkpoint_path):
        """Load weights from a checkpoint file"""
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
        self.model.load_state_dict(checkpoint)
        self.eval()

def export_decoder_to_onnx(model, sample_memory, sample_tgt_inp, output_path, 
                          input_names=None, output_names=None, dynamic_axes=None):
    """
    Export DecoderWrapper model to ONNX format
    """
    if input_names is None:
        input_names = ["encoder_memory", "target_input"]
    
    if output_names is None:
        output_names = ["decoder_output", "decoder_memory"]

    if dynamic_axes is None:
        dynamic_axes = {
            "encoder_memory": {0: "memory_seq_length", 1: "batch_size"},
            "target_input": {0: "target_seq_length", 1: "batch_size"},
            "decoder_output": {0: "target_seq_length", 1: "batch_size"},
            "decoder_memory": {0: "memory_seq_length", 1: "batch_size"}  # Fixed: should be memory_seq_length
        }
    
    print(f"Sample memory shape: {sample_memory.shape}")
    print(f"Sample target input shape: {sample_tgt_inp.shape}")
    print(f"Dynamic axes: {dynamic_axes}")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Xuất ONNX với dynamo_export
    torch.onnx.export(
        model,
        (sample_memory, sample_tgt_inp),
        output_path,
        opset_version=14,
        input_names=["decoder_memory", "tgt_inp"],
        output_names=["decoder_output", "decoder_memory"],
        dynamic_shapes={
            "memory": {0: "memory_seq_length", 1: "batch_size"},
            "tgt_inp": {0: "target_seq_length", 1: "batch_size"},
        },
        dynamo=True,
    )

    print(f"✅ Exported decoder to {output_path}")
    
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX decoder model verification successful!")
        
        # Print model input/output info
        print("Model inputs:")
        for inp in onnx_model.graph.input:
            print(f"  {inp.name}: {[d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]}")
        print("Model outputs:")
        for out in onnx_model.graph.output:
            print(f"  {out.name}: {[d.dim_value if d.dim_value > 0 else d.dim_param for d in out.type.tensor_type.shape.dim]}")
            
    except Exception as e:
        print(f"ONNX decoder model verification failed: {e}")
def create_sample_inputs(config, img_path):
    """Create sample inputs for decoder export"""
    img = Image.open(img_path)
    # img = img.resize((1133, 227))  # Resize to a fixed size for testing
    img = process_input(
        img,
        config["dataset"]["image_height"],
        config["dataset"]["image_min_width"],
        config["dataset"]["image_max_width"],
    )
    # Tensor for PyTorch
    img_torch = img.clone()
    encoder = EncoderWrapper(config)
    encoder.load_weights(config["weights"])
    encoder.eval()  # safety: disable dropout/batchnorm updates
    with torch.no_grad():
        memory_torch = encoder(img_torch)
    batch_size = 1
    target_seq_len = 1  # thay vì 1
    sample_tgt_inp = torch.ones(target_seq_len, batch_size, dtype=torch.long)
    sample_tgt_inp[0, :] = 1  # SOS token
    
    return memory_torch, sample_tgt_inp

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export DecoderWrapper model to ONNX format")
    parser.add_argument("--config", required=True, help="Path to model config file")
    parser.add_argument("--output", required=True, help="Path to output ONNX file")
    parser.add_argument("--sample_image", required=True, help="Path to sample image for inference")
    
    args = parser.parse_args()
    
    config = Cfg.load_config_from_file(args.config)
    sample_memory, sample_tgt_inp = create_sample_inputs(config, args.sample_image)

    decoder = DecoderWrapper(config)
    decoder.load_weights(config["weights"])
    
    export_decoder_to_onnx(decoder, sample_memory, sample_tgt_inp, args.output)