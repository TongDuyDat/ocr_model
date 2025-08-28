import argparse
import os
import torch
import numpy as np
import onnxruntime as ort
from PIL import Image
import sys
sys.path.append("vietocr")

from tool.config import Cfg
from export.export_encode import EncoderWrapper
from export.export_decode import DecoderWrapper
from tool.translate import process_input
from model.vocab import Vocab
from torch.nn.functional import log_softmax, softmax


def parse_args():
    parser = argparse.ArgumentParser(description="Test Decoder (PyTorch ↔ ONNX) and Text Recognition")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the VietOCR config file",
    )
    parser.add_argument(
        "--sample_image",
        type=str,
        required=True,
        help="Path to a sample image for inference",
    )
    parser.add_argument(
        "--encoder_onnx",
        type=str,
        required=True,
        help="Path to the exported ONNX encoder model",
    )
    parser.add_argument(
        "--decoder_onnx",
        type=str,
        required=True,
        help="Path to the exported ONNX decoder model",
    )
    return parser.parse_args()


def test_decoder_comparison(config, sample_memory, sample_tgt_inp, decoder_onnx_path):
    """Test decoder PyTorch vs ONNX comparison"""
    print("\n=== Testing Decoder PyTorch vs ONNX ===")
    
    # PyTorch decoder
    decoder = DecoderWrapper(config)
    decoder.load_weights(config["weights"])
    decoder.eval()
    
    with torch.no_grad():
        decoder_output_torch, memory_output_torch = decoder(sample_memory, sample_tgt_inp)
        decoder_output_np = decoder_output_torch.cpu().numpy()
        memory_output_np = memory_output_torch.cpu().numpy()
    
    # ONNX decoder
    if not os.path.isfile(decoder_onnx_path):
        raise FileNotFoundError(f"ONNX decoder model not found: {decoder_onnx_path}")
    
    ort_session = ort.InferenceSession(
        decoder_onnx_path,
        providers=["CPUExecutionProvider"]
    )
    
    ort_inputs = {
        ort_session.get_inputs()[0].name: sample_memory.cpu().numpy(),
        ort_session.get_inputs()[1].name: sample_tgt_inp.cpu().numpy()
    }
    ort_outputs = ort_session.run(None, ort_inputs)
    decoder_output_onnx, memory_output_onnx = ort_outputs[0], ort_outputs[1]
    
    # Comparison
    print("Decoder Output PyTorch shape:", decoder_output_np.shape)
    print("Decoder Output ONNX shape:", decoder_output_onnx.shape)
    decoder_mae = np.mean(np.abs(decoder_output_np - decoder_output_onnx))
    print("Decoder Output Mean Absolute Error:", decoder_mae)
    decoder_close = np.allclose(decoder_output_np, decoder_output_onnx, atol=1e-4)
    print("Decoder Outputs close within tolerance (1e-4):", decoder_close)
    
    print("Memory Output PyTorch shape:", memory_output_np.shape)
    print("Memory Output ONNX shape:", memory_output_onnx.shape)
    memory_mae = np.mean(np.abs(memory_output_np - memory_output_onnx))
    print("Memory Output Mean Absolute Error:", memory_mae)
    memory_close = np.allclose(memory_output_np, memory_output_onnx, atol=1e-4)
    print("Memory Outputs close within tolerance (1e-4):", memory_close)
    
    return decoder_close and memory_close


def text_recognition_pytorch(config, img_path, max_seq_length=15):
    """Complete text recognition using PyTorch models"""
    print("\n=== PyTorch Text Recognition ===")
    
    # Load image
    img = Image.open(img_path)
    img = img.resize((1133, 227))
    img_processed = process_input(
        img,
        config["dataset"]["image_height"],
        config["dataset"]["image_min_width"],
        config["dataset"]["image_max_width"],
    )
    
    # Load models
    encoder = EncoderWrapper(config)
    encoder.load_weights(config["weights"])
    encoder.eval()
    
    decoder = DecoderWrapper(config)
    decoder.load_weights(config["weights"])
    decoder.eval()
    
    vocab = Vocab(config['vocab'])
    
    with torch.no_grad():
        # Encode
        memory = encoder(img_processed)
        
        # Decode iteratively
        batch_size = 1
        sos_token = 1
        eos_token = 2
        
        # Initialize with SOS token
        tgt_inp = torch.tensor([[1]], dtype=torch.long)  # (1, 1)
        predicted_ids = [sos_token]
        
        for step in range(max_seq_length):
            # Forward through decoder
            print(f"Step {step}: tgt_inp shape: {tgt_inp}, memory shape: {memory.shape}")
            tgt_inp = torch.tensor([predicted_ids], dtype=torch.long)  # (1, 1)
            tgt_inp = tgt_inp.T  # (seq_len, batch_size)
            decoder_output, _ = decoder(memory, tgt_inp)
            
            # Get the last token's logits and apply softmax
            last_token_logits = decoder_output[-1, 0, :]  # Last token, first batch
            probabilities = softmax(last_token_logits, dim=0)
            
            # Get predicted token
            predicted_id = torch.argmax(probabilities).item()
            predicted_ids.append(predicted_id)
            
            # Stop if EOS token
            if predicted_id == eos_token:
                break
            
            # Prepare next input (append predicted token)
            new_token = torch.tensor([[predicted_id]], dtype=torch.long)
            tgt_inp = torch.cat([tgt_inp, new_token], dim=0)
    
    # Decode to text
    text = vocab.decode(predicted_ids)
    print(f"PyTorch Recognition Result: '{text}'")
    
    return text, predicted_ids


def text_recognition_onnx(config, img_path, encoder_onnx_path, decoder_onnx_path, max_seq_length=128):
    """Complete text recognition using ONNX models"""
    print("\n=== ONNX Text Recognition ===")
    
    # Load image
    img = Image.open(img_path)
    img = img.resize((1133, 227))
    img_processed = process_input(
        img,
        config["dataset"]["image_height"],
        config["dataset"]["image_min_width"],
        config["dataset"]["image_max_width"],
    )
    img_np = img_processed.cpu().numpy()
    
    vocab = Vocab(config['vocab'])
    
    # Load ONNX models
    encoder_session = ort.InferenceSession(encoder_onnx_path, providers=["CPUExecutionProvider"])
    decoder_session = ort.InferenceSession(decoder_onnx_path, providers=["CPUExecutionProvider"])
    
    # Print input/output info for debugging
    print("Decoder input info:")
    for inp in decoder_session.get_inputs():
        print(f"  {inp.name}: {inp.shape}")
    print("Decoder output info:")
    for out in decoder_session.get_outputs():
        print(f"  {out.name}: {out.shape}")
    
    # Encode
    encoder_inputs = {encoder_session.get_inputs()[0].name: img_np}
    memory = encoder_session.run(None, encoder_inputs)[0]
    print(f"Initial memory shape: {memory.shape}")
    
    # Decode iteratively
    sos_token = 1
    eos_token = 2
    
    # Initialize with SOS token
    tgt_inp = np.array([[sos_token]], dtype=np.int64)  # (1, 1)
    predicted_ids = [sos_token]
    
    for step in range(max_seq_length):
        print(f"Step {step}: tgt_inp shape: {tgt_inp.shape}, memory shape: {memory.shape}")
        
        # Forward through decoder
        decoder_inputs = {
            decoder_session.get_inputs()[0].name: memory,
            decoder_session.get_inputs()[1].name: tgt_inp
        }
        
        try:
            decoder_outputs = decoder_session.run(None, decoder_inputs)
            decoder_output, memory = decoder_outputs[0], decoder_outputs[1]
            
            print(f"Decoder output shape: {decoder_output.shape}")
            print(f"Updated memory shape: {memory.shape}")
            
            # Get the last token's logits and apply softmax
            last_token_logits = decoder_output[-1, 0, :]  # Last token, first batch
            probabilities = softmax(torch.tensor(last_token_logits), dim=0).numpy()
            
            # Get predicted token
            predicted_id = np.argmax(probabilities)
            predicted_ids.append(int(predicted_id))
            
            print(f"Predicted token: {predicted_id}")
            
            # Stop if EOS token
            if predicted_id == eos_token:
                print("EOS token reached")
                break
            
            # Prepare next input (append predicted token)
            new_token = np.array([[predicted_id]], dtype=np.int64)  # (1, 1)
            tgt_inp = np.concatenate([tgt_inp, new_token], axis=0)  # Concatenate along sequence dimension
            
        except Exception as e:
            print(f"Error at step {step}: {e}")
            print(f"Input shapes - memory: {memory.shape}, tgt_inp: {tgt_inp.shape}")
            break
    
    # Decode to text
    text = vocab.decode(predicted_ids)
    print(f"ONNX Recognition Result: '{text}'")
    
    return text, predicted_ids


def main():
    args = parse_args()
    
    # Load configuration
    config = Cfg.load_config_from_file(args.config)
    
    # Prepare sample inputs for decoder testing
    img = Image.open(args.sample_image)
    img = img.resize((1133, 227))
    img_processed = process_input(
        img,
        config["dataset"]["image_height"],
        config["dataset"]["image_min_width"],
        config["dataset"]["image_max_width"],
    )
    
    # Get encoder output (memory) for decoder testing
    encoder = EncoderWrapper(config)
    encoder.load_weights(config["weights"])
    encoder.eval()
    
    with torch.no_grad():
        sample_memory = encoder(img_processed)
    
    # Create sample target input
    batch_size = 1
    target_seq_len = 1
    sample_tgt_inp = torch.ones(target_seq_len, batch_size, dtype=torch.long)
    sample_tgt_inp[0, :] = 1  # SOS token
    
    # Test decoder comparison
    decoder_success = test_decoder_comparison(config, sample_memory, sample_tgt_inp, args.decoder_onnx)
    
    # Text recognition tests
    pytorch_text, pytorch_ids = text_recognition_pytorch(config, args.sample_image)
    onnx_text, onnx_ids = text_recognition_onnx(
        config, args.sample_image, args.encoder_onnx, args.decoder_onnx
    )
    
    # Compare results
    print(f"\n=== Results Comparison ===")
    print(f"PyTorch Text: '{pytorch_text}'")
    print(f"ONNX Text: '{onnx_text}'")
    print(f"Text Match: {pytorch_text == onnx_text}")
    print(f"Token IDs Match: {pytorch_ids == onnx_ids}")
    
    # Overall success
    overall_success = decoder_success and (pytorch_text == onnx_text)
    print(f"\n=== Overall Test Result ===")
    print(f"Decoder Export Success: {decoder_success}")
    print(f"Text Recognition Match: {pytorch_text == onnx_text}")
    print(f"Overall Success: {overall_success}")
    
    return overall_success


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)