import argparse
import math
import os
import torch
import torch.nn as nn
import sys
sys.path.append("vietocr")

from model.transformerocr import VietOCR
from model.vocab import Vocab
from tool.translate import process_input
from tool.config import Cfg
from PIL import Image


class EncoderWrapper(nn.Module):
    """
    Wrapper cho Encoder của VietOCR (CNN -> Transformer Encoder).
    Giữ dynamic sequence length (phụ thuộc vào width ảnh).
    """

    def __init__(self, model_config):
        super(EncoderWrapper, self).__init__()
        self.vocab = Vocab(model_config['vocab'])
        self.model = VietOCR(
            len(self.vocab),
            model_config['backbone'],
            model_config['cnn'],
            model_config['transformer'],
            model_config['seq_modeling'],
        )

        # Sửa lại positional encoding để export được dynamic
        if hasattr(self.model.transformer, "pos_enc"):
            pe = self.model.transformer.pos_enc.pe  # [max_len, d_model]
            self.register_buffer("pos_embedding", pe)

    def forward(self, img):
        """
        Args:
            img: (B, C, H, W)
        Returns:
            memory: (T, B, E) với T phụ thuộc vào width ảnh
        """
        src = self.model.cnn(img)  # (T, B, E)
        # Positional encoding an toàn hơn cho ONNX
        src = self.model.transformer.pos_enc(src * math.sqrt(self.model.transformer.d_model))
        memory = self.model.transformer.transformer.encoder(src)
        return memory

    def load_weights(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(checkpoint)
        self.eval()


def export_to_onnx(model, sample_input, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    dynamic_axes = {
        "input_image": {
            0: "batch_size",
            2: "height",
            3: "width",
        },
        "encoder_memory": {
            0: "memory_seq_length",  # dynamic theo width ảnh
            1: "batch_size",
        },
    }

    torch.onnx.export(
        model,
        sample_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input_image"],
        output_names=["encoder_memory"],
        dynamic_axes=dynamic_axes,
        verbose=False,
    )

    print(f"✅ Exported encoder to {output_path}")

    try:
        import onnx

        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX encoder model verification successful!")
    except Exception as e:
        print(f"ONNX verification failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export EncoderWrapper model to ONNX format")
    parser.add_argument("--config", required=True, help="Path to model config file")
    parser.add_argument("--output", required=True, help="Path to output ONNX file")
    parser.add_argument("--sample_image", required=True, help="Path to sample image for testing")
    args = parser.parse_args()

    config = Cfg.load_config_from_file(args.config)
    img = Image.open(args.sample_image)
    img = process_input(
        img,
        config["dataset"]["image_height"],
        config["dataset"]["image_min_width"],
        config["dataset"]["image_max_width"],
    )

    encoder = EncoderWrapper(config)
    encoder.load_weights(config["weights"])

    export_to_onnx(encoder, img, args.output)
