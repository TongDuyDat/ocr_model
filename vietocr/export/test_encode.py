import argparse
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
    Encoder của VietOCR (CNN -> Transformer Encoder).
    """

    def __init__(self, model_config):
        super(EncoderWrapper, self).__init__()
        self.vocab = Vocab(model_config["vocab"])
        self.model = VietOCR(
            len(self.vocab),
            model_config["backbone"],
            model_config["cnn"],
            model_config["transformer"],
            model_config["seq_modeling"],
        )

        # Lưu positional embedding sẵn để index_select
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

        # Positional encoding an toàn cho ONNX
        seq_len = src.size(0)
        pe = self.pos_embedding.index_select(
            0, torch.arange(seq_len, device=src.device)
        )
        src = src + pe

        memory = self.model.transformer.encoder(src)
        return memory

    def load_weights(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(checkpoint)
        self.eval()


def export_to_onnx(model, sample_input, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Export với dynamo + dynamic_shapes
    torch.onnx.export(
        model,
        sample_input,
        output_path,
        opset_version=17,
        input_names=["input_image"],
        output_names=["encoder_memory"],
        dynamic_shapes={
            "input_image": {0: "batch_size", 2: "height", 3: "width"},
            "encoder_memory": {0: "sequence_length", 1: "batch_size"},
        },
        dynamo=True,
    )

    print(f"✅ Exported encoder to {output_path}")

    # Kiểm tra model
    try:
        import onnx

        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX encoder model verification successful!")
    except Exception as e:
        print(f"ONNX verification failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export EncoderWrapper model to ONNX")
    parser.add_argument("--config", required=True, help="Path to model config file")
    parser.add_argument("--output", required=True, help="Path to output ONNX file")
    parser.add_argument("--sample_image", required=True, help="Path to sample image")
    args = parser.parse_args()

    config = Cfg.load_config_from_file(args.config)

    # Chuẩn bị ảnh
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
