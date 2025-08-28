import unittest
import torch
import numpy as np
from src.model.encoder_wrapper import EncoderWrapper
from src.model.onnx_export import export_model

class TestONNXExport(unittest.TestCase):
    def setUp(self):
        self.model = EncoderWrapper()
        self.example_input = torch.randn(1, 3, 224, 224)  # Example input shape

    def test_export_model(self):
        onnx_path = "encoder_wrapper.onnx"
        export_model(self.model, self.example_input, onnx_path)

        # Load the ONNX model to verify it was exported correctly
        import onnx
        model = onnx.load(onnx_path)
        self.assertIsNotNone(model)

    def test_onnx_inference(self):
        onnx_path = "encoder_wrapper.onnx"
        export_model(self.model, self.example_input, onnx_path)

        import onnxruntime as ort
        ort_session = ort.InferenceSession(onnx_path)

        # Prepare input for ONNX model
        ort_inputs = {ort_session.get_inputs()[0].name: self.example_input.numpy()}
        ort_outs = ort_session.run(None, ort_inputs)

        # Check the output shape
        self.assertEqual(ort_outs[0].shape, (1, 1000))  # Adjust based on your model's output shape

if __name__ == "__main__":
    unittest.main()