import unittest
import torch
from src.model.encoder_wrapper import EncoderWrapper
from src.utils.image_processing import preprocess_image

class TestEncoderWrapper(unittest.TestCase):

    def setUp(self):
        self.model = EncoderWrapper()
        self.image_path = "path/to/test/image.jpg"  # Replace with a valid image path
        self.input_tensor = preprocess_image(self.image_path)

    def test_forward(self):
        memory = self.model.forward(self.input_tensor)
        self.assertIsNotNone(memory)
        self.assertEqual(memory.shape[0], 1)  # Assuming batch size of 1
        self.assertGreater(memory.shape[1], 0)  # Ensure memory has some length

    def test_model_initialization(self):
        self.assertIsInstance(self.model, EncoderWrapper)

if __name__ == '__main__':
    unittest.main()