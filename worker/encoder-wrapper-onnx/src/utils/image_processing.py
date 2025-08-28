import torch
import numpy as np
import math
from PIL import Image

def resize(w, h, expected_height, image_min_width, image_max_width):
    """
    Resize the image while maintaining aspect ratio
    """
    new_w = int(expected_height * float(w) / float(h))
    round_to = 10
    new_w = math.ceil(new_w / round_to) * round_to
    new_w = max(new_w, image_min_width)
    new_w = min(new_w, image_max_width)

    return new_w, expected_height

def process_image(image, image_height, image_min_width, image_max_width):
    """
    Process image for model input
    """
    img = image.convert("RGB")

    w, h = img.size
    new_w, image_height = resize(w, h, image_height, image_min_width, image_max_width)

    img = img.resize((new_w, image_height), Image.LANCZOS)

    img = np.asarray(img).transpose(2, 0, 1)
    img = img / 255
    return img

def process_input(image, image_height, image_min_width, image_max_width):
    """
    Process image and convert to tensor format
    """
    img = process_image(image, image_height, image_min_width, image_max_width)
    img = img[np.newaxis, ...]
    img = torch.FloatTensor(img)
    return img

def load_image_from_file(file_path, image_height=32, image_min_width=32, image_max_width=512):
    """
    Load image from file path and process for model input
    """
    img = Image.open(file_path)
    return process_input(img, image_height, image_min_width, image_max_width)