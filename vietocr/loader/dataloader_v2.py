import sys
import os
import random
from PIL import Image
from PIL import ImageFile
import cv2
import pandas as pd
ImageFile.LOAD_TRUNCATED_IMAGES = True
from collections import defaultdict
import numpy as np
import torch
import six
import time
from tqdm import tqdm
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler
import sys
sys.path.append("vietocr")
from tool.translate import process_image, resize
from loader.aug import ImgAugTransformV2
from loader.analyze_label import analyze_license_plate_data
class OCRDatasetPlate(Dataset):
    
    def __init__(
        self,
        root_dir,
        annotation_path,
        vocab,
        image_height=32,
        image_min_width=32,
        image_max_width=512,
        transform=None,
    ):
        self.root_dir = root_dir
        self.annotation_path = os.path.join(root_dir, annotation_path)
        self.vocab = vocab
        self.transform = transform

        self.image_height = image_height
        self.image_min_width = image_min_width
        self.image_max_width = image_max_width

        self.images = []
        self.labels = []
        self.load_data_from_disk()
        
        # Build cluster indices giống VietOCR
        self.build_cluster_indices()

    def load_data_from_disk(self):
        analyze_license_plate_data(self.annotation_path)
        df = pd.read_csv(self.annotation_path, sep="\t", header=None, names=["file_name", "label"])
        self.images = df["file_name"].apply(lambda x: os.path.join(self.root_dir, x)).tolist()
        self.labels = df["label"].apply(lambda x: str(x)).tolist()
    
    def get_bucket(self, idx):
        # Lấy kích thước ảnh
        img_path = self.images[idx]
        img = Image.open(img_path)
        imgH, imgW = img.size[1], img.size[0]

        # Tính width sau resize
        new_w, _ = resize(imgW, imgH, self.image_height, self.image_min_width, self.image_max_width)
        return new_w

    def build_cluster_indices(self):
        self.cluster_indices = defaultdict(list)
        pbar = tqdm(range(len(self)), desc="Building clusters", ncols=100)
        for i in pbar:
            bucket = self.get_bucket(i)
            self.cluster_indices[bucket].append(i)

    def read_data(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        img_bw = process_image(img, self.image_height, self.image_min_width, self.image_max_width)
        word = self.vocab.encode(label)
        return img_bw, word, img_path

    def __getitem__(self, idx):
        img, word, img_path = self.read_data(idx)
        sample = {"img": img, "word": word, "img_path": img_path}
        return sample

    def __len__(self):
        return len(self.images)
    
# if __name__ == "__main__":
#     from tool.config import Cfg
#     from model.vocab import Vocab
#     from tool.translate import build_model
#     vocab = Vocab('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
#     image_height: 32
#     image_min_width: 32
#     image_max_width: 512
#     data_root = "image/plate_datasets"
#     train_annotation = "labels.txt"
#     valid_annotation = "labels.txt"
#     dataset = OCRDatasetPlate(
#             root_dir=data_root,
#             annotation_path=train_annotation,
#             vocab=vocab,
#             transform=ImgAugTransformV2(),
#         )
   