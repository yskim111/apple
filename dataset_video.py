import os
import torch
from torch.utils.data import Dataset
from PIL import Image

class VideoDataset(Dataset):
    def __init__(self, root_dir, seq_len=16, transform=None):
        self.root = root_dir
        self.seq_len = seq_len
        self.transform = transform
        self.samples = []
        self.class_to_idx = {"good": 0, "bad": 1}

        for label in ["good", "bad"]:
            folder = os.path.join(root_dir, label)
            for video_name in os.listdir(folder):
                video_path = os.path.join(folder, video_name)
                if os.path.isdir(video_path):
                    self.samples.append((video_path, self.class_to_idx[label]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        frames = []

        for i in range(self.seq_len):
            frame_path = os.path.join(video_path, f"{i}.jpg")
            img = Image.open(frame_path).convert("RGB")

            if self.transform:
                img = self.transform(img)

            frames.append(img)

        frames = torch.stack(frames)  # (seq_len, C, H, W)
        return frames, label
