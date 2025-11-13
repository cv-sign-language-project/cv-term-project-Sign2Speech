
import torch
import numpy as np
import os
from torch.utils.data import Dataset
import glob


class SignSequenceDataset(Dataset):
    def __init__(self, data_dir, class_list_path, seq_length=90):
        self.data_dir = data_dir
        self.seq_length = seq_length
        self.class_map = {}  # 'book' -> 0
        self.index_to_class_map = {}  # 0 -> 'book'
        self.data_paths = []  # (npy_path, label_index)

        # 1. wlasl_class_list.txt에서 100개 클래스 맵 생성
        try:
            with open(class_list_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        idx = int(parts[0])
                        label = parts[1]
                        if 0 <= idx <= 99:  # 100개 클래스만
                            self.class_map[label] = idx
                            self.index_to_class_map[idx] = label
        except FileNotFoundError:
            print(f"[ERROR] '{class_list_path}' not found.")
            raise

        # 2. videos_npy 폴더 스캔
        print(f"[INFO] Scanning '{data_dir}' for .npy files...")
        for label_name, label_index in self.class_map.items():
            class_path = os.path.join(data_dir, label_name)
            if not os.path.isdir(class_path):
                print(f"[WARN] Directory not found for class: {label_name}")
                continue

            npy_files = glob.glob(os.path.join(class_path, "*.npy"))
            for npy_path in npy_files:
                self.data_paths.append((npy_path, label_index))

        print(f"[INFO] Found {len(self.data_paths)} sequences.")

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        npy_path, label = self.data_paths[idx]

        try:
            sequence = np.load(npy_path)  # (T, 27, 3)
        except Exception as e:
            print(f"[ERROR] Failed to load {npy_path}: {e}")
            # 빈 시퀀스 반환
            sequence = np.zeros((self.seq_length, 27, 3), dtype=np.float32)
            label = 0  # 임의의 레이블

        # 1. (T, 27, 3) -> (T, 81)로 Flatten
        # (x, y, z 좌표를 하나의 피처 벡터로 만듦)
        sequence_flat = sequence.reshape(sequence.shape[0], -1)  # (T, 81)

        # 2. 고정된 길이(seq_length)로 패딩/잘라내기
        processed_seq = np.zeros((self.seq_length, sequence_flat.shape[1]), dtype=np.float32)

        length = min(self.seq_length, sequence_flat.shape[0])
        if length > 0:
            processed_seq[:length, :] = sequence_flat[:length, :]

        return torch.tensor(processed_seq, dtype=torch.float32), torch.tensor(label, dtype=torch.long)