# 파일명: train.py
import torch
import torch.nn as nn
import torch.optim as optim
# (수정) 스케줄러 임포트
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
import os
import cv2
import random
from tqdm import tqdm  # tqdm 임포트

# 1. 스크립트 임포트
from dataset import SignSequenceDataset
from model import SignTransformer

# --- 2. 하이퍼파라미터 및 경로 설정 (정의) ---
BASE_DIR = 'datasets'
DATA_DIR = os.path.join(BASE_DIR, 'videos_npy')
CLASS_LIST_PATH = os.path.join(BASE_DIR, 'wlasl_class_list.txt')
OUTPUT_DIR = 'outputs'  # 모델, 그래프, 비디오 저장

# 모델 파라미터
NUM_CLASSES = 100
SEQ_LENGTH = 90
INPUT_DIM = 81  # 27 (키포인트) * 3 (x, y, z)
MODEL_DIM = 128
NHEAD = 4
NUM_LAYERS = 3

# 훈련 파라미터
BATCH_SIZE = 8
LEARNING_RATE = 0.0003
EPOCHS = 150

# --- 3. 헬퍼 함수 (정의) ---

# (draw_skeleton, save_validation_visualizations 함수는 이전과 동일)
FACE_IDX = [0, 1, 2, 3, 4]
ARMS_IDX = [5, 6, 7, 8]
L_HAND_IDX = list(range(9, 18))
R_HAND_IDX = list(range(18, 27))


def draw_skeleton(frame, keypoints_27):
    h, w, _ = frame.shape
    for i, (x, y, z) in enumerate(keypoints_27):
        if x == 0 and y == 0: continue
        px = int(x * w);
        py = int(y * h)
        if i in FACE_IDX:
            color = (0, 255, 0)
        elif i in ARMS_IDX:
            color = (255, 0, 0)
        elif i in L_HAND_IDX:
            color = (0, 0, 255)
        elif i in R_HAND_IDX:
            color = (0, 255, 255)
        else:
            color = (255, 255, 255)
        cv2.circle(frame, (px, py), 3, color, -1)
    return frame


def save_validation_visualizations(model, dataset, index_map, device, output_dir, num_videos=10):
    print(f"\n[INFO] Saving {num_videos} validation visualizations...")
    model.eval()
    indices = random.sample(range(len(dataset)), num_videos)

    for i, data_index in enumerate(indices):
        npy_path, label_idx = dataset.dataset.data_paths[dataset.indices[data_index]]
        gt_label = index_map[label_idx]
        try:
            original_sequence = np.load(npy_path)
        except Exception:
            continue

        seq_len = dataset.dataset.seq_length
        sequence_flat = original_sequence.reshape(original_sequence.shape[0], -1)
        processed_seq = np.zeros((seq_len, sequence_flat.shape[1]), dtype=np.float32)
        length = min(seq_len, sequence_flat.shape[0])
        if length > 0: processed_seq[:length, :] = sequence_flat[:length, :]
        input_tensor = torch.tensor(processed_seq, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            pred_idx = output.argmax(1).item()
            pred_label = index_map[pred_idx]

        is_correct = (gt_label == pred_label)
        result_text = "Correct" if is_correct else "Wrong"
        video_path = os.path.join(output_dir, f"sample_{i + 1}_{result_text}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_path, fourcc, 30, (400, 400))

        for frame_kpts in original_sequence:
            canvas = np.zeros((400, 400, 3), dtype=np.uint8)
            canvas = draw_skeleton(canvas, frame_kpts)
            color = (0, 255, 0) if is_correct else (0, 0, 255)
            cv2.putText(canvas, f"GT: {gt_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(canvas, f"Pred: {pred_label}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(canvas, result_text, (10, 370), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            video_writer.write(canvas)
        video_writer.release()
    print(f"[INFO] Visualizations saved to '{output_dir}'.")


# --- 4. 메인 실행 블록 ---
if __name__ == '__main__':

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 데이터 로드 ---
    print("[INFO] Loading dataset...")
    full_dataset = SignSequenceDataset(DATA_DIR, CLASS_LIST_PATH, SEQ_LENGTH)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    print(f"[INFO] Train size: {train_size}, Val size: {val_size}")
    index_to_class_map = full_dataset.index_to_class_map

    # --- 모델, 손실함수, 옵티마이저 ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    model = SignTransformer(
        input_dim=INPUT_DIM,
        model_dim=MODEL_DIM,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # (*** 스케줄러 추가 ***)
    # 검증 손실(avg_val_loss)이 5 에폭(patience=5) 동안 개선되지 않으면
    # 학습률을 0.1배(factor=0.1)로 줄입니다.
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.1, verbose=True)

    # --- 훈련 루프 ---
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # --- 훈련 단계 ---
        model.train()
        total_train_loss = 0
        train_correct = 0
        total_train = 0
        pbar_train = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]")

        for sequences, labels in pbar_train:
            sequences, labels = sequences.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            pbar_train.set_postfix({'loss': loss.item()})

        avg_train_loss = total_train_loss / len(train_loader)
        train_acc = 100 * train_correct / total_train

        # --- 검증 단계 ---
        model.eval()
        total_val_loss = 0
        val_correct = 0
        total_val = 0
        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Val]")

        with torch.no_grad():
            for sequences, labels in pbar_val:
                sequences, labels = sequences.to(device), labels.to(device)
                outputs = model(sequences)
                loss = criterion(outputs, labels)
                total_val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_acc = 100 * val_correct / total_val

        # (*** 스케줄러 스텝 추가 ***)
        # 검증 손실을 기준으로 스케줄러를 업데이트합니다.
        scheduler.step(avg_val_loss)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] - Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_path = os.path.join(OUTPUT_DIR, 'best_model.pth')
            torch.save(model.state_dict(), model_path)
            print(f"  [INFO] New best model saved to {model_path} (Val Acc: {val_acc:.2f}%)")

    print("[INFO] Training complete.")

    # --- 손실/정확도 그래프 저장 ---
    print("[INFO] Saving accuracy/loss graph...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Validation Loss')
    ax1.set_title('Loss History')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax2.plot(history['train_acc'], label='Train Accuracy')
    ax2.plot(history['val_acc'], label='Validation Accuracy')
    ax2.set_title('Accuracy History')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    plt.tight_layout()
    graph_path = os.path.join(OUTPUT_DIR, 'loss_accuracy_graph.png')
    plt.savefig(graph_path)
    print(f"[INFO] Graph saved to {graph_path}")

    # --- 검증 데이터 시각화 저장 ---
    print("[INFO] Loading best model for visualization...")
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'best_model.pth')))
    save_validation_visualizations(
        model,
        val_dataset,
        index_to_class_map,
        device,
        OUTPUT_DIR,
        num_videos=10
    )