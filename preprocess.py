# 파일명: preprocess_dataset_100.py
# (cv2.COLOR_RGB2BGR 오타 수정본)

import cv2
import numpy as np
import os
import mediapipe as mp
import json
from tqdm import tqdm  # 진행상황 표시

# --- 1. 경로 설정 ---
BASE_DIR = 'datasets'
JSON_PATH = os.path.join(BASE_DIR, 'nslt_100.json')
CLASS_LIST_PATH = os.path.join(BASE_DIR, 'wlasl_class_list.txt')
VIDEO_ROOT_DIR = os.path.join(BASE_DIR, 'videos')
OUTPUT_DIR = os.path.join(BASE_DIR, 'videos_npy')
OUTPUT_VIS_SAMPLES_DIR = os.path.join(BASE_DIR, 'videos_visualized_samples')
MISSING_VIDEOS_PATH = os.path.join(BASE_DIR, 'missing.txt')

# --- 2. 키포인트 인덱스 (총 27개) ---
FACE_IDX = [0, 2, 5, 9, 10]
ARMS_IDX = [11, 12, 13, 14]
L_HAND_IDX = [33, 34, 35, 36, 37, 38, 39, 40, 41]
R_HAND_IDX = [54, 55, 56, 57, 58, 59, 60, 61, 62]
SELECTED_IDX = FACE_IDX + ARMS_IDX + L_HAND_IDX + R_HAND_IDX

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


# --- 3. 헬퍼 함수 ---

def extract_keypoints_75_normalized(results):
    """(저장용) 0~1 정규화된 (75, 3) 키포인트 추출"""
    pose = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]) \
        if results.pose_landmarks else np.zeros((33, 3))
    left_hand = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]) \
        if results.left_hand_landmarks else np.zeros((21, 3))
    right_hand = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]) \
        if results.right_hand_landmarks else np.zeros((21, 3))
    return np.concatenate([pose, left_hand, right_hand])


def extract_keypoints_75_pixels(results, image_shape):
    """(시각화용) 픽셀 좌표 (75, 3) 키포인트 추출"""
    img_h, img_w, _ = image_shape
    pose = np.array([[res.x * img_w, res.y * img_h, res.z] for res in results.pose_landmarks.landmark]) \
        if results.pose_landmarks else np.zeros((33, 3))
    left_hand = np.array([[res.x * img_w, res.y * img_h, res.z] for res in results.left_hand_landmarks.landmark]) \
        if results.left_hand_landmarks else np.zeros((21, 3))
    right_hand = np.array([[res.x * img_w, res.y * img_h, res.z] for res in results.right_hand_landmarks.landmark]) \
        if results.right_hand_landmarks else np.zeros((21, 3))
    return np.concatenate([pose, left_hand, right_hand])


def draw_styled_landmarks(image, results, keypoints_75_pixels):
    """시각화용 랜드마크 그리기 (선택된 27개는 빨간색)"""
    # 연결선
    mp_drawing.draw_landmarks(
        image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=1),
        mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=1)
    )
    mp_drawing.draw_landmarks(
        image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=1),
        mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=1)
    )
    mp_drawing.draw_landmarks(
        image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=1),
        mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=1)
    )
    # 랜드마크 포인트
    for i, (x, y, z) in enumerate(keypoints_75_pixels):
        if x == 0 and y == 0: continue
        center = (int(x), int(y))
        if i in SELECTED_IDX:
            cv2.circle(image, center, 5, (0, 0, 255), -1)  # 빨간색 (선택)
        else:
            cv2.circle(image, center, 3, (255, 0, 0), -1)  # 파란색 (비선택)


# --- 4. 메인 전처리 루프 ---

# 4.1. 누락된 비디오 ID 불러오기
try:
    with open(MISSING_VIDEOS_PATH, 'r') as f:
        missing_videos = set(f.read().splitlines())
    print(f"[INFO] Loaded {len(missing_videos)} missing video IDs.")
except FileNotFoundError:
    print(f"[WARN] '{MISSING_VIDEOS_PATH}' not found. Proceeding without it.")
    missing_videos = set()

# 4.2. 클래스 리스트 불러오기 (인덱스 -> 레이블 매핑)
class_map = {}
action_labels_100 = set()  # nslt_100.json에 사용된 100개 클래스 이름 저장용
try:
    with open(CLASS_LIST_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                idx = int(parts[0])
                label = parts[1]
                class_map[idx] = label
                # nslt_100.json은 0~99 인덱스만 사용
                if 0 <= idx <= 99:
                    action_labels_100.add(label)
    print(f"[INFO] Loaded {len(class_map)} class definitions from '{CLASS_LIST_PATH}'.")
    print(f"[INFO] Identified {len(action_labels_100)} classes for nslt_100.")
except FileNotFoundError:
    print(f"[ERROR] '{CLASS_LIST_PATH}' not found. This file is required.")
    exit()

# 4.3. nslt_100.json 불러오기
print(f"[INFO] Loading '{JSON_PATH}'...")
with open(JSON_PATH, 'r') as f:
    data = json.load(f)  # 딕셔너리 {"video_id": {"action": ...}, ...}

# 4.4. 저장 폴더 생성 (100개 클래스 폴더)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_VIS_SAMPLES_DIR, exist_ok=True)
for label in action_labels_100:
    os.makedirs(os.path.join(OUTPUT_DIR, label), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_VIS_SAMPLES_DIR, label), exist_ok=True)

# 4.5. 클래스별 시각화 샘플 저장 여부 트래킹
visualization_saved_for_class = set()

print("[INFO] Starting video preprocessing...")

# 4.6. MediaPipe Holistic 모델 로드
with mp_holistic.Holistic(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as holistic:
    pbar = tqdm(total=len(data), unit="video")

    for video_id, details in data.items():
        pbar.update(1)

        try:
            action_index = details['action'][0]
            label = class_map[action_index]
        except (KeyError, IndexError, TypeError):
            continue

        if label not in action_labels_100:
            continue

        # 4.7. 시각화 비디오 저장 여부 결정
        save_this_video_as_sample = False
        if label not in visualization_saved_for_class:
            save_this_video_as_sample = True

        if video_id in missing_videos:
            continue

        video_path = os.path.join(VIDEO_ROOT_DIR, f"{video_id}.mp4")
        output_path_npy = os.path.join(OUTPUT_DIR, label, f"{video_id}.npy")

        if os.path.exists(output_path_npy):
            continue

        if not os.path.exists(video_path):
            continue

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        video_writer = None
        frame_sequence_npy = []

        # 4.8. VideoWriter 초기화
        if save_this_video_as_sample:
            output_path_vis = os.path.join(OUTPUT_VIS_SAMPLES_DIR, label, f"{video_id}_vis_sample.mp4")
            if fps <= 0: fps = 30  # FPS 오류 방지
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path_vis, fourcc, fps, (width, height))

        # 4.9. 프레임 처리 루프
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True

            # (수정) 오타 수정: COLOR_RGB_BGR -> COLOR_RGB2BGR
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            keypoints_75_norm = extract_keypoints_75_normalized(results)
            frame_sequence_npy.append(keypoints_75_norm[SELECTED_IDX, :])

            # 4.10. 시각화 샘플 프레임 쓰기
            if video_writer:
                keypoints_75_pixels = extract_keypoints_75_pixels(results, (height, width, 3))
                draw_styled_landmarks(image_bgr, results, keypoints_75_pixels)
                video_writer.write(image_bgr)

        cap.release()

        # 4.11. VideoWriter 종료 및 트래킹
        if video_writer:
            video_writer.release()
            visualization_saved_for_class.add(label)

        # 4.12. NPY 파일 저장 (모든 비디오에 대해)
        if frame_sequence_npy:
            sequence_np = np.stack(frame_sequence_npy, axis=0)
            np.save(output_path_npy, sequence_np)

    pbar.close()

print(f"[INFO] Preprocessing complete.")
print(f"NPY files saved to: '{OUTPUT_DIR}'")
print(f"Visualized samples saved to: '{OUTPUT_VIS_SAMPLES_DIR}'")