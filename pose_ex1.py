# 파일명: pose_ex1_mediapipe_27_colored.py
# MediaPipe를 사용하여 27개 주요 키포인트 추출 (선택된 노드 색상 다르게 표시)

import cv2
import numpy as np
import os
import mediapipe as mp
from collections import deque

# MediaPipe 75개 (Pose 33 + LHand 21 + RHand 21) 기준 27개 인덱스
FACE_IDX = [0, 2, 5, 9, 10]
ARMS_IDX = [11, 12, 13, 14]
L_HAND_IDX = [33, 34, 35, 36, 37, 38, 39, 40, 41]
R_HAND_IDX = [54, 55, 56, 57, 58, 59, 60, 61, 62]
SELECTED_IDX = FACE_IDX + ARMS_IDX + L_HAND_IDX + R_HAND_IDX  # 총 27개

# MediaPipe 모델 초기화
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

SAVE_DIR = './pose_output'
os.makedirs(SAVE_DIR, exist_ok=True)

SEQ_LENGTH = 120  # 120 프레임
seq = deque(maxlen=SEQ_LENGTH)


def extract_keypoints_75(results, image_shape):
    """
    MediaPipe results 객체에서 (75, 3) 모양의 전체 키포인트 배열 추출.
    시각화를 위해 이미지 크기에 맞춰 좌표를 스케일링합니다.
    """
    img_h, img_w, _ = image_shape

    # Pose landmarks (33)
    pose_landmarks = []
    if results.pose_landmarks:
        for res in results.pose_landmarks.landmark:
            pose_landmarks.append([res.x * img_w, res.y * img_h, res.z])  # x, y를 픽셀 좌표로 변환
    pose = np.array(pose_landmarks) if pose_landmarks else np.zeros((33, 3))

    # Left Hand landmarks (21)
    left_hand_landmarks = []
    if results.left_hand_landmarks:
        for res in results.left_hand_landmarks.landmark:
            left_hand_landmarks.append([res.x * img_w, res.y * img_h, res.z])
    left_hand = np.array(left_hand_landmarks) if left_hand_landmarks else np.zeros((21, 3))

    # Right Hand landmarks (21)
    right_hand_landmarks = []
    if results.right_hand_landmarks:
        for res in results.right_hand_landmarks.landmark:
            right_hand_landmarks.append([res.x * img_w, res.y * img_h, res.z])
    right_hand = np.array(right_hand_landmarks) if right_hand_landmarks else np.zeros((21, 3))

    return np.concatenate([pose, left_hand, right_hand])  # (75, 3)


# --- REAL-TIME INFERENCE ---
cap = cv2.VideoCapture(0)
print("[INFO] Real-time extraction (27 nodes, colored) started. Press 'q' to quit.")

with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 이미지 크기 가져오기
        img_h, img_w, _ = image.shape

        # 1. 75개 전체 키포인트 추출 (픽셀 좌표로 스케일링)
        keypoints_75_pixels = extract_keypoints_75(results, image.shape)

        # 2. 논문에서 정의한 27개 키포인트만 선택 (저장용: 0~1 정규화된 좌표)
        # (keypoints_75_pixels는 이미 스케일링된 상태이므로, 저장용으로는 다시 정규화해야 함)
        keypoints_normalized = extract_keypoints_75(results, (1, 1, 3))  # 0~1 범위로 추출
        keypoints_27 = keypoints_normalized[SELECTED_IDX, :]
        seq.append(keypoints_27)

        # 3. 시각화 (선택된 노드 색상 다르게)
        for i, (x, y, z) in enumerate(keypoints_75_pixels):
            if x == 0 and y == 0:  # 감지되지 않은 노드는 건너뛰기
                continue

            center = (int(x), int(y))

            if i in SELECTED_IDX:
                # 선택된 27개 노드는 빨간색 (B, G, R)
                cv2.circle(image, center, 5, (0, 0, 255), -1)
            else:
                # 나머지 노드는 파란색
                cv2.circle(image, center, 3, (255, 0, 0), -1)

        # 연결선 그리기 (선택된 노드에만 적용하기 어렵기 때문에 MediaPipe 기본 연결선을 사용하거나 직접 모든 연결선을 그려야 합니다)
        # 여기서는 MediaPipe의 기본 연결선 드로잉 함수를 활용하여 모든 노드의 연결선을 그립니다.
        # 선택된 노드 연결선만 다르게 그리려면 훨씬 복잡한 로직이 필요합니다.
        # 현재는 모든 연결선은 MediaPipe 기본 색상으로 그려집니다.
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=1),  # Pose 연결선
            mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=1)
        )
        mp_drawing.draw_landmarks(
            image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=1),  # Left Hand 연결선
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=1)
        )
        mp_drawing.draw_landmarks(
            image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=1),  # Right Hand 연결선
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=1)
        )

        cv2.putText(image, f'Frames: {len(seq)}', (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("MediaPipe Holistic (27 Nodes, Colored)", image)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# --- SAVE SEQUENCE ---
if len(seq) == SEQ_LENGTH:
    seq_np = np.stack(seq, axis=0)  # (120, 27, 3)

    save_path = os.path.join(SAVE_DIR, 'sequence_27node.npy')
    np.save(save_path, seq_np)
    print(f"[INFO] Saved sequence: {seq_np.shape} to {save_path}")
else:
    print(f"[WARN] Sequence not full ({len(seq)}/{SEQ_LENGTH}). Did not save.")