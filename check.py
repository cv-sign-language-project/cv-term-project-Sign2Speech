# 파일명: check.py
import numpy as np

# 저장된 파일 불러오기
try:
    data = np.load('./pose_output/sequence_27node.npy')

    print("Data shape:", data.shape) # (120, 27, 3)
    print("첫 번째 프레임 (27개 관절):")
    print(data[0])
    print(f"\n총 {data.shape[1]}개의 키포인트가 저장되었습니다.")

except FileNotFoundError:
    print("[ERROR] 'sequence_27node.npy' 파일을 찾을 수 없습니다.")
    print("먼저 'pose_ex1_mediapipe_27.py'를 실행하여 시퀀스를 저장하세요.")