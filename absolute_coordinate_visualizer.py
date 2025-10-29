import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
import matplotlib.font_manager as fm
import platform

# 한글 폰트 설정
def setup_korean_font():
    """한글 폰트 설정"""
    system = platform.system()
    if system == 'Windows':
        korean_fonts = ['Malgun Gothic', 'NanumGothic', 'NanumBarunGothic']
    elif system == 'Darwin':
        korean_fonts = ['AppleGothic', 'NanumGothic']
    else:
        korean_fonts = ['NanumGothic', 'DejaVu Sans']

    available_fonts = [f.name for f in fm.fontManager.ttflist]
    for font in korean_fonts:
        if font in available_fonts:
            plt.rcParams['font.family'] = font
            plt.rcParams['axes.unicode_minus'] = False
            print(f"✅ 한글 폰트 설정: {font}")
            return
    print("⚠️ 한글 폰트를 찾을 수 없습니다. 기본 폰트를 사용합니다.")

setup_korean_font()


class AbsoluteCoordinateVisualizer:
    """
    상대좌표를 '절대좌표(몸 중심 기준)'로 변환하여 시각화
    - [수정됨] Z축 스케일링 (0.7, 0.6)을 원본 1.0 스케일로 복원
    """
    def __init__(self):
        # npy 파일 내의 인덱스 정의 (계산용)
        self.pose_indices = list(range(6))         # 0-5: Pose (어깨,팔꿈치,손목)
        self.left_wrist_index = 6                  # 6: 왼손목 (Hand 모델)
        self.left_finger_indices = list(range(7, 27)) # 7-26: 왼손가락
        self.right_wrist_index = 27                # 27: 오른손목 (Hand 모델)
        self.right_finger_indices = list(range(28, 48))# 28-47: 오른손가락
        self.distance_index = 48                   # 48: 양손 거리

        # 시각화를 위한 그룹핑
        self.plot_pose_indices = list(range(6)) # [수정] 0-5 (Pose 손목 4, 5 포함)

        # [수정] 6, 27 (Hand 손목)을 제외하고 손가락만 그림
        self.plot_left_hand_indices = list(range(7, 27))   # 7-26 (손가락만)
        self.plot_right_hand_indices = list(range(28, 48)) # 28-47 (손가락만)

    def load_npy_data(self, npy_path: str) -> np.ndarray:
        """npy 파일 로드 및 (Frames, 49, 3)으로 Reshape"""
        data = np.load(npy_path)
        print(f"데이터 로드: {npy_path}")
        print(f"원본 shape: {data.shape}")

        try:
            if len(data.shape) == 2 and data.shape[1] == 147:
                data = data.reshape(data.shape[0], 49, 3)
            elif len(data.shape) == 3 and data.shape[1] == 49 and data.shape[2] == 3:
                pass
            else:
                raise ValueError(f"예상치 못한 shape입니다: {data.shape}")

            print(f"변환된 shape: {data.shape}")
            return data

        except Exception as e:
            print(f"오류: {e}")
            print("데이터 shape이 (Frames, 147) 또는 (Frames, 49, 3)이 아닙니다.")
            return None

    def _convert_to_absolute(self, frame_data: np.ndarray) -> np.ndarray:
        """
        [수정됨] Z축 1.0 복원.
        [수정됨] Hand 손가락(7-26, 28-47)을 Hand 손목(6, 27)이 아닌,
                 Pose 손목(4, 5)을 기준으로 절대좌표 변환.
        """
        abs_data = frame_data.copy()

        # 1. Pose (0-5) Z축 복원 ( / 0.7 )
        for i in self.pose_indices: # 0-5
            abs_data[i][2] /= 0.7

        # (계산을 위해 Pose 손목 좌표를 미리 가져옴)
        pose_left_wrist_abs = abs_data[4]
        pose_right_wrist_abs = abs_data[5]

        # 2. 왼손목 (6) Z축 복원 ( / 0.7 ) - (계산용, 그리지는 않음)
        left_wrist_abs = abs_data[self.left_wrist_index]
        left_wrist_abs[2] /= 0.7

        # 3. 오른손목 (27) Z축 복원 ( / 0.7 ) - (계산용, 그리지는 않음)
        right_wrist_abs = abs_data[self.right_wrist_index]
        right_wrist_abs[2] /= 0.7

        # ---
        # [수정된 로직]
        # Hand 손가락의 기준점을 Hand 손목(6, 27)이 아닌 Pose 손목(4, 5)으로 변경
        # ---

        # 4. 왼손가락 (7-26) Z축 복원 ( / 0.6 ) 및 절대좌표 변환
        for i in self.left_finger_indices: # 7-26
            rel_finger = frame_data[i] # 원본 (감쇠된) 상대좌표 (Hand 손목 기준)

            # [수정] 기준점을 left_wrist_abs(6) -> pose_left_wrist_abs(4)로 변경
            abs_data[i][0] = rel_finger[0] + pose_left_wrist_abs[0] # X
            abs_data[i][1] = rel_finger[1] + pose_left_wrist_abs[1] # Y

            # Z축 복원: (finger_z / 0.6) + (restored_POSE_wrist_z)
            abs_data[i][2] = (rel_finger[2] / 0.6) + pose_left_wrist_abs[2] # Z

        # 5. 오른손가락 (28-47) Z축 복원 ( / 0.6 ) 및 절대좌표 변환
        for i in self.right_finger_indices: # 28-47
            rel_finger = frame_data[i] # 원본 (감쇠된) 상대좌표 (Hand 손목 기준)

            # [수정] 기준점을 right_wrist_abs(27) -> pose_right_wrist_abs(5)로 변경
            abs_data[i][0] = rel_finger[0] + pose_right_wrist_abs[0] # X
            abs_data[i][1] = rel_finger[1] + pose_right_wrist_abs[1] # Y

            # Z축 복원
            abs_data[i][2] = (rel_finger[2] / 0.6) + pose_right_wrist_abs[2] # Z

        # (Hand 손목 6, 27 좌표는 복원되었으나 시각화 그룹에서 제외됨)

        return abs_data

    def plot_single_frame(self, data: np.ndarray, frame_idx: int = 0):
        """단일 프레임 시각화"""
        if frame_idx >= len(data):
            print(f"오류: {frame_idx}는 유효한 프레임 인덱스가 아닙니다 (최대: {len(data)-1})")
            return

        frame_data = self._convert_to_absolute(data[frame_idx])
        fig = plt.figure(figsize=(15, 5))

        ax1 = fig.add_subplot(131)
        self._plot_2d(ax1, frame_data, 'X-Y View (몸 중심 기준)')

        ax2 = fig.add_subplot(132)
        self._plot_2d_xz(ax2, frame_data, 'X-Z View (Z축 깊이)')

        ax3 = fig.add_subplot(133, projection='3d')
        self._plot_3d(ax3, frame_data, f'3D View (Frame {frame_idx})')

        plt.tight_layout()
        plt.show()

    def _plot_2d(self, ax, frame_data, title):
        """2D 시각화 (X-Y) - Y축 반전"""
        pose_points = frame_data[self.plot_pose_indices]
        ax.scatter(pose_points[:, 0], -pose_points[:, 1], c='red', s=100, label='Pose', alpha=0.8)

        left_hand = frame_data[self.plot_left_hand_indices]
        ax.scatter(left_hand[:, 0], -left_hand[:, 1], c='blue', s=50, label='왼손', alpha=0.6)

        right_hand = frame_data[self.plot_right_hand_indices]
        ax.scatter(right_hand[:, 0], -right_hand[:, 1], c='green', s=50, label='오른손', alpha=0.6)

        # [수정] Hand 손목(6, 27) 대신 다시 Pose 손목(4, 5)을 연결
        ax.plot([pose_points[4, 0], pose_points[5, 0]],
                [-pose_points[4, 1], -pose_points[5, 1]],
                'k--', alpha=0.5, label='양손목 연결')

        ax.set_xlabel('X (상대좌표)')
        ax.set_ylabel('Y (상대좌표)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        ax.set_xlim([-2.5, 2.5])
        ax.set_ylim([-2.5, 2.5])

    def _plot_2d_xz(self, ax, frame_data, title):
        """2D 시각화 (X-Z) - 깊이 확인용 (Top-down view)"""
        pose_points = frame_data[self.plot_pose_indices]
        ax.scatter(pose_points[:, 0], pose_points[:, 2], c='red', s=100, label='Pose', alpha=0.8)

        left_hand = frame_data[self.plot_left_hand_indices]
        ax.scatter(left_hand[:, 0], left_hand[:, 2], c='blue', s=50, label='왼손', alpha=0.6)

        right_hand = frame_data[self.plot_right_hand_indices]
        ax.scatter(right_hand[:, 0], right_hand[:, 2], c='green', s=50, label='오른손', alpha=0.6)

        ax.set_xlabel('X (상대좌표)')
        ax.set_ylabel('Z (상대좌표 - 깊이)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim([-2.5, 2.5])
        ax.set_ylim([-3.0, 3.0]) # [범위 확장] ( -2.0 -> -3.0 / 2.0 -> 3.0 )

    def _plot_3d(self, ax, frame_data, title):
        """3D 시각화 - Y/Z 축 스왑 및 Y축 반전"""

        # X = data[0], Y = data[2](깊이), Z = -data[1](높이)
        pose_points = frame_data[self.plot_pose_indices]
        ax.scatter(pose_points[:, 0], pose_points[:, 2], -pose_points[:, 1],
                   c='red', s=100, label='Pose', alpha=0.8)

        left_hand = frame_data[self.plot_left_hand_indices]
        ax.scatter(left_hand[:, 0], left_hand[:, 2], -left_hand[:, 1],
                   c='blue', s=50, label='왼손', alpha=0.6)

        right_hand = frame_data[self.plot_right_hand_indices]
        ax.scatter(right_hand[:, 0], right_hand[:, 2], -right_hand[:, 1],
                   c='green', s=50, label='오른손', alpha=0.6)

        ax.set_xlabel('X (좌우)')
        ax.set_ylabel('Y (깊이)')
        ax.set_zlabel('Z (높이)')
        ax.set_title(title)
        ax.legend()

        ax.set_xlim([-2.5, 2.5]) # X (좌우)
        ax.set_ylim([-3.0, 3.0]) # Y (깊이) [범위 확장]
        ax.set_zlim([-2.5, 2.5]) # Z (높이)

        # 시야각 조정 (살짝 위에서 비스듬히 내려다보는 각도)
        ax.view_init(elev=15, azim=90)


    def create_animation(self, data: np.ndarray, save_path: str = None):
        """애니메이션 생성"""
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        abs_data = np.array([self._convert_to_absolute(frame) for frame in data])

        def animate(frame_idx):
            ax.clear()
            frame_data = abs_data[frame_idx]

            # _plot_3d의 로직과 동일하게 적용
            pose_points = frame_data[self.plot_pose_indices]
            ax.scatter(pose_points[:, 0], pose_points[:, 2], -pose_points[:, 1],
                       c='red', s=100, label='Pose', alpha=0.8)

            left_hand = frame_data[self.plot_left_hand_indices]
            ax.scatter(left_hand[:, 0], left_hand[:, 2], -left_hand[:, 1],
                       c='blue', s=50, label='왼손', alpha=0.6)

            right_hand = frame_data[self.plot_right_hand_indices]
            ax.scatter(right_hand[:, 0], right_hand[:, 2], -right_hand[:, 1],
                       c='green', s=50, label='오른손', alpha=0.6)

            ax.set_xlabel('X (좌우)')
            ax.set_ylabel('Y (깊이)')
            ax.set_zlabel('Z (높이)')
            ax.set_title(f'Frame {frame_idx}')
            ax.legend()

            ax.set_xlim([-2.5, 2.5])
            ax.set_ylim([-3.0, 3.0]) # [범위 확장]
            ax.set_zlim([-2.5, 2.5])

            # 시야각 통일
            ax.view_init(elev=30, azim=-60)

        ani = animation.FuncAnimation(fig, animate, frames=len(abs_data),
                                      interval=100, repeat=True)

        if save_path:
            ani.save(save_path, writer='pillow', fps=10)
            print(f"애니메이션 저장: {save_path}")

        plt.show()
        return ani

    def select_npy_file(self, directory: str = '.') -> str:
        """디렉토리 내 npy 파일 목록에서 하나를 선택"""
        if not os.path.exists(directory):
            print(f"오류: 디렉토리가 없습니다 - {directory}")
            return None

        npy_files = [f for f in os.listdir(directory) if f.endswith('.npy')]
        if not npy_files:
            print(f'npy 파일이 없습니다: {directory}')
            return None

        print(f'\n[ {directory} 내 npy 파일 목록 ]')
        for idx, fname in enumerate(npy_files):
            print(f'  {idx}: {fname}')

        while True:
            try:
                sel = int(input('시각화할 파일 번호를 입력하세요: '))
                if 0 <= sel < len(npy_files):
                    return os.path.join(directory, npy_files[sel])
            except Exception:
                pass
            print('잘못된 입력입니다. 다시 시도하세요.')


# 사용 예제
if __name__ == "__main__":
    visualizer = AbsoluteCoordinateVisualizer()
    npy_dir = './coordinates_output'
    npy_path = visualizer.select_npy_file(npy_dir)

    if npy_path:
        data = visualizer.load_npy_data(npy_path)

        if data is not None:
            print(f"총 프레임 수: {data.shape[0]}")
            try:
                frame_idx_input = input(f"시각화할 프레임 번호(0~{data.shape[0]-1}) 입력 (기본: 0): ")
                frame_idx = int(frame_idx_input) if frame_idx_input else 0
            except Exception:
                frame_idx = 0

            visualizer.plot_single_frame(data, frame_idx=frame_idx)

            ani_yn = input("애니메이션으로 전체 시퀀스를 보시겠습니까? (y/n): ").strip().lower()
            if ani_yn == 'y':
                print("애니메이션 생성 중... (시간이 걸릴 수 있습니다)")
                save_yn = input("GIF 파일로 저장하시겠습니까? (y/n): ").strip().lower()
                save_path = None
                if save_yn == 'y':
                    save_path = os.path.join(npy_dir, f"{os.path.basename(npy_path).split('.')[0]}_animation.gif")

                visualizer.create_animation(data, save_path=save_path)