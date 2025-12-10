import cv2
import mediapipe as mp
import pickle
import os
import sys

def gerar_pickle(video_path, out_dir="landmarks"):
    os.makedirs(out_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(video_path))[0]
    out_file = os.path.join(out_dir, f"landmarks_{base}.pickle")

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False,
                        model_complexity=1,
                        smooth_landmarks=True,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Erro ao abrir o vídeo.")
        return

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if res.pose_landmarks:
            frames.append(res.pose_landmarks)
        else:
            frames.append(None)

    cap.release()
    pose.close()

    with open(out_file, "wb") as f:
        pickle.dump(frames, f)

    print("Gerado:", out_file)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python gera_pickles.py caminho_do_video")
        sys.exit(1)

    gerar_pickle(sys.argv[1])
