import os

import cv2

def extract_frames_per_second(video_path, output_folder, frames_per_sec=1):
    '''
    Converts videos to frames, where each frame is a captured photo
    
    Hyperparameter here is frames_per_sec
    '''
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(round(video_fps / frames_per_sec))

    frame_count = 0
    saved_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_count % frame_interval == 0:
            frame_filename = os.path.join(output_folder, f"frame_{saved_count:04d}.jpg")
            cv2.imwrite(frame_filename, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Saved {saved_count} frames.")