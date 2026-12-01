import os

import cv2

def record_video_for_notebook(video_path_to_save_to):
    '''
    Ensure directoru has been created. 
    '''
    cap = cv2.VideoCapture(0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(video_path_to_save_to, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))

    print("Recording... press 'q' in the preview window to stop")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        cv2.imshow("Camera", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1) 
    print("Saved to recording.mp4")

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