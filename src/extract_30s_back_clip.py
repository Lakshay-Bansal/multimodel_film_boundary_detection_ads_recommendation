import cv2
import os
import pandas as pd

def cut_clip(video_path, frame_number, output_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    start_frame = max(0, int(frame_number - (30 * fps)))
    end_frame = min(cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1, int(frame_number + (30 * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Change codec to 'mp4v' for MP4 format
    out = cv2.VideoWriter(output_path, fourcc, fps, (int(cap.get(3)), int(cap.get(4))))

    while cap.isOpened() and start_frame <= frame_number:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        start_frame += 1

    cap.release()
    out.release()

def format_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

def generate_30s_back_scene_clips(movie_name: str):
    movie_basename = os.path.basename(movie_name)
    movie_stem = os.path.splitext(movie_basename)[0]

    video_path = os.path.join(os.getcwd(), f'Movie/{movie_basename}')
    if not os.path.exists(video_path):
        alt_video = os.path.join(os.getcwd(), f'Movie/{movie_stem}/{movie_basename}')
        if os.path.exists(alt_video):
            video_path = alt_video

    # Output path where clips and boundary files are stored
    output_path = os.path.join(os.getcwd(), f'result/{movie_basename}_scene_clips')
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    fileName = os.path.join(output_path, f'{movie_basename}.theshold_scenes_final.txt')
    if not os.path.exists(fileName):
        alt_file = os.path.join(os.getcwd(), f'Movie/{movie_basename}.theshold_scenes_final.txt')
        if os.path.exists(alt_file):
            fileName = alt_file
        else:
            alt_file2 = os.path.join(os.getcwd(), f'Movie/{movie_stem}/{movie_basename}.theshold_scenes_final.txt')
            if os.path.exists(alt_file2):
                fileName = alt_file2

    df = pd.read_csv(fileName, sep=' ', header=None)
    df.columns = ['start', 'end']

    for clip_num, start_frame in enumerate(df["start"]):
        output_clip_path = os.path.join(output_path, f"{clip_num+1}_{start_frame}.mp4")
        cut_clip(video_path, start_frame, output_clip_path)
