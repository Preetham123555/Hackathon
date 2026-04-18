import cv2
import numpy as np
import mediapipe as mp
from config import OUTPUT_WIDTH, OUTPUT_HEIGHT

def get_face_center(frame, detector):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    import mediapipe as mp
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    if not result.detections:
        return None
    best = result.detections[0]
    bbox = best.bounding_box
    cx = bbox.origin_x + bbox.width // 2
    cy = bbox.origin_y + bbox.height // 2
    return cx, cy

def crop_frame_to_9_16(frame, face_cx, frame_width, frame_height):
    target_ratio = OUTPUT_WIDTH / OUTPUT_HEIGHT
    crop_h = frame_height
    crop_w = int(crop_h * target_ratio)
    if crop_w > frame_width:
        crop_w = frame_width
        crop_h = int(crop_w / target_ratio)
    x_start = max(0, min(face_cx - crop_w // 2, frame_width - crop_w))
    y_start = max(0, (frame_height - crop_h) // 2)
    cropped = frame[y_start:y_start + crop_h, x_start:x_start + crop_w]
    return cv2.resize(cropped, (OUTPUT_WIDTH, OUTPUT_HEIGHT), interpolation=cv2.INTER_LANCZOS4)

def smart_crop_video(input_path: str, output_path: str, start_sec: float, end_sec: float):
    print(f"[face_cropper] Smart cropping {start_sec:.1f}s → {end_sec:.1f}s")

    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    base_options = python.BaseOptions(model_asset_path="face_detector.tflite")
    options = vision.FaceDetectorOptions(base_options=base_options)
    detector = vision.FaceDetector.create_from_options(options)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = int(start_sec * original_fps)
    end_frame   = int(end_sec   * original_fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, original_fps, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

    smooth_cx = float(frame_width // 2)
    last_face_cx = frame_width // 2
    SMOOTH_ALPHA = 0.05
    frame_idx = start_frame

    while cap.isOpened() and frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % 5 == 0:
            face_center = get_face_center(frame, detector)
            if face_center:
                last_face_cx = face_center[0]
        smooth_cx = smooth_cx * (1 - SMOOTH_ALPHA) + last_face_cx * SMOOTH_ALPHA
        cropped = crop_frame_to_9_16(frame, int(smooth_cx), frame_width, frame_height)
        out.write(cropped)
        frame_idx += 1

    cap.release()
    out.release()
    detector.close()
    print(f"[face_cropper] Done → {output_path}")
    return output_path