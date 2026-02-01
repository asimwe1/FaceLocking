# src/align.py
"""
Alignment demo using your WORKING pipeline:
- Haar face detection (fast)
- MediaPipe FaceMesh -> 5 keypoints (stable)

This avoids the bug in haar_5pt.py where the aligned window was shown
only after the loop and using stale variables.

Run:
python -m src.align 

Keys:
q quit
s save current aligned face to data/debug_aligned/<timestamp>.jpg
"""
from __future__ import annotations
import os
import time
from pathlib import Path
from typing import Tuple
import cv2
import numpy as np

# Import from your existing script
from .haar_5pt import Haar5ptDetector, align_face_5pt

def _put_text(frame, text: str, position=(10, 30), font_scale=0.8, line_thickness=2):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), line_thickness, cv2.LINE_AA)

def _safe_imshow(window_name: str, frame: np.ndarray):
    if frame is None:
        return
    cv2.imshow(window_name, frame)

def main(
    cam_index: int = 0,
    out_size: Tuple[int, int] = (112, 112),
    mirror: bool = True,
):
    video_capture = cv2.VideoCapture(cam_index)
    detector = Haar5ptDetector(
        min_size=(70, 70),
        smooth_alpha=0.80,
        debug=True,
    )
    output_width, output_height = int(out_size[0]), int(out_size[1])
    blank_frame = np.zeros((output_height, output_width, 3), dtype=np.uint8)
    save_dir = Path("data/debug_aligned")
    save_dir.mkdir(parents=True, exist_ok=True)
    last_aligned_face = blank_frame.copy()
    fps_time_start = time.time()
    fps_frame_count = 0
    fps = 0.0
    print("align running. Press 'q' to quit, 's' to save aligned face.")
    while True:
        ok, frame = video_capture.read()
        if not ok:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        
        detected_faces = detector.detect(frame, max_faces=1)
        
        visualization = frame.copy()
        aligned_face = None
        
        if detected_faces:
            face = detected_faces[0]
            
            cv2.rectangle(visualization, (face.x1, face.y1), (face.x2, face.y2), (0, 255, 0), 2)
            for (x, y) in face.kps.astype(int):
                cv2.circle(visualization, (int(x), int(y)), 3, (0, 255, 0), -1)
                
            aligned_face, _M = align_face_5pt(frame, face.kps, out_size=out_size)
            
            if aligned_face is not None and aligned_face.size:
                last_aligned_face = aligned_face
            _put_text(visualization, "OK (Haar + FaceMesh 5pt)", (10, 30), 0.75, 2)
        else:
            _put_text(visualization, "no face", (10, 30), 0.9, 2)
        
        fps_frame_count += 1
        elapsed_time = time.time() - fps_time_start
        if elapsed_time >= 1.0:
            fps = fps_frame_count / elapsed_time
            fps_frame_count = 0
            fps_time_start = time.time()
        
        _put_text(visualization, f"FPS: {fps:.1f}", (10, 60), 0.75, 2)
        _put_text(visualization, f"warp: 5pt -> {output_width}x{output_height}", (10, 90), 0.75, 2)
        
        _safe_imshow("align - camera", visualization)
        _safe_imshow("align - aligned", last_aligned_face)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            timestamp = int(time.time() * 1000)
            out_path = save_dir / f"{timestamp}.jpg"
            cv2.imwrite(str(out_path), last_aligned_face)
            print(f"[align] saved: {out_path}")
            
    video_capture.release()
    cv2.destroyAllWindows()
        
if __name__ == "__main__":
    main()