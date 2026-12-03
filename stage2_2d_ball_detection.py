"""
==============================================================================
STAGE 2: 2D BALL DETECTION & TRAJECTORY ANNOTATOR
(UpliftingTableTennis Reference Annotation Style)
==============================================================================
- Dual-Model Ball Detection (SegFormer++ B2 + WASB) with consensus filtering
- Court ROI & Motion Gating (removes audience, referee, and shoe false positives)
- Full-length video annotation with disappearing trailing arc (20 frames)
- Model 1 (Red), Model 2 (Orange), and Filtered Trajectory (Lime Green) dots
- Matplotlib 'Agg' backend enabled to prevent Windows PyCapsule GUI crashes
- Smart Cache: Reuses raw detections if available, skipping re-scanning
==============================================================================
"""

import os
import sys
import glob
import json
import cv2
import torch
import numpy as np
import pandas as pd

# CRITICAL FIX: Force headless Agg backend to prevent Windows TkAgg crash
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from collections import deque
from tqdm import tqdm

# ==============================================================================
# PATTERN 1: SET GLOBAL OPTIMIZERS (RTX GPU & CPU OPTIMIZATION)
# ==============================================================================
cv2.setNumThreads(0)
torch.backends.cudnn.benchmark = True
if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
    torch.backends.cuda.matmul.allow_tf32 = True
if hasattr(torch.backends.cudnn, "allow_tf32"):
    torch.backends.cudnn.allow_tf32 = True


# ==============================================================================
# GPU & ENVIRONMENT SETUP
# ==============================================================================
def setup_device():
    """Detects and initializes CUDA GPU if available."""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print("=" * 65)
        print(f"[GPU DETECTED] Using GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)")
        print(f"[CUDA VERSION] PyTorch CUDA: {torch.version.cuda}")
        print("[OPTIMIZATIONS ACTIVE] RTX GPU Universal Optimizers Applied.")
        print("=" * 65)
    else:
        device = torch.device("cpu")
        print("=" * 65)
        print("[WARNING] CUDA NOT DETECTED - Running on CPU.")
        print("=" * 65)
    return device


# ==============================================================================
# PATH CONFIGURATION (AUTO-DETECTING REPOSITORY ROOT)
# ==============================================================================
CANDIDATE_PATHS = [
    r"C:\Users\vrish\Downloads\Table Tennis\TableTennis(td-2d-3d)",
    r"C:\Table Tennis\TableTennis(td-2d-3d)",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "TableTennis(td-2d-3d)"),
    os.path.dirname(os.path.abspath(__file__))
]

REPO_PATH = None
for cp in CANDIDATE_PATHS:
    if os.path.exists(os.path.join(cp, "interface.py")):
        REPO_PATH = cp
        break

if REPO_PATH is None:
    REPO_PATH = r"C:\Table Tennis\TableTennis(td-2d-3d)"

if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

VIDEOS_DIR = os.path.join(REPO_PATH, "videos")
OUTPUTS_DIR = os.path.join(REPO_PATH, "outputs")

# Fallback video directory
if not os.path.exists(VIDEOS_DIR):
    for f_dir in [
        r"C:\Users\vrish\Downloads\Table Tennis\videos",
        r"C:\Table Tennis\Dataset\videos",
        r"C:\Table Tennis\videos",
        os.path.join(os.path.dirname(REPO_PATH), "videos")
    ]:
        if os.path.exists(f_dir):
            VIDEOS_DIR = f_dir
            break

SKIP_EXISTING = True
BATCH_SIZE = 16
MICRO_BATCH_SIZE = 2

# ==============================================================================
# VISUAL ANNOTATION SETTINGS  (UpliftingTableTennis Reference Style)
# ==============================================================================
TRAIL_FRAMES = 20                 # Rolling window: last 20 frames (~0.4s at 50 FPS)
DOT_RADIUS = 5                    # Size of ball dots
SHOW_AUXILIARY_MODELS = True      # Draw Red (Model 1) and Orange (Model 2) dots

COLOR_FILTERED = (0, 255, 0)      # Lime Green (Filtered Consensus Ball)
COLOR_MODEL_1  = (0, 0, 255)      # Red (Unfiltered Model 1 - SegFormer++)
COLOR_MODEL_2  = (0, 140, 255)    # Orange (Unfiltered Model 2 - WASB)

try:
    from balldetection.helper_balldetection import extract_position_torch_gaussian as extract_position_table
except Exception:
    try:
        from tabledetection.helper_tabledetection import extract_position_torch_gaussian as extract_position_table
    except Exception:
        from inference.utils import extract_position_table


# ==============================================================================
# HELPER: LOAD STAGE 1 CALIBRATION
# ==============================================================================
def load_stage1_calibration(outputs_dir, video_basename):
    calib_dir = os.path.join(outputs_dir, video_basename, "calib")
    mint_path = os.path.join(calib_dir, "Mint.npy")
    mext_path = os.path.join(calib_dir, "Mext.npy")
    kps_path = os.path.join(calib_dir, "table_keypoints.npy")

    if os.path.exists(mint_path) and os.path.exists(mext_path) and os.path.exists(kps_path):
        try:
            Mint = np.load(mint_path)
            Mext = np.load(mext_path)
            table_kps = np.load(kps_path)
            return {
                "calib_dir": calib_dir,
                "Mint": Mint,
                "Mext": Mext,
                "table_keypoints": table_kps
            }
        except Exception:
            return None
    return None


# ==============================================================================
# PASS 1: STREAMING DUAL-MODEL BALL DETECTION
# ==============================================================================
def detect_ball_positions_streaming(video_path, primary_model, aux_model, device):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_info = {
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames
    }

    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Video {video_path} has 0 frames or invalid header.")

    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    print(f"\n[PASS 1/2] Dual-Model Ball Detection for '{video_basename}'")
    print(f"Stats: {width}x{height} @ {fps:.2f} FPS | Total Frames: {total_frames}")

    ret0, frame_0 = cap.read()
    if not ret0:
        cap.release()
        raise ValueError(f"Could not read initial frame from {video_path}")

    ret1, frame_1 = cap.read()
    if not ret1:
        cap.release()
        dummy = np.zeros((1, 3), dtype=np.float32)
        return dummy, dummy, video_info

    all_primary_list = []
    all_aux_list = []
    triplets_batch = []
    pbar = tqdm(total=total_frames, desc=f"Scanning Ball ({video_basename})")

    def predict_model_chunk(detector, triplets_chunk, micro_batch_size=MICRO_BATCH_SIZE):
        if not triplets_chunk:
            return np.empty((0, 3), dtype=np.float32)

        is_cuda = (device.type == "cuda") if isinstance(device, torch.device) else (str(device).startswith("cuda"))

        if hasattr(detector, 'model') and hasattr(detector.model, 'to'):
            model = detector.model.to(device)
            model.eval()
        elif hasattr(detector, 'to'):
            model = detector.to(device)
            model.eval()
        else:
            model = detector

        all_results = []
        for start_idx in range(0, len(triplets_chunk), micro_batch_size):
            sub_chunk = triplets_chunk[start_idx : start_idx + micro_batch_size]
            try:
                elements = []
                for imgs in sub_chunk:
                    data = {'image': imgs[1], 'prev_image': imgs[0], 'next_image': imgs[2]}
                    data = detector.transform(data)
                    elem = np.concatenate([data['prev_image'], data['image'], data['next_image']], axis=2)
                    elem = np.transpose(elem, (2, 0, 1)).astype(np.float32)
                    elements.append(elem)

                input_batch = torch.from_numpy(np.stack(elements, axis=0)).to(device)

                if is_cuda:
                    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                        predictions, _ = model(input_batch)
                else:
                    with torch.inference_mode():
                        predictions, _ = model(input_batch)

                pred_pos = extract_position_table(predictions, detector.resolution[0], detector.resolution[1])
                results_numpy = pred_pos.detach().cpu().numpy() if isinstance(pred_pos, torch.Tensor) else np.asarray(pred_pos)

                if results_numpy.ndim == 3 and results_numpy.shape[1] == 1:
                    results_numpy = results_numpy.squeeze(1)
                elif results_numpy.ndim == 1:
                    results_numpy = results_numpy[np.newaxis, :]

                all_results.append(results_numpy)
                del input_batch
                del predictions

            except Exception:
                if is_cuda:
                    torch.cuda.empty_cache()
                for imgs in sub_chunk:
                    all_results.append(np.array([[-1.0, -1.0, 0.0]], dtype=np.float32))

        if all_results:
            return np.concatenate(all_results, axis=0)
        return np.empty((0, 3), dtype=np.float32)

    def flush_batch(batch):
        if not batch:
            return
        batch_pos_prim = predict_model_chunk(primary_model, batch)
        batch_pos_aux = predict_model_chunk(aux_model, batch)
        all_primary_list.append(batch_pos_prim)
        all_aux_list.append(batch_pos_aux)

    triplets_batch.append((frame_0, frame_0, frame_1))
    pbar.update(1)

    prev_frame = frame_0
    curr_frame = frame_1

    while True:
        ret_next, next_frame = cap.read()
        if not ret_next:
            triplets_batch.append((prev_frame, curr_frame, curr_frame))
            pbar.update(1)
            break

        triplets_batch.append((prev_frame, curr_frame, next_frame))
        pbar.update(1)

        if len(triplets_batch) >= BATCH_SIZE:
            flush_batch(triplets_batch)
            triplets_batch.clear()

        prev_frame = curr_frame
        curr_frame = next_frame

    if triplets_batch:
        flush_batch(triplets_batch)
        triplets_batch.clear()

    cap.release()
    pbar.close()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    raw_primary = np.concatenate(all_primary_list, axis=0) if all_primary_list else np.empty((0, 3), dtype=np.float32)
    raw_aux = np.concatenate(all_aux_list, axis=0) if all_aux_list else np.empty((0, 3), dtype=np.float32)

    return raw_primary, raw_aux, video_info


# ==============================================================================
# PASS 2: ROBUST BALL TRAJECTORY FILTERING WITH COURT ROI & MOTION GATING
# ==============================================================================
def filter_ball_trajectory_robust(raw_primary, raw_aux, primary_model, fps, width, height):
    """
    Applies consensus filtering with Court ROI masking, stationary object rejection,
    and velocity jump gating to eliminate audience, referee, and shoe false positives.
    """
    if len(raw_primary) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32)

    filtered_positions, valid_indices, times = primary_model.filter_trajectory(
        raw_primary, raw_aux, fps
    )

    if len(valid_indices) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32)

    valid_indices = np.array(valid_indices, dtype=np.int32)
    filtered_positions = np.array(filtered_positions, dtype=np.float32)
    times = np.array(times, dtype=np.float32)

    clean_pos = []
    clean_indices = []
    clean_times = []
    recent_window = deque(maxlen=8)

    for i in range(len(valid_indices)):
        pt = filtered_positions[i]
        f_idx = valid_indices[i]
        t_sec = times[i]
        px, py = pt[0], pt[1]

        # Rule A: Court ROI Mask (ignore top 14% of frame: audience, stadium ceiling)
        if py < height * 0.14:
            continue

        # Rule B: Ignore lower 5% (floor edge/below sneakers)
        if py > height * 0.96:
            continue

        # Rule C: Stationary background object detection
        recent_window.append(np.array([px, py]))
        if len(recent_window) >= 6:
            pos_std = np.std(np.array(recent_window), axis=0)
            if np.all(pos_std < 2.5):
                continue

        # Rule D: Velocity Jump Gating (Physically impossible displacement)
        if clean_indices:
            frame_gap = f_idx - clean_indices[-1]
            dist_px = np.linalg.norm(np.array([px, py]) - np.array(clean_pos[-1]))
            max_allowed_dist = 85.0 * max(1, frame_gap)
            if dist_px > max_allowed_dist:
                recent_window.clear()
                continue

        clean_pos.append([px, py])
        clean_indices.append(f_idx)
        clean_times.append(t_sec)

    clean_pos = np.array(clean_pos, dtype=np.float32) if clean_pos else np.empty((0, 2), dtype=np.float32)
    clean_indices = np.array(clean_indices, dtype=np.int32) if clean_indices else np.empty((0,), dtype=np.int32)
    clean_times = np.array(clean_times, dtype=np.float32) if clean_times else np.empty((0,), dtype=np.float32)

    print(f" -> Consensus Filtered: {len(valid_indices)} frames")
    print(f" -> Motion/ROI Cleaned: {len(clean_indices)} valid rally frames (Removed {len(valid_indices)-len(clean_indices)} artifacts)")

    return clean_pos, clean_indices, clean_times


# ==============================================================================
# PASS 3: RENDER REFERENCE-STYLE ANNOTATED VIDEO (Reference Legend)
# ==============================================================================
def draw_legend(frame, show_aux=True):
    frame_h, frame_w = frame.shape[:2]
    scale_factor = max(1.0, frame_w / 1920.0)
    start_x = int(35 * scale_factor)
    start_y = int(45 * scale_factor)
    spacing = int(28 * scale_factor)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.70 * scale_factor
    thickness = max(1, int(round(2 * scale_factor)))

    if show_aux:
        cv2.putText(frame, "Unfiltered Model 1", (start_x, start_y),
                    font, font_scale, COLOR_MODEL_1, thickness, cv2.LINE_AA)
        cv2.putText(frame, "Unfiltered Model 2", (start_x, start_y + spacing),
                    font, font_scale, COLOR_MODEL_2, thickness, cv2.LINE_AA)
        cv2.putText(frame, "Filtered Trajectory", (start_x, start_y + 2 * spacing),
                    font, font_scale, COLOR_FILTERED, thickness, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Filtered Trajectory", (start_x, start_y),
                    font, font_scale, COLOR_FILTERED, thickness, cv2.LINE_AA)


def render_annotated_video(video_path, output_video_path, valid_indices, filtered_positions,
                           video_info, raw_primary=None, raw_aux=None, stage1_data=None):
    """
    Renders full-length video matching the reference UpliftingTableTennis visual style:
      - 20-frame rolling window of trailing dots
      - Red dots (Model 1: SegFormer++) and Orange dots (Model 2: WASB)
      - Lime Green dots with border for consensus trajectory
      - Top-left reference legend
      - Table keypoints with indices
      - Dynamically scaled for 1080p, 4K, or any input resolution
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return

    fps = video_info["fps"]
    width = video_info["width"]
    height = video_info["height"]
    total_frames = video_info["total_frames"]

    scale_factor = max(1.0, width / 1920.0)
    dot_radius = max(5, int(round(DOT_RADIUS * scale_factor)))
    dot_border = max(1, int(round(scale_factor)))
    tbl_font_scale = max(0.45, 0.50 * scale_factor)
    tbl_font_thick = max(1, int(round(scale_factor)))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # Fast O(1) lookup dictionary: {frame_idx: (x, y)}
    filtered_dict = {
        int(f_idx): (float(pos[0]), float(pos[1]))
        for f_idx, pos in zip(valid_indices, filtered_positions)
    }

    table_kps = stage1_data["table_keypoints"] if stage1_data is not None else None
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="Writing 2D Video ")

    current_frame = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        annotated = frame.copy()

        # 1. Draw Table Keypoints with Indices (from Stage 1)
        if table_kps is not None:
            kps_frame = table_kps[min(current_frame, len(table_kps) - 1)] if table_kps.ndim == 3 else table_kps
            for kp_idx, pt in enumerate(kps_frame):
                if 0 < pt[0] < width and 0 < pt[1] < height:
                    cv2.circle(annotated, (int(round(pt[0])), int(round(pt[1]))), dot_radius, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(annotated, str(kp_idx),
                                (int(round(pt[0])) + int(5 * scale_factor), int(round(pt[1])) - int(5 * scale_factor)),
                                cv2.FONT_HERSHEY_SIMPLEX, tbl_font_scale, (255, 255, 255), tbl_font_thick, cv2.LINE_AA)

        # ----------------------------------------------------------------------
        # DISAPPEARING TRAIL (Rolling Window of Last 20 Frames)
        # Only draw detections within [current_frame - TRAIL_FRAMES + 1, current_frame]
        # ----------------------------------------------------------------------
        window_start = max(0, current_frame - TRAIL_FRAMES + 1)
        window_end = current_frame + 1

        # 2. Unfiltered Model 1 (Red) and Model 2 (Orange) Dots
        if SHOW_AUXILIARY_MODELS:
            for f_idx in range(window_start, window_end):
                if f_idx not in filtered_dict:
                    # Model 1 (SegFormer++ B2)
                    if raw_primary is not None and f_idx < len(raw_primary):
                        x1, y1, v1 = raw_primary[f_idx]
                        if v1 == 1 and 0 < x1 < width and 0 < y1 < height:
                            cv2.circle(annotated, (int(round(x1)), int(round(y1))),
                                       dot_radius, COLOR_MODEL_1, -1, cv2.LINE_AA)

                    # Model 2 (WASB)
                    if raw_aux is not None and f_idx < len(raw_aux):
                        x2, y2, v2 = raw_aux[f_idx]
                        if v2 == 1 and 0 < x2 < width and 0 < y2 < height:
                            cv2.circle(annotated, (int(round(x2)), int(round(y2))),
                                       dot_radius, COLOR_MODEL_2, -1, cv2.LINE_AA)

        # 3. Filtered Trajectory (Lime Green Dots with Dark Green Border)
        for f_idx in range(window_start, window_end):
            if f_idx in filtered_dict:
                bx, by = filtered_dict[f_idx]
                if 0 < bx < width and 0 < by < height:
                    cx, cy = int(round(bx)), int(round(by))
                    # Contrast border for visibility on bright floors
                    cv2.circle(annotated, (cx, cy), dot_radius + dot_border, (0, 80, 0), dot_border, cv2.LINE_AA)
                    cv2.circle(annotated, (cx, cy), dot_radius, COLOR_FILTERED, -1, cv2.LINE_AA)

        # 4. Legend (Top-Left)
        draw_legend(annotated, show_aux=SHOW_AUXILIARY_MODELS)

        out_writer.write(annotated)
        current_frame += 1
        pbar.update(1)

    cap.release()
    out_writer.release()
    pbar.close()
    print(f"[SAVED] Reference-Style 2D Video -> {output_video_path}")


# ==============================================================================
# PASS 4: STATIC TRAJECTORY OVERVIEW PLOT (HEADLESS SAFE)
# ==============================================================================
def generate_trajectory_plot(video_path, valid_indices, filtered_positions, output_plot_path, stage1_data=None):
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        bg_frame_idx = int(valid_indices[len(valid_indices) // 2]) if len(valid_indices) > 0 else total_frames // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, bg_frame_idx)
        ret, bg_frame = cap.read()
        cap.release()

        if not ret or bg_frame is None:
            return

        bg_rgb = cv2.cvtColor(bg_frame, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(15, 9), dpi=200)
        plt.imshow(bg_rgb)

        if stage1_data is not None and "table_keypoints" in stage1_data:
            kps = stage1_data["table_keypoints"]
            if len(kps.shape) == 3:
                kps = kps[min(bg_frame_idx, len(kps) - 1)]
            valid_tbl = kps[(kps[:, 0] > 0) & (kps[:, 1] > 0)]
            if len(valid_tbl) > 0:
                plt.scatter(valid_tbl[:, 0], valid_tbl[:, 1], c='red', s=45, edgecolors='white', linewidths=1.2, label='Table Keypoints', zorder=2)

        if len(filtered_positions) > 0:
            x_pts = filtered_positions[:, 0]
            y_pts = filtered_positions[:, 1]

            for i in range(len(valid_indices) - 1):
                if valid_indices[i + 1] - valid_indices[i] <= 4:
                    plt.plot([x_pts[i], x_pts[i + 1]], [y_pts[i], y_pts[i + 1]], color='cyan', linewidth=1.8, alpha=0.75, zorder=3)

            scatter = plt.scatter(x_pts, y_pts, c=np.arange(len(x_pts)), cmap='plasma', s=35, edgecolors='black', linewidths=0.6, label=f'Ball Trajectory ({len(filtered_positions)} pts)', zorder=4)
            cbar = plt.colorbar(scatter, fraction=0.03, pad=0.02)
            cbar.set_label('Progress Index', rotation=270, labelpad=15)
            plt.scatter(x_pts[0], y_pts[0], c='lime', s=140, marker='*', edgecolors='black', label='Start Point', zorder=5)
            plt.scatter(x_pts[-1], y_pts[-1], c='magenta', s=140, marker='X', edgecolors='black', label='End Point', zorder=5)

        plt.title(f"2D Ball Flight Trajectory — {os.path.basename(video_path)} (Cleaned Motion Consensus)", fontsize=13, fontweight='bold', pad=12)
        plt.legend(loc='upper right', framealpha=0.9, fontsize=9)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_plot_path, bbox_inches='tight')
        plt.close('all')
        print(f"[SAVED] 2D Trajectory Plot -> {output_plot_path}")
    except Exception as e:
        print(f"[PLOT WARNING] Could not save 2D plot: {e}")
        plt.close('all')


# ==============================================================================
# PASS 5: EXPORT ARRAYS, CSV, JSON
# ==============================================================================
def export_trajectory_data(out_dir, video_basename, video_info, raw_primary, raw_aux,
                           valid_indices, filtered_positions, times, stage1_data=None,
                           filtered_positions_1080=None, raw_primary_1080=None):
    os.makedirs(out_dir, exist_ok=True)
    fps = video_info["fps"]
    total_frames = video_info["total_frames"]

    filtered_npy_path = os.path.join(out_dir, "ball_trajectory_2d_filtered.npy")
    valid_indices_path = os.path.join(out_dir, "valid_frame_indices.npy")
    times_npy_path = os.path.join(out_dir, "trajectory_timestamps.npy")
    per_frame_npy_path = os.path.join(out_dir, "ball_trajectory_per_frame.npy")

    # Native resolution arrays (for display, rendering, analysis)
    np.save(filtered_npy_path, filtered_positions)
    np.save(valid_indices_path, valid_indices)
    np.save(times_npy_path, times)
    np.save(os.path.join(out_dir, "ball_trajectory_2d_raw_primary.npy"), raw_primary)
    np.save(os.path.join(out_dir, "ball_trajectory_2d_raw_aux.npy"), raw_aux)

    # Also save 1080p canonical arrays if scaled (for downstream 3D uplifting model)
    if filtered_positions_1080 is not None:
        np.save(os.path.join(out_dir, "ball_trajectory_2d_filtered_1080.npy"), filtered_positions_1080)
    if raw_primary_1080 is not None:
        np.save(os.path.join(out_dir, "ball_trajectory_2d_raw_primary_1080.npy"), raw_primary_1080)

    per_frame_arr = np.zeros((total_frames, 4), dtype=np.float32)
    per_frame_arr[:, 0] = np.arange(total_frames)
    valid_set = set(valid_indices.tolist())
    valid_lookup = {int(idx): pos for idx, pos in zip(valid_indices, filtered_positions)}

    for t in range(total_frames):
        if t in valid_set:
            per_frame_arr[t, 1:3] = valid_lookup[t]
            per_frame_arr[t, 3] = 1.0
        else:
            per_frame_arr[t, 1:3] = raw_primary[t, :2] if t < len(raw_primary) else [-1.0, -1.0]
            per_frame_arr[t, 3] = 0.0

    np.save(per_frame_npy_path, per_frame_arr)
    np.save(os.path.join(out_dir, "filtered_trajectory_2d.npy"), filtered_positions)
    np.save(os.path.join(out_dir, "valid_indices.npy"), valid_indices)
    np.save(os.path.join(out_dir, f"{video_basename}_per_frame_trajectory_2d.npy"), per_frame_arr)

    csv_path = os.path.join(out_dir, f"{video_basename}_trajectory_2d.csv")
    csv_rows = []
    for t in range(total_frames):
        is_val = 1 if t in valid_set else 0
        csv_rows.append({
            "frame_idx": t,
            "timestamp_sec": round(float(t / fps), 4),
            "is_valid": is_val,
            "ball_x": round(float(valid_lookup[t][0]), 2) if is_val else "",
            "ball_y": round(float(valid_lookup[t][1]), 2) if is_val else "",
            "primary_x": round(float(raw_primary[t, 0]), 2) if t < len(raw_primary) else "",
            "primary_y": round(float(raw_primary[t, 1]), 2) if t < len(raw_primary) else "",
            "aux_x": round(float(raw_aux[t, 0]), 2) if t < len(raw_aux) else "",
            "aux_y": round(float(raw_aux[t, 1]), 2) if t < len(raw_aux) else ""
        })

    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    json_path = os.path.join(out_dir, f"{video_basename}_trajectory_summary.json")
    metadata = {
        "video_basename": video_basename,
        "width": video_info["width"],
        "height": video_info["height"],
        "fps": video_info["fps"],
        "total_frames": total_frames,
        "duration_sec": round(float(total_frames / fps), 2),
        "filtered_valid_detections": int(len(valid_indices)),
        "validation_rate_pct": round((len(valid_indices) / max(1, total_frames)) * 100.0, 2),
        "stage1_calib_linked": stage1_data is not None
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)


# ==============================================================================
# MAIN PROCESSOR FOR SINGLE VIDEO (SMART CACHE-ENABLED & RESOLUTION-AWARE)
# ==============================================================================
def process_stage_2_video(video_path, primary_model, aux_model, device, skip_existing=SKIP_EXISTING):
    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = os.path.join(OUTPUTS_DIR, video_basename, "trajectory_2d")
    os.makedirs(out_dir, exist_ok=True)

    annotated_video_path = os.path.join(out_dir, f"{video_basename}_ball_2d_annotated.mp4")
    plot_path = os.path.join(out_dir, f"{video_basename}_2d_trajectory_plot.png")

    if skip_existing and os.path.exists(annotated_video_path) and os.path.getsize(annotated_video_path) > 100000:
        print(f"[SKIP] Video '{video_basename}' Stage 2 outputs exist in: {out_dir}")
        return

    print("\n" + "=" * 65)
    print(f"STAGE 2 — PROCESSING 2D TRAJECTORY: {video_basename}")
    print(f"Input Video:      {video_path}")
    print(f"Output Directory: {out_dir}")
    print("=" * 65)

    stage1_data = load_stage1_calibration(OUTPUTS_DIR, video_basename)

    # SMART CACHE: Check if raw dual-model detections are already saved on disk
    raw_prim_path = os.path.join(out_dir, "ball_trajectory_2d_raw_primary.npy")
    raw_aux_path = os.path.join(out_dir, "ball_trajectory_2d_raw_aux.npy")

    cap = cv2.VideoCapture(video_path)
    video_info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS) or 50.0,
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    }
    cap.release()

    width = video_info["width"]
    height = video_info["height"]
    scale_x = width / 1920.0
    scale_y = height / 1080.0

    if scale_x != 1.0 or scale_y != 1.0:
        print(f"[RESOLUTION ADAPTATION] Video {width}x{height} detected. Scale factor vs 1080p model: ({scale_x:.2f}x, {scale_y:.2f}x)")

    # 1. Obtain raw dual-model predictions (in 1080p model coordinate space)
    if skip_existing and os.path.exists(raw_prim_path) and os.path.exists(raw_aux_path):
        print("[CACHE FOUND] Loading precomputed dual-model detections from disk...")
        cached_prim = np.load(raw_prim_path)
        cached_aux = np.load(raw_aux_path)

        # Check if the cached array was already saved in native coordinates
        max_x = max(np.max(cached_prim[:, 0]) if len(cached_prim) > 0 else 0,
                    np.max(cached_aux[:, 0]) if len(cached_aux) > 0 else 0)
        if scale_x > 1.2 and max_x > 1920.0:
            raw_primary_1080 = cached_prim.copy()
            raw_primary_1080[:, 0] /= scale_x
            raw_primary_1080[:, 1] /= scale_y
            raw_aux_1080 = cached_aux.copy()
            raw_aux_1080[:, 0] /= scale_x
            raw_aux_1080[:, 1] /= scale_y
        else:
            raw_primary_1080 = cached_prim
            raw_aux_1080 = cached_aux
    else:
        # Run GPU dual-model streaming (outputs strictly in 1920x1080 space)
        raw_primary_1080, raw_aux_1080, video_info = detect_ball_positions_streaming(video_path, primary_model, aux_model, device)

    # 2. Robust Trajectory Filtering (Performed in 1920x1080 space for tuned thresholds)
    filtered_positions_1080, valid_indices, times = filter_ball_trajectory_robust(
        raw_primary_1080, raw_aux_1080, primary_model, video_info["fps"], 1920, 1080
    )

    if len(valid_indices) == 0:
        print(f"[WARNING] No valid ball trajectory found for {video_basename}.")
        return

    # 3. Scale coordinates to Native Video Resolution for accurate rendering and metrics
    if scale_x != 1.0 or scale_y != 1.0:
        raw_primary = raw_primary_1080.copy()
        raw_primary[:, 0] *= scale_x
        raw_primary[:, 1] *= scale_y

        raw_aux = raw_aux_1080.copy()
        raw_aux[:, 0] *= scale_x
        raw_aux[:, 1] *= scale_y

        filtered_positions = filtered_positions_1080.copy()
        filtered_positions[:, 0] *= scale_x
        filtered_positions[:, 1] *= scale_y
    else:
        raw_primary = raw_primary_1080
        raw_aux = raw_aux_1080
        filtered_positions = filtered_positions_1080

    # 4. Export Data (Both native and 1080p arrays)
    export_trajectory_data(
        out_dir=out_dir,
        video_basename=video_basename,
        video_info=video_info,
        raw_primary=raw_primary,
        raw_aux=raw_aux,
        valid_indices=valid_indices,
        filtered_positions=filtered_positions,
        times=times,
        stage1_data=stage1_data,
        filtered_positions_1080=filtered_positions_1080,
        raw_primary_1080=raw_primary_1080
    )

    # 5. Plots & Video (Rendered in Native Resolution)
    generate_trajectory_plot(video_path, valid_indices, filtered_positions, plot_path, stage1_data)
    render_annotated_video(
        video_path=video_path,
        output_video_path=annotated_video_path,
        valid_indices=valid_indices,
        filtered_positions=filtered_positions,
        video_info=video_info,
        raw_primary=raw_primary,
        raw_aux=raw_aux,
        stage1_data=stage1_data
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    device = setup_device()
    skip_existing = SKIP_EXISTING
    if "--overwrite" in sys.argv or "--force" in sys.argv:
        skip_existing = False
        print("[INFO] Overwrite flag detected: will re-process videos.")

    # Optional target video filter: --video <filename_or_substring>
    target_video = None
    for idx, arg in enumerate(sys.argv):
        if arg == "--video" and idx + 1 < len(sys.argv):
            target_video = sys.argv[idx + 1].strip()

    video_files = sorted(
        glob.glob(os.path.join(VIDEOS_DIR, "*.mp4")) + \
        glob.glob(os.path.join(VIDEOS_DIR, "*.avi")) + \
        glob.glob(os.path.join(VIDEOS_DIR, "*.mkv"))
    )

    if not video_files:
        print(f"[ERROR] No video files found in {VIDEOS_DIR}")
        return

    # Filter to specific target video if provided
    if target_video:
        target_name = os.path.basename(target_video)
        matched = [v for v in video_files if target_name in os.path.basename(v) or target_video in os.path.basename(v)]
        if matched:
            video_files = matched
            print(f"[FILTER] Target video specified: running only for {len(video_files)} video(s): {[os.path.basename(v) for v in video_files]}")
        else:
            print(f"[ERROR] Target video '{target_video}' not found in {VIDEOS_DIR}")
            return

    print(f"\nLoading Ball Detection Models from: {REPO_PATH}")
    primary_ball_model = torch.hub.load(REPO_PATH, 'ball_detection', model_name='segformerpp_b2', source='local', trust_repo=True)
    aux_ball_model = torch.hub.load(REPO_PATH, 'ball_detection', model_name='wasb', source='local', trust_repo=True)

    for vid_path in video_files:
        process_stage_2_video(vid_path, primary_ball_model, aux_ball_model, device, skip_existing=skip_existing)

    print("\n[COMPLETE] All videos finished Stage 2!")


if __name__ == "__main__":
    main()