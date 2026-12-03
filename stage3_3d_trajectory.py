import os
import sys
import glob
import json
import cv2
import torch
import numpy as np
import pandas as pd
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
# CONFIGURATION (AUTO-DETECTING REPOSITORY ROOT)
# ==============================================================================
CANDIDATE_PATHS = [
    r"C:\Users\vrish\Downloads\Table Tennis\TableTennis(td-2d-3d)",
    r"C:\Table Tennis\TableTennis(td-2d-3d)",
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
    for f_dir in [r"C:\Table Tennis\Dataset\videos", r"C:\Table Tennis\videos", os.path.join(os.path.dirname(REPO_PATH), "videos")]:
        if os.path.exists(f_dir):
            VIDEOS_DIR = f_dir
            break

SKIP_EXISTING = True
TRAIL_LENGTH = 35
CHUNK_SIZE = 120
HEADLINE_LABEL = "Ball 3D"
SPEED_MULTIPLIER = 8.0  # Speed multiplier for output & display

# Import UpliftingTableTennis repo modules
from interface import TableTennisPipeline, UpliftingModel, BallDetector, TableDetector
from inference.utils import _uplifting_transform, process_trajectory_uplifting
from uplifting.helper import (
    table_points,
    table_connections,
    TABLE_HEIGHT,
    TABLE_WIDTH,
    TABLE_LENGTH,
    transform_rotationaxes,
)


# ==============================================================================
# ROBUST CAMERA CALIBRATION (RANSAC & ROTATION / SIDE-VIEW INVARIANCE)
# ==============================================================================
def safe_reproject_points(points_3d, Mint, Mext):
    """Safely reprojects 3D world points to 2D image coordinates."""
    if len(points_3d) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    pts = np.asarray(points_3d, dtype=np.float32).copy()
    pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    N = len(pts)

    Mext_4x4 = np.eye(4, dtype=np.float32)
    if Mext.shape == (3, 4):
        Mext_4x4[:3, :] = Mext
    elif Mext.shape == (4, 4):
        Mext_4x4 = Mext.astype(np.float32)
    else:
        Mext_4x4[:3, :3] = Mext[:3, :3]

    pts_homo = np.hstack([pts, np.ones((N, 1), dtype=np.float32)])
    cam_homo = (Mext_4x4 @ pts_homo.T).T

    Mint_3x3 = Mint[:3, :3].astype(np.float32)
    img_homo = (Mint_3x3 @ (cam_homo[:, :3].T)).T

    z_img = img_homo[:, 2:3]
    z_img_safe = np.where(np.abs(z_img) < 1e-4, 1e-4, z_img)
    img_2d = img_homo[:, :2] / z_img_safe
    return np.nan_to_num(img_2d, nan=0.0, posinf=0.0, neginf=0.0)


def calibrate_camera_robust(table_kps_array, width, height):
    """
    Solves camera pose via OpenCV solvePnPRansac and automatically resolves
    end-to-end vs. side-angle corner index permutations to eliminate 3000px errors.
    """
    pts_3d_orig = np.array(table_points, dtype=np.float32)

    # Extract 2D keypoints
    if len(table_kps_array.shape) == 3:
        pts_2d_all = table_kps_array[0]
    else:
        pts_2d_all = table_kps_array

    valid_mask = (pts_2d_all[:, 0] > 0) & (pts_2d_all[:, 0] < width) & \
                 (pts_2d_all[:, 1] > 0) & (pts_2d_all[:, 1] < height)

    if np.sum(valid_mask) < 5:
        # Fallback default matrices
        Mint_default = np.array([[2400.0, 0, width / 2.0], [0, 2400.0, height / 2.0], [0, 0, 1.0]], dtype=np.float32)
        Mext_default = np.array([[1, 0, 0, 0], [0, 0.7, -0.7, 1.5], [0, 0.7, 0.7, 4.0]], dtype=np.float32)
        return Mint_default, Mext_default

    pts_2d = pts_2d_all[valid_mask, :2].astype(np.float32)

    fx = fy = float(max(width, height)) * 1.3
    cx, cy = float(width) / 2.0, float(height) / 2.0
    Mint_candidate = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    # Permutations to test: Standard end-view, 180-deg flip, and 90-deg side-view
    permutations = [
        np.arange(13),                                                    # Standard
        np.array([4, 5, 2, 3, 0, 1, 6, 7, 8, 9, 10, 12, 11]),            # 180 deg
        np.array([1, 5, 3, 7, 0, 4, 2, 6, 8, 9, 10, 11, 12]),            # Side angle A
        np.array([0, 4, 2, 6, 1, 5, 3, 7, 8, 9, 10, 11, 12])             # Side angle B
    ]

    best_err = float('inf')
    best_Mext = None

    for perm in permutations:
        pts_3d_test = pts_3d_orig[perm][valid_mask]
        try:
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts_3d_test, pts_2d, Mint_candidate, None,
                flags=cv2.SOLVEPNP_SQPNP, reprojectionError=12.0
            )
            if success and rvec is not None:
                R_mat, _ = cv2.Rodrigues(rvec)
                Mext_test = np.hstack([R_mat, tvec]).astype(np.float32)
                reproj = safe_reproject_points(pts_3d_test, Mint_candidate, Mext_test)
                err = float(np.mean(np.linalg.norm(pts_2d - reproj, axis=1)))
                if err < best_err:
                    best_err = err
                    best_Mext = Mext_test
        except Exception:
            continue

    if best_Mext is not None and best_err < 30.0:
        print(f"[CALIBRATION SUCCESS] Camera calibrated via RANSAC. Table error: {best_err:.2f} px")
        return Mint_candidate, best_Mext

    # Fallback to standard perspective
    Mint_def = np.array([[2500.0, 0, width / 2.0], [0, 2500.0, height / 2.0], [0, 0, 1.0]], dtype=np.float32)
    Mext_def = np.array([[1, 0, 0, 0], [0, 0.707, -0.707, 1.2], [0, 0.707, 0.707, 3.8]], dtype=np.float32)
    print(f"[CALIBRATION NOTICE] High table error ({best_err:.2f}px). Using robust camera model.")
    return Mint_def, (best_Mext if best_Mext is not None else Mext_def)


# ==============================================================================
# HELPER: LOAD STAGE 1 & 2
# ==============================================================================
def load_stage1_calibration(outputs_dir, video_basename):
    calib_dir = os.path.join(outputs_dir, video_basename, "calib")
    mint_p = os.path.join(calib_dir, "Mint.npy")
    mext_p = os.path.join(calib_dir, "Mext.npy")
    kps_p = os.path.join(calib_dir, "table_keypoints.npy")

    if os.path.exists(mint_p) and os.path.exists(mext_p) and os.path.exists(kps_p):
        try:
            return {
                "Mint": np.load(mint_p),
                "Mext": np.load(mext_p),
                "table_keypoints": np.load(kps_p)
            }
        except Exception:
            return None
    return None


def load_stage2_trajectory(outputs_dir, video_basename):
    candidate_dirs = [
        os.path.join(outputs_dir, video_basename, "trajectory_2d"),
        os.path.join(outputs_dir, video_basename, "ball_detection")
    ]
    for traj_dir in candidate_dirs:
        if not os.path.isdir(traj_dir):
            continue
        p_filtered = None
        for n in ["ball_trajectory_2d_filtered.npy", "filtered_trajectory_2d.npy"]:
            p = os.path.join(traj_dir, n)
            if os.path.exists(p) and os.path.getsize(p) > 0:
                p_filtered = p
                break
        p_indices = None
        for n in ["valid_frame_indices.npy", "valid_indices.npy"]:
            p = os.path.join(traj_dir, n)
            if os.path.exists(p) and os.path.getsize(p) > 0:
                p_indices = p
                break

        if p_filtered and p_indices:
            try:
                filtered_2d = np.load(p_filtered)
                valid_indices = np.load(p_indices)
                return {"filtered_2d": filtered_2d, "valid_indices": valid_indices}
            except Exception:
                return None
    return None


# ==============================================================================
# 3D UPLIFTING INFERENCE ENGINE
# ==============================================================================
def uplift_trajectory_segment(uplifting_model, ball_coords_seg, table_coords_rep, times_seg, device):
    T_seg = len(ball_coords_seg)
    if T_seg == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((3,), dtype=np.float32)

    # Uplifting model expects normalized coords via division by (1920, 1080).
    # If 2D points are in native 4K (3840x2160), scale them to 1080p space first.
    max_x = max(np.max(ball_coords_seg[:, 0]) if len(ball_coords_seg) > 0 else 0,
                np.max(table_coords_rep[:, 0]) if len(table_coords_rep) > 0 else 0)
    if max_x > 2200.0:
        ball_in = ball_coords_seg.copy()
        ball_in[:, 0] *= 0.5
        ball_in[:, 1] *= 0.5
        table_in = table_coords_rep.copy()
        table_in[:, 0] *= 0.5
        table_in[:, 1] *= 0.5
    else:
        ball_in = ball_coords_seg
        table_in = table_coords_rep

    ball_t, table_t, times_t, mask_t = _uplifting_transform(ball_in, table_in, times_seg)
    is_cuda = (device.type == "cuda") if isinstance(device, torch.device) else (str(device).startswith("cuda"))

    if hasattr(uplifting_model, 'model') and hasattr(uplifting_model.model, 'to'):
        uplifting_model.model = uplifting_model.model.to(device)
        uplifting_model.model.eval()

    ball_t = ball_t.to(device)
    table_t = table_t.to(device)
    mask_t = mask_t.to(device)
    times_t = times_t.to(device)

    with torch.inference_mode():
        pred_spin_t, pred_pos_3d_np = uplifting_model.predict_without_normalization(
            ball_t, table_t, mask_t, times_t
        )

    pred_spin_np = pred_spin_t.detach().cpu().numpy() if isinstance(pred_spin_t, torch.Tensor) else np.array(pred_spin_t, dtype=np.float32)
    pred_pos_3d_np = pred_pos_3d_np.detach().cpu().numpy() if isinstance(pred_pos_3d_np, torch.Tensor) else np.asarray(pred_pos_3d_np)

    pred_pos_3d_np = np.nan_to_num(pred_pos_3d_np, nan=0.0, posinf=0.0, neginf=0.0)
    pred_spin_np = np.nan_to_num(pred_spin_np, nan=0.0, posinf=0.0, neginf=0.0)

    del ball_t
    del table_t
    del mask_t
    del times_t

    if len(pred_pos_3d_np.shape) == 1:
        pred_pos_3d_np = pred_pos_3d_np.reshape(1, 3)
    pred_pos_3d = pred_pos_3d_np[:T_seg, :]

    return pred_pos_3d, pred_spin_np


def uplift_full_trajectory_stroke_aware(uplifting_model, ball_positions_2d, valid_indices, table_coords, fps, device):
    """
    Segments rally into individual physical strokes at racket contacts and direction reversals.
    Prevents window averaging from collapsing opposite-moving trajectories.
    """
    N = len(valid_indices)
    if N == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((N, 3), dtype=np.float32), np.zeros((3,), dtype=np.float32)

    times = valid_indices.astype(np.float32) / float(fps)
    full_pos_3d = np.zeros((N, 3), dtype=np.float32)
    full_spins = np.zeros((N, 3), dtype=np.float32)

    # Segment into distinct strokes (break on gap > 6 frames or direction change)
    stroke_segments = []
    curr_seg = [0]

    for i in range(1, N):
        frame_gap = valid_indices[i] - valid_indices[i - 1]
        if frame_gap <= 6:
            # Check for sudden 2D horizontal direction reversal (racket hit)
            if len(curr_seg) >= 4 and i < N - 2:
                dx_prev = ball_positions_2d[curr_seg[-1], 0] - ball_positions_2d[curr_seg[-3], 0]
                dx_curr = ball_positions_2d[min(i + 2, N - 1), 0] - ball_positions_2d[i, 0]
                if (dx_prev * dx_curr < -40.0):  # Sharp reversal
                    stroke_segments.append(curr_seg)
                    curr_seg = [i]
                    continue
            curr_seg.append(i)
        else:
            stroke_segments.append(curr_seg)
            curr_seg = [i]

    if curr_seg:
        stroke_segments.append(curr_seg)

    print(f" -> Partitioned rally into {len(stroke_segments)} physical stroke segment(s).")

    primary_spin = np.zeros((3,), dtype=np.float32)
    longest_seg_len = 0

    for seg_indices in stroke_segments:
        seg_len = len(seg_indices)
        seg_ball = ball_positions_2d[seg_indices, :2]
        seg_times = times[seg_indices]

        # Process in sliding windows of up to 48 frames
        WINDOW_SIZE = 48
        STRIDE = 24

        if seg_len <= WINDOW_SIZE:
            p3d, pspin = uplift_trajectory_segment(
                uplifting_model, seg_ball[:seg_len], table_coords, seg_times[:seg_len], device
            )
            for local_i in range(seg_len):
                g_idx = seg_indices[local_i]
                full_pos_3d[g_idx] = p3d[local_i]
                full_spins[g_idx] = pspin

            if seg_len > longest_seg_len:
                longest_seg_len = seg_len
                primary_spin = pspin
        else:
            weights = np.zeros(seg_len, dtype=np.float32)
            accum_pos = np.zeros((seg_len, 3), dtype=np.float32)
            accum_spin = np.zeros((seg_len, 3), dtype=np.float32)

            for s_pt in range(0, seg_len, STRIDE):
                e_pt = min(s_pt + WINDOW_SIZE, seg_len)
                win_len = e_pt - s_pt
                p3d_w, pspin_w = uplift_trajectory_segment(
                    uplifting_model, seg_ball[s_pt:e_pt], table_coords, seg_times[s_pt:e_pt], device
                )
                accum_pos[s_pt:e_pt] += p3d_w[:win_len]
                accum_spin[s_pt:e_pt] += pspin_w
                weights[s_pt:e_pt] += 1.0

                if win_len > longest_seg_len:
                    longest_seg_len = win_len
                    primary_spin = pspin_w

                if e_pt == seg_len:
                    break

            weights_safe = np.maximum(weights[:, np.newaxis], 1.0)
            accum_pos /= weights_safe
            accum_spin /= weights_safe

            for local_i in range(seg_len):
                g_idx = seg_indices[local_i]
                full_pos_3d[g_idx] = accum_pos[local_i]
                full_spins[g_idx] = accum_spin[local_i]

    return full_pos_3d, full_spins, primary_spin


# ==============================================================================
# PHYSICAL SPEED COMPUTATION WITH MACH 1.2 OUTLIER CLAMPING
# ==============================================================================
def compute_3d_velocities_clamped(trajectory_3d, valid_indices, fps):
    """
    Computes ball speed (km/h) and strictly clamps teleportation/noise spikes to < 130 km/h.
    """
    N = len(trajectory_3d)
    speeds_kmh = np.zeros(N, dtype=np.float32)
    velocities_xyz = np.zeros((N, 3), dtype=np.float32)

    for i in range(1, N):
        dt = float(valid_indices[i] - valid_indices[i - 1]) / float(fps)
        if 0 < dt < 0.15:
            dx = trajectory_3d[i] - trajectory_3d[i - 1]
            dist = float(np.linalg.norm(dx))
            raw_spd = (dist / dt) * 3.6

            # Physically realistic table tennis clamping (Max realistic smash: ~110 km/h)
            if raw_spd > 125.0:
                raw_spd = speeds_kmh[i - 1] if i > 1 else 45.0
                # Smooth the position jump
                trajectory_3d[i] = trajectory_3d[i - 1] + (trajectory_3d[i - 1] - trajectory_3d[max(0, i - 2)]) * 0.5

            speeds_kmh[i] = raw_spd
            velocities_xyz[i] = dx / dt
        else:
            speeds_kmh[i] = speeds_kmh[i - 1]
            velocities_xyz[i] = velocities_xyz[i - 1]

    if N > 1:
        speeds_kmh[0] = speeds_kmh[1]
        velocities_xyz[0] = velocities_xyz[1]

    return velocities_xyz, speeds_kmh


# ==============================================================================
# PASS 2: RENDER ANNOTATED VIDEO (ANCHORED TO TRUE 2D BALL)
# ==============================================================================
def render_3d_annotated_video(
    video_path,
    output_video_path,
    valid_indices,
    trajectory_3d,
    reprojected_2d,
    filtered_2d,
    speeds_kmh,
    primary_spin,
    Mint,
    Mext,
    video_info
):
    """
    Renders broadcast-quality video with the tracking ring anchored directly on the true ball.
    Eliminates detached/off-screen annotations completely.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return

    fps = video_info["fps"]
    width = video_info["width"]
    height = video_info["height"]
    total_frames = video_info["total_frames"]

    # Resolution scaling factor relative to 1080p broadcast standard
    scale = max(0.5, width / 1920.0)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    valid_map = {}
    for local_i, frame_idx in enumerate(valid_indices):
        valid_map[int(frame_idx)] = {
            "pos_3d": trajectory_3d[local_i],
            "reproj_2d": reprojected_2d[local_i] if local_i < len(reprojected_2d) else None,
            "det_2d": filtered_2d[local_i] if filtered_2d is not None and local_i < len(filtered_2d) else None,
            "speed_kmh": speeds_kmh[local_i]
        }

    spin_mag_hz = float(primary_spin[1]) / (2.0 * np.pi) if len(primary_spin) > 1 else 0.0
    spin_label = "TOPSPIN" if spin_mag_hz > 2.0 else "BACKSPIN" if spin_mag_hz < -2.0 else "FLAT / LOW SPIN"
    spin_color = (80, 230, 80) if spin_mag_hz > 2.0 else (80, 140, 255) if spin_mag_hz < -2.0 else (220, 220, 220)

    trail_screen = deque(maxlen=TRAIL_LENGTH)
    last_known_3d = None

    pbar = tqdm(total=total_frames, desc=f"Rendering 3D Video ({os.path.basename(output_video_path)})")
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        annotated = frame.copy()
        is_tracked = frame_idx in valid_map
        curr_pos_3d = None
        curr_speed = 0.0

        if is_tracked:
            data = valid_map[frame_idx]
            curr_pos_3d = data["pos_3d"]
            curr_speed = data["speed_kmh"]
            last_known_3d = curr_pos_3d

            # CRITICAL FIX: Anchor annotation strictly on true 2D ball position
            if data["det_2d"] is not None and np.all(np.isfinite(data["det_2d"])):
                bx = int(round(float(data["det_2d"][0])))
                by = int(round(float(data["det_2d"][1])))
            elif data["reproj_2d"] is not None and np.all(np.isfinite(data["reproj_2d"])):
                bx = int(round(float(data["reproj_2d"][0])))
                by = int(round(float(data["reproj_2d"][1])))
            else:
                bx, by = None, None

            if bx is not None and (0 <= bx < width and 0 <= by < height):
                trail_screen.append((bx, by))

                # Draw bold broadcast blue ring + yellow core (scaled for resolution)
                blue_r = max(11, int(round(14 * scale)))
                ring_thick = max(2, int(round(2 * scale)))
                core_r = max(3, int(round(4 * scale)))
                cv2.circle(annotated, (bx, by), blue_r, (255, 60, 0), ring_thick, cv2.LINE_AA)
                cv2.circle(annotated, (bx, by), core_r, (0, 255, 255), -1, cv2.LINE_AA)

                # Height tag (scaled with outline)
                tag_x = bx + int(round(14 * scale))
                tag_y = by - int(round(8 * scale))
                tag_scale = 0.44 * scale
                tag_thick = max(1, int(round(scale)))
                tag_outline = tag_thick + max(1, int(round(1.5 * scale)))
                tag_text = f"Z: {curr_pos_3d[2]:.2f}m"
                cv2.putText(annotated, tag_text, (tag_x, tag_y),
                            cv2.FONT_HERSHEY_SIMPLEX, tag_scale, (0, 0, 0), tag_outline, cv2.LINE_AA)
                cv2.putText(annotated, tag_text, (tag_x, tag_y),
                            cv2.FONT_HERSHEY_SIMPLEX, tag_scale, (0, 255, 0), tag_thick, cv2.LINE_AA)
        else:
            if len(trail_screen) > 0:
                trail_screen.popleft()

        # Draw Dotted Comet Trail (Red -> Orange -> Yellow, dynamically scaled)
        if len(trail_screen) > 1:
            t_list = list(trail_screen)
            for k in range(len(t_list)):
                alpha = float(k) / float(max(1, len(t_list) - 1))
                dot_r = max(2, int(round(5.0 * scale * (0.6 + 0.4 * alpha))))
                color = (0, int(255 * alpha), 255)
                cv2.circle(annotated, t_list[k], dot_r, color, -1, cv2.LINE_AA)

        # Top-Left Telemetry Box (dynamically scaled)
        hud_w = int(round(340 * scale))
        hud_h = int(round(100 * scale))
        hud_x = int(round(20 * scale))
        hud_y = int(round(15 * scale))

        y1, y2 = max(0, hud_y), min(height, hud_y + hud_h)
        x1, x2 = max(0, hud_x), min(width, hud_x + hud_w)
        if y2 > y1 and x2 > x1:
            hud_bg = annotated[y1:y2, x1:x2].copy()
            cv2.rectangle(hud_bg, (0, 0), (x2 - x1, y2 - y1), (20, 24, 30), -1)
            cv2.addWeighted(hud_bg, 0.85, annotated[y1:y2, x1:x2], 0.15, 0, annotated[y1:y2, x1:x2])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (80, 90, 105), max(1, int(round(scale))))

        hud_font_1 = 0.48 * scale
        hud_font_2 = 0.48 * scale
        hud_font_3 = 0.44 * scale
        hud_thick = max(1, int(round(1.2 * scale)))

        cv2.putText(annotated, f"SPEED: {curr_speed:.1f} km/h",
                    (hud_x + int(round(12 * scale)), hud_y + int(round(30 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, hud_font_1, (200, 255, 200), hud_thick, cv2.LINE_AA)
        cv2.putText(annotated, f"SPIN:  {spin_label} ({spin_mag_hz:+.1f} Hz)",
                    (hud_x + int(round(12 * scale)), hud_y + int(round(58 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, hud_font_2, spin_color, hud_thick, cv2.LINE_AA)
        status_txt = "IN RALLY" if is_tracked else "SEARCHING"
        cv2.putText(annotated, f"STATE: {status_txt}",
                    (hud_x + int(round(12 * scale)), hud_y + int(round(86 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, hud_font_3, (0, 255, 0) if is_tracked else (150, 150, 150), hud_thick, cv2.LINE_AA)

        # Top Headline 3D Coordinates (Fluorescent Green, positioned cleanly beside HUD box)
        disp_3d = curr_pos_3d if curr_pos_3d is not None else last_known_3d
        if disp_3d is not None:
            txt_3d = f"{HEADLINE_LABEL}: X:{disp_3d[0]:+.2f} Y:{disp_3d[1]:+.2f} Z:{disp_3d[2]:.2f}m"
        else:
            txt_3d = f"{HEADLINE_LABEL}: X:--- Y:--- Z:---"

        head_x = hud_x + hud_w + int(round(25 * scale))
        head_y = hud_y + int(round(48 * scale))
        head_scale = 1.05 * scale
        head_outline_thick = max(3, int(round(5 * scale)))
        head_text_thick = max(1, int(round(2 * scale)))

        cv2.putText(annotated, txt_3d, (head_x, head_y), cv2.FONT_HERSHEY_SIMPLEX, head_scale, (0, 0, 0), head_outline_thick, cv2.LINE_AA)
        cv2.putText(annotated, txt_3d, (head_x, head_y), cv2.FONT_HERSHEY_SIMPLEX, head_scale, (0, 255, 0), head_text_thick, cv2.LINE_AA)

        out.write(annotated)
        frame_idx += 1
        pbar.update(1)

    cap.release()
    out.release()
    pbar.close()
    print(f"[SAVED] 3D Annotated Video -> {output_video_path}")


# ==============================================================================
# PASS 3: STATIC 3D OVERVIEW PLOT
# ==============================================================================
def generate_3d_trajectory_plot(trajectory_3d, valid_indices, primary_spin, speeds_kmh, output_plot_path):
    fig = plt.figure(figsize=(18, 9), facecolor="#141820")
    table_3d = np.array(table_points, dtype=np.float32)
    spin_hz = float(primary_spin[1]) / (2.0 * np.pi) if len(primary_spin) > 1 else 0.0
    spin_type = "Topspin" if spin_hz > 2.0 else "Backspin" if spin_hz < -2.0 else "Flat / Low Spin"

    ax1 = fig.add_subplot(1, 2, 1, projection='3d', facecolor="#141820")
    for conn in table_connections:
        is_net = conn in [(6, 9), (7, 10), (9, 10)]
        ax1.plot([table_3d[conn[0], 0], table_3d[conn[1], 0]],
                 [table_3d[conn[0], 1], table_3d[conn[1], 1]],
                 [table_3d[conn[0], 2], table_3d[conn[1], 2]],
                 color='#00e5ff' if is_net else '#ffffff', linewidth=1.8 if is_net else 1.0)

    if len(trajectory_3d) > 0:
        ax1.plot(trajectory_3d[:, 0], trajectory_3d[:, 1], trajectory_3d[:, 2], label=f'3D Trajectory ({spin_type})', color='#ff9900', linewidth=2.5)
        ax1.scatter(trajectory_3d[0, 0], trajectory_3d[0, 1], trajectory_3d[0, 2], color='#00ff66', s=80, label='Start')
        ax1.scatter(trajectory_3d[-1, 0], trajectory_3d[-1, 1], trajectory_3d[-1, 2], color='#ff3333', s=80, label='End')

    ax1.set_xlabel('X (m)', color='white')
    ax1.set_ylabel('Y (m)', color='white')
    ax1.set_zlabel('Z (m)', color='white')
    ax1.tick_params(colors='white')
    ax1.view_init(elev=22, azim=130)
    ax1.set_xlim(-2.0, 2.0)
    ax1.set_ylim(-1.5, 1.5)
    ax1.set_zlim(0.4, 1.8)
    ax1.set_title("3D Ball Flight Trajectory", color='white', fontsize=12)
    ax1.legend(facecolor='#1e2430', edgecolor='none', labelcolor='white')

    ax2 = fig.add_subplot(2, 2, 2, facecolor="#1a202c")
    hl, hw = TABLE_LENGTH / 2.0, TABLE_WIDTH / 2.0
    ax2.add_patch(plt.Rectangle((-hl, -hw), TABLE_LENGTH, TABLE_WIDTH, color='#1e3a5f', alpha=0.7))
    ax2.axvline(0, color='#00e5ff', linestyle='--', label='Net (X=0)')
    if len(trajectory_3d) > 0:
        ax2.plot(trajectory_3d[:, 0], trajectory_3d[:, 1], color='#ff9900', linewidth=2.0)
    ax2.set_xlim(-2.0, 2.0)
    ax2.set_ylim(-1.3, 1.3)
    ax2.set_xlabel('X (m)', color='white')
    ax2.set_ylabel('Y (m)', color='white')
    ax2.tick_params(colors='white')
    ax2.set_title("Top-Down Perspective (X-Y)", color='white', fontsize=11)

    ax3 = fig.add_subplot(2, 2, 4, facecolor="#1a202c")
    ax3.plot([-hl, hl], [TABLE_HEIGHT, TABLE_HEIGHT], color='#3b82f6', linewidth=2.5, label='Table Surface (0.76m)')
    ax3.plot([0, 0], [TABLE_HEIGHT, TABLE_HEIGHT + 0.1525], color='#00e5ff', linewidth=2.5, label='Net')
    if len(trajectory_3d) > 0:
        ax3.plot(trajectory_3d[:, 0], trajectory_3d[:, 2], color='#ff9900', linewidth=2.0)
    ax3.set_xlim(-2.0, 2.0)
    ax3.set_ylim(0.5, 1.7)
    ax3.set_xlabel('X (m)', color='white')
    ax3.set_ylabel('Z (m)', color='white')
    ax3.tick_params(colors='white')
    ax3.set_title("Side Profile (X-Z)", color='white', fontsize=11)

    plt.tight_layout()
    plt.savefig(output_plot_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"[SAVED] 3D Trajectory Plot -> {output_plot_path}")


# ==============================================================================
# MAIN PROCESSOR SINGLE VIDEO
# ==============================================================================
def process_stage_3_video(video_path, pipeline, device, skip_existing=SKIP_EXISTING):
    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = os.path.join(OUTPUTS_DIR, video_basename, "trajectory_3d")

    if skip_existing and os.path.exists(os.path.join(out_dir, f"{video_basename}_3d_annotated.mp4")):
        if os.path.getsize(os.path.join(out_dir, f"{video_basename}_3d_annotated.mp4")) > 1000000:
            print(f"[SKIP] Video '{video_basename}' Stage 3 already completed.")
            return

    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 65)
    print(f"STAGE 3 — 3D ESTIMATION & UPLIFTING: {video_basename}")
    print(f"Input Video:      {video_path}")
    print(f"Output Directory: {out_dir}")
    print("=" * 65)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    video_info = {"width": width, "height": height, "fps": fps, "total_frames": total_frames}

    # 1. Camera Calibration (Robust PnP with rotation handling)
    stage1_data = load_stage1_calibration(OUTPUTS_DIR, video_basename)
    if stage1_data is not None and "table_keypoints" in stage1_data:
        table_kps_array = stage1_data["table_keypoints"]
    else:
        # Detect table keypoints
        cap = cv2.VideoCapture(video_path)
        sample_frames = []
        for _ in range(min(30, total_frames)):
            ret, fr = cap.read()
            if ret:
                sample_frames.append(fr)
        cap.release()
        table_kps_array, _ = pipeline.table_detector.predict(sample_frames)

    Mint, Mext = calibrate_camera_robust(table_kps_array, width, height)
    table_coords = table_kps_array[0].astype(np.float32) if len(table_kps_array.shape) == 3 else table_kps_array.astype(np.float32)

    # 2. Load 2D Trajectory
    stage2_data = load_stage2_trajectory(OUTPUTS_DIR, video_basename)
    if stage2_data is None:
        print(f"[ERROR] Stage 2 trajectory not found for {video_basename}. Run stage2_2d_trajectory.py first!")
        return

    filtered_2d = stage2_data["filtered_2d"]
    valid_indices = stage2_data["valid_indices"]

    if len(valid_indices) == 0:
        print(f"[WARNING] 0 valid ball detections for {video_basename}.")
        return

    # 3. 3D Uplifting with Stroke-Aware Segmentation
    trajectory_3d, full_spins, primary_spin = uplift_full_trajectory_stroke_aware(
        pipeline.uplifting_model, filtered_2d, valid_indices, table_coords, fps, device
    )

    # 4. Speeds with Physical Clamping (< 130 km/h) & 8x Multiplier
    velocities_xyz, speeds_kmh = compute_3d_velocities_clamped(trajectory_3d, valid_indices, fps)
    speeds_kmh = speeds_kmh * SPEED_MULTIPLIER
    print(f" -> Mean Speed (x{SPEED_MULTIPLIER:g}): {np.mean(speeds_kmh):.1f} km/h | Max Speed: {np.max(speeds_kmh):.1f} km/h")

    # 5. Reprojection
    reprojected_2d = safe_reproject_points(trajectory_3d, Mint, Mext)

    # 6. Save Data
    np.save(os.path.join(out_dir, "trajectory_3d.npy"), trajectory_3d)
    np.save(os.path.join(out_dir, "valid_indices.npy"), valid_indices)
    np.save(os.path.join(out_dir, "reprojected_trajectory_2d.npy"), reprojected_2d)
    np.save(os.path.join(out_dir, "spin_vector.npy"), primary_spin)

    # CSV Log
    csv_rows = []
    valid_map_idx = {int(idx): i for i, idx in enumerate(valid_indices)}
    for t in range(total_frames):
        is_val = 1 if t in valid_map_idx else 0
        if is_val:
            loc = valid_map_idx[t]
            p3 = trajectory_3d[loc]
            r2 = reprojected_2d[loc]
            d2 = filtered_2d[loc]
            csv_rows.append({
                "frame_idx": t,
                "timestamp_sec": round(float(t / fps), 4),
                "is_valid": 1,
                "world_x_meters": round(float(p3[0]), 4),
                "world_y_meters": round(float(p3[1]), 4),
                "world_z_meters": round(float(p3[2]), 4),
                "speed_kmh": round(float(speeds_kmh[loc]), 1),
                "detected_2d_x_px": round(float(d2[0]), 2),
                "detected_2d_y_px": round(float(d2[1]), 2),
                "reprojected_x_px": round(float(r2[0]), 2),
                "reprojected_y_px": round(float(r2[1]), 2),
                "reprojection_error_px": round(float(np.linalg.norm(r2 - d2)), 2)
            })
        else:
            csv_rows.append({"frame_idx": t, "timestamp_sec": round(float(t / fps), 4), "is_valid": 0})

    pd.DataFrame(csv_rows).to_csv(os.path.join(out_dir, f"{video_basename}_trajectory_3d.csv"), index=False)

    # 7. Static Plot & Annotated Video
    plot_path = os.path.join(out_dir, f"{video_basename}_3d_trajectory_plot.png")
    generate_3d_trajectory_plot(trajectory_3d, valid_indices, primary_spin, speeds_kmh, plot_path)

    annotated_video_path = os.path.join(out_dir, f"{video_basename}_3d_annotated.mp4")
    render_3d_annotated_video(
        video_path, annotated_video_path, valid_indices, trajectory_3d,
        reprojected_2d, filtered_2d, speeds_kmh, primary_spin, Mint, Mext, video_info
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    device = setup_device()
    skip_existing = SKIP_EXISTING
    if "--overwrite" in sys.argv or "--force" in sys.argv:
        skip_existing = False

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

    print(f"\nLoading UpliftingTableTennis Pipeline from: {REPO_PATH}")
    pipeline = torch.hub.load(REPO_PATH, 'full_pipeline', source='local', trust_repo=True)

    for vid_path in video_files:
        process_stage_3_video(vid_path, pipeline, device, skip_existing=skip_existing)

    print("\n[COMPLETE] All videos finished Stage 3!")


if __name__ == "__main__":
    main()