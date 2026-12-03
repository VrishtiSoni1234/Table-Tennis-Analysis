import os
import sys
import glob
import cv2
import torch
import numpy as np
from tqdm import tqdm

# --- ADD OPTIMIZATION FLAGS HERE ---
cv2.setNumThreads(0)
torch.backends.cudnn.benchmark = True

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
        print("=" * 65)
    else:
        device = torch.device("cpu")
        print("=" * 65)
        print("[WARNING] CUDA NOT DETECTED - Running on CPU.")
        print("If you have an NVIDIA GPU, install PyTorch with CUDA:")
        print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        print("=" * 65)
    return device


# ==============================================================================
# CONFIGURATION
# ==============================================================================
REPO_PATH = r"C:\Users\vrish\Downloads\Table Tennis\TableTennis(td-2d-3d)"
VIDEOS_DIR = os.path.join(REPO_PATH, "videos")        # Directory containing your input videos
OUTPUTS_DIR = os.path.join(REPO_PATH, "outputs")      # Directory where outputs will be saved

# Skip video if Stage 1 outputs already exist
SKIP_EXISTING = True

# Streaming & Batching parameters
# Processes the full video in chunks to guarantee zero RAM overflow
CHUNK_SIZE = 120   # Number of frames loaded into RAM per chunk
BATCH_SIZE = 16     # Number of frames sent to GPU simultaneously


# ==============================================================================
# KEYPOINT ANNOTATION DRAWING (POINTS ONLY)
# ==============================================================================
def draw_table_points(frame, kps):
    """
    Draws table keypoints as circles and text numbers ONLY (no lines),
    matching the UpliftingTableTennis repository style.
    Dynamically scales circle radius and font size to look sharp on both 1080p and 4K.
    
    kps: (13, 3) -> [x, y, visibility/confidence]
    """
    annotated = frame.copy()
    
    if kps is None or len(kps) == 0:
        return annotated

    frame_h, frame_w = frame.shape[:2]
    scale_factor = max(1.0, frame_w / 1920.0)
    dot_radius = max(6, int(round(7 * scale_factor)))
    font_scale = max(0.5, 0.65 * scale_factor)
    font_thickness = max(1, int(round(2 * scale_factor)))

    for pt_idx, pt in enumerate(kps):
        x, y = int(round(pt[0])), int(round(pt[1]))
        # Draw only valid detected keypoints inside image boundaries
        if 0 < x < frame_w and 0 < y < frame_h:
            # Table keypoint dot (Red circle)
            cv2.circle(annotated, (x, y), dot_radius, (0, 0, 255), -1)
            # Keypoint index label
            cv2.putText(
                annotated,
                str(pt_idx),
                (x + int(6 * scale_factor), y - int(6 * scale_factor)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                font_thickness,
                cv2.LINE_AA
            )

    return annotated


# ==============================================================================
# VALIDATION HELPER FOR CAMERA CALIBRATION
# ==============================================================================
def count_valid_keypoints(kps, width, height):
    """Counts keypoints that fall inside the valid frame area."""
    if kps is None:
        return 0
    pts = kps[:, :2]
    valid = pts[(pts[:, 0] > 0) & (pts[:, 0] < width) & (pts[:, 1] > 0) & (pts[:, 1] < height)]
    return len(valid)


# ==============================================================================
# HELPER: CHECK IF VIDEO IS ALREADY PROCESSED
# ==============================================================================
def is_already_processed(video_path):
    """
    Checks if Stage 1 processing has already been completed for the video.
    Returns True if the key calibration files (table_keypoints.npy, Mint.npy, Mext.npy)
    exist and are valid non-empty files.
    """
    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    calib_out_dir = os.path.join(OUTPUTS_DIR, video_basename, "calib")

    mint_path = os.path.join(calib_out_dir, "Mint.npy")
    mext_path = os.path.join(calib_out_dir, "Mext.npy")
    kps_path = os.path.join(calib_out_dir, "table_keypoints.npy")
    annotated_video_path = os.path.join(calib_out_dir, f"{video_basename}_court_annotated.mp4")

    # Primary check: calibration matrices and keypoints array
    if (os.path.exists(mint_path) and os.path.exists(mext_path) and
        os.path.exists(kps_path) and os.path.getsize(kps_path) > 0):
        return True

    # Secondary check: court annotated video along with keypoints
    if (os.path.exists(annotated_video_path) and os.path.getsize(annotated_video_path) > 0 and
        os.path.exists(kps_path) and os.path.getsize(kps_path) > 0):
        return True

    return False


# ==============================================================================
# MAIN STAGE 1 PROCESSING FUNCTION (WHOLE VIDEO, NO TRIMMING)
# ==============================================================================
def process_stage_1_full_video(video_path, table_model, pipeline, device, skip_existing=SKIP_EXISTING):
    """
    Executes Stage 1 for the entire video without trimming:
      1. Streams the full video chunk-by-chunk on GPU (safe for videos of any length).
      2. Detects the 13 table keypoints for every frame.
      3. Automatically scales keypoints from model 1080p space to native video resolution.
      4. Annotates points only (dots + labels) onto every frame.
      5. Saves the full-length court annotated video.
      6. Calibrates camera and saves Mint.npy, Mext.npy, and table_keypoints.npy.
    """
    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    calib_out_dir = os.path.join(OUTPUTS_DIR, video_basename, "calib")

    # Skip if outputs already exist
    if skip_existing and is_already_processed(video_path):
        print("\n" + "=" * 65)
        print(f"[SKIP] Video '{video_basename}' is already processed in: {calib_out_dir}")
        print("Skipping to next video.")
        print("=" * 65)
        return

    os.makedirs(calib_out_dir, exist_ok=True)

    # Output file paths
    mint_path = os.path.join(calib_out_dir, "Mint.npy")
    mext_path = os.path.join(calib_out_dir, "Mext.npy")
    kps_path = os.path.join(calib_out_dir, "table_keypoints.npy")
    annotated_video_path = os.path.join(calib_out_dir, f"{video_basename}_court_annotated.mp4")

    print("\n" + "=" * 65)
    print(f"PROCESSING FULL VIDEO: {video_basename}")
    print(f"Output Directory: {calib_out_dir}")
    print("=" * 65)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video Stats: {width}x{height} @ {fps:.2f} FPS | Total Frames: {total_frames}")

    # Resolution scaling factor relative to 1080p model coordinate space
    scale_x = width / 1920.0
    scale_y = height / 1080.0
    if scale_x != 1.0 or scale_y != 1.0:
        print(f"[RESOLUTION ADAPTATION] Non-1080p input ({width}x{height}). Applying scale factor: ({scale_x:.2f}x, {scale_y:.2f}x)")

    # Video Writer for full annotated output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_annotated = cv2.VideoWriter(annotated_video_path, fourcc, fps, (width, height))

    all_kps_list = []
    best_calib_kps_1080 = None
    max_valid_points = 0

    pbar = tqdm(total=total_frames, desc=f"Processing & Annotating ({video_basename})")

    # Stream chunks through GPU and write annotated frames on the fly
    while cap.isOpened():
        chunk = []
        for _ in range(CHUNK_SIZE):
            ret, frame = cap.read()
            if not ret:
                break
            chunk.append(frame)

        if not chunk:
            break

        # Mini-batch GPU inference on the chunk
        chunk_kps = []
        for i in range(0, len(chunk), BATCH_SIZE):
            batch = chunk[i:i + BATCH_SIZE]
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                batch_kps, _ = table_model.predict(batch)

            # table_model.predict returns keypoints normalized to 1920x1080 coordinate space.
            # Scale keypoints to native video dimensions (e.g. 3840x2160 for 4K).
            scaled_batch_kps = batch_kps.copy()
            if scale_x != 1.0 or scale_y != 1.0:
                scaled_batch_kps[:, :, 0] *= scale_x
                scaled_batch_kps[:, :, 1] *= scale_y

            for kps_1080, kps_native in zip(batch_kps, scaled_batch_kps):
                chunk_kps.append(kps_native)
                all_kps_list.append(kps_native)

                # Keep track of the most complete court frame for camera calibration
                val_pts = count_valid_keypoints(kps_native, width, height)
                if val_pts > max_valid_points:
                    max_valid_points = val_pts
                    best_calib_kps_1080 = kps_1080.copy()

        # Annotate every frame (points only) and write to video
        for frame, kps in zip(chunk, chunk_kps):
            annotated_frame = draw_table_points(frame, kps)
            out_annotated.write(annotated_frame)

        pbar.update(len(chunk))

        # Free memory
        del chunk
        del chunk_kps
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cap.release()
    out_annotated.release()
    pbar.close()

    # Convert all frame keypoints to numpy array: shape (total_frames, 13, 3) in native pixel coordinates
    table_keypoints_full = np.array(all_kps_list, dtype=np.float32)
    np.save(kps_path, table_keypoints_full)
    print(f"\n[SAVED] Table Keypoints Array {table_keypoints_full.shape} -> {kps_path}")

    # --------------------------------------------------------------------------
    # CAMERA CALIBRATION (Mint & Mext)
    # --------------------------------------------------------------------------
    print("Computing camera calibration matrices (Mint & Mext)...")
    if best_calib_kps_1080 is not None and max_valid_points >= 4:
        try:
            # Calibrate using 1080p reference keypoints
            Mint, Mext = pipeline.calibrate_camera(best_calib_kps_1080)

            # Scale intrinsic matrix Mint to native video resolution if video is not 1080p
            if scale_x != 1.0 or scale_y != 1.0:
                Mint[0, 0] *= scale_x  # focal length fx
                Mint[1, 1] *= scale_y  # focal length fy
                Mint[0, 2] *= scale_x  # principal point cx
                Mint[1, 2] *= scale_y  # principal point cy

            np.save(mint_path, Mint)
            np.save(mext_path, Mext)
            print("Camera calibration successful!")
            print("Intrinsic Matrix (Mint):\n", Mint)
            print("Extrinsic Matrix (Mext):\n", Mext)
        except Exception as e:
            print(f"[!] Calibration exception: {e}. Generating fallback matrices.")
            Mint = np.array([[width, 0, width / 2.0], [0, width, height / 2.0], [0, 0, 1]], dtype=np.float32)
            Mext = np.eye(3, 4, dtype=np.float32)
            np.save(mint_path, Mint)
            np.save(mext_path, Mext)
    else:
        print("[!] Not enough table keypoints detected for camera calibration. Using fallback matrices.")
        Mint = np.array([[width, 0, width / 2.0], [0, width, height / 2.0], [0, 0, 1]], dtype=np.float32)
        Mext = np.eye(3, 4, dtype=np.float32)
        np.save(mint_path, Mint)
        np.save(mext_path, Mext)

    print(f"\n[COMPLETE] Finished processing full video for {video_basename}:")
    print(f"  -> Full Annotated Video:  {annotated_video_path}")
    print(f"  -> Table Keypoints:       {kps_path}")
    print(f"  -> Intrinsic Matrix Mint: {mint_path}")
    print(f"  -> Extrinsic Matrix Mext: {mext_path}")


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
def main():
    device = setup_device()

    skip_existing = SKIP_EXISTING
    if "--overwrite" in sys.argv or "--force" in sys.argv:
        skip_existing = False
        print("[INFO] Overwrite flag detected: will re-process specified videos.")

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
        print("Please verify the VIDEOS_DIR path in configuration.")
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

    print(f"Found {len(video_files)} video(s) to process.")

    # Filter out already processed videos if skip_existing is enabled
    if skip_existing:
        pending_videos = []
        skipped_videos = []
        for vid_path in video_files:
            video_basename = os.path.splitext(os.path.basename(vid_path))[0]
            if is_already_processed(vid_path):
                skipped_videos.append(video_basename)
            else:
                pending_videos.append(vid_path)

        if skipped_videos:
            print("\n" + "-" * 65)
            print(f"[SKIP] The following {len(skipped_videos)} video(s) already have output files and will be skipped:")
            for name in skipped_videos:
                print(f"  -> [SKIPPED] {name}")
            print("-" * 65)

        if not pending_videos:
            print("\n" + "=" * 65)
            print("[COMPLETED] All videos have already been processed! Nothing to do.")
            print("To force re-processing, delete output files or run with --overwrite.")
            print("=" * 65)
            return

        print(f"\nProceeding to process {len(pending_videos)} of {len(video_files)} video(s).")
    else:
        pending_videos = video_files

    # Load UpliftingTableTennis models
    print("\nLoading Table Detection and Pipeline Models locally...")
    table_model = torch.hub.load(
        REPO_PATH,
        'table_detection',
        model_name='segformerpp_b2',
        source='local',
        trust_repo=True
    )
    pipeline = torch.hub.load(
        REPO_PATH,
        'full_pipeline',
        source='local',
        trust_repo=True
    )

    # Explicitly ensure models are placed on GPU
    if torch.cuda.is_available():
        if hasattr(table_model, 'model') and hasattr(table_model.model, 'to'):
            table_model.model = table_model.model.to(device)
            table_model.device = device
        elif hasattr(table_model, 'to'):
            table_model = table_model.to(device)
        print("[OK] Models mapped to CUDA device.")

    # Process all pending video files
    for vid_path in pending_videos:
        process_stage_1_full_video(vid_path, table_model, pipeline, device, skip_existing=skip_existing)

    print("\n" + "=" * 65)
    print("STAGE 1 COMPLETED FOR ALL VIDEOS!")
    print("=" * 65)


if __name__ == "__main__":
    main()

