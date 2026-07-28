#!/usr/bin/env python3
"""Interactive, per-camera image collection for OAK four-camera calibration."""

import argparse
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Some OpenCV wheels bundle Qt without fonts. Point Qt at Ubuntu's system fonts
# before importing cv2 so the GUI does not repeatedly print QFontDatabase warnings.
if Path("/usr/share/fonts/truetype/dejavu").is_dir():
    os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")

import cv2
import depthai as dai
import numpy as np

from capture_4cam_sync import CAMERA_COUNT, timestamp_us, write_json_atomic

WINDOW_NAME = "OAK 4-Camera Calibration Collector"
SENSOR_FPS = 30.0
SENSOR_RESOLUTION = (1280, 800)
SENSOR_TYPE = dai.CameraSensorType.COLOR
OUTPUT_DIR = Path("calibration_images")
JPEG_QUALITY = 95
DEFAULT_PATTERN_COLS = 11
DEFAULT_PATTERN_ROWS = 8
MIN_BOARD_AREA_RATIO = 0.08
MAX_BOARD_AREA_RATIO = 0.72
MIN_BORDER_RATIO = 0.025
MIN_SHARPNESS = 70.0
QUALITY_ASSESSMENT_FPS = 5.0
FPS_SAMPLE_SECONDS = 1.0

CANVAS_WIDTH = 1100
CANVAS_HEIGHT = 810
TOP_BAR_HEIGHT = 78
BOTTOM_BAR_HEIGHT = 92
PREVIEW_MARGIN = 12

CAMERA_BUTTONS = [
    (20 + index * 155, 16, 140 + index * 155, 62) for index in range(CAMERA_COUNT)
]
SAVE_BUTTON = (
    CANVAS_WIDTH - 330,
    CANVAS_HEIGHT - 72,
    CANVAS_WIDTH - 175,
    CANVAS_HEIGHT - 18,
)
QUIT_BUTTON = (
    CANVAS_WIDTH - 160,
    CANVAS_HEIGHT - 72,
    CANVAS_WIDTH - 20,
    CANVAS_HEIGHT - 18,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Preview one of four OAK cameras and save calibration images by mouse."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"parent directory for capture sessions (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=SENSOR_FPS,
        help=f"sensor frame rate (default: {SENSOR_FPS:g})",
    )
    parser.add_argument(
        "--camera",
        type=int,
        choices=range(1, CAMERA_COUNT + 1),
        default=1,
        metavar="1-4",
        help="camera number to collect from; one camera is active per run (default: 1)",
    )
    parser.add_argument(
        "--format",
        choices=("jpg", "png"),
        default="jpg",
        help="saved image format (default: jpg)",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=JPEG_QUALITY,
        help=f"JPEG quality from 1 to 100 (default: {JPEG_QUALITY})",
    )
    parser.add_argument(
        "--pattern-cols",
        type=int,
        default=DEFAULT_PATTERN_COLS,
        help=(
            "number of INNER chessboard corners per row "
            f"(default: {DEFAULT_PATTERN_COLS})"
        ),
    )
    parser.add_argument(
        "--pattern-rows",
        type=int,
        default=DEFAULT_PATTERN_ROWS,
        help=(
            "number of INNER chessboard corners per column "
            f"(default: {DEFAULT_PATTERN_ROWS})"
        ),
    )
    parser.add_argument(
        "--assessment-fps",
        type=float,
        default=QUALITY_ASSESSMENT_FPS,
        help=(
            "chessboard quality checks per second; preview remains at sensor FPS "
            f"(default: {QUALITY_ASSESSMENT_FPS:g})"
        ),
    )
    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error("--fps must be greater than zero")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    if args.pattern_cols < 3 or args.pattern_rows < 3:
        parser.error("--pattern-cols and --pattern-rows must both be at least 3")
    if args.assessment_fps <= 0:
        parser.error("--assessment-fps must be greater than zero")
    return args


def point_in_rect(x, y, rect):
    left, top, right, bottom = rect
    return left <= x <= right and top <= y <= bottom


class UiState:
    def __init__(self, selected=0):
        self.selected = selected
        self.waiting_for_frame = True
        self.save_requested = False
        self.quit_requested = False

    def on_mouse(self, event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if point_in_rect(x, y, SAVE_BUTTON):
            self.save_requested = True
        elif point_in_rect(x, y, QUIT_BUTTON):
            self.quit_requested = True


def fit_image(image, width, height):
    """Letterbox an image without changing its aspect ratio."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    scale = min(width / image.shape[1], height / image.shape[0])
    resized_width = max(1, round(image.shape[1] * scale))
    resized_height = max(1, round(image.shape[0] * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=interpolation)
    result = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    result[y : y + resized_height, x : x + resized_width] = resized
    return result


def draw_button(canvas, rect, label, active=False, color=None):
    left, top, right, bottom = rect
    fill = color or ((58, 145, 72) if active else (62, 65, 72))
    cv2.rectangle(canvas, (left, top), (right, bottom), fill, cv2.FILLED)
    cv2.rectangle(canvas, (left, top), (right, bottom), (190, 190, 190), 1)
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    text_x = left + (right - left - text_size[0]) // 2
    text_y = top + (bottom - top + text_size[1]) // 2
    cv2.putText(
        canvas,
        label,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def assess_calibration_frame(image, pattern_size):
    """Assess whether a complete, clear, well-positioned chessboard is visible."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found:
        return {
            "good": False,
            "found": False,
            "message": (
                f"Chessboard not found ({pattern_size[0]}x{pattern_size[1]} "
                "inner corners)"
            ),
            "corners": None,
        }

    corners = cv2.cornerSubPix(
        gray,
        corners,
        (7, 7),
        (-1, -1),
        (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.01,
        ),
    )
    points = corners.reshape(-1, 2)
    height, width = gray.shape[:2]
    hull_area = cv2.contourArea(cv2.convexHull(points.astype(np.float32)))
    area_ratio = hull_area / float(width * height)
    border_ratio = float(
        min(
            points[:, 0].min() / width,
            (width - 1 - points[:, 0].max()) / width,
            points[:, 1].min() / height,
            (height - 1 - points[:, 1].max()) / height,
        )
    )
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    reasons = []
    if area_ratio < MIN_BOARD_AREA_RATIO:
        reasons.append("move board closer")
    elif area_ratio > MAX_BOARD_AREA_RATIO:
        reasons.append("move board farther away")
    if border_ratio < MIN_BORDER_RATIO:
        reasons.append("move board away from image edge")
    if sharpness < MIN_SHARPNESS:
        reasons.append("hold steady / improve focus")

    good = not reasons
    message = (
        "GOOD FOR CALIBRATION - SAVE NOW"
        if good
        else "Adjust: " + "; ".join(reasons)
    )
    return {
        "good": good,
        "found": True,
        "message": message,
        "corners": corners,
        "area_ratio": area_ratio,
        "border_ratio": border_ratio,
        "sharpness": sharpness,
    }


def make_view(
    frame,
    camera_names,
    state,
    saved_counts,
    status_text,
    assessment=None,
    pattern_size=None,
    preview_fps=None,
):
    canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), (30, 32, 36), dtype=np.uint8)
    for index, rect in enumerate(CAMERA_BUTTONS):
        socket_name = camera_names[index] if index < len(camera_names) else "waiting"
        draw_button(
            canvas,
            rect,
            f"CAM {index + 1}  ({socket_name})",
            active=index == state.selected,
        )

    preview_top = TOP_BAR_HEIGHT
    preview_height = CANVAS_HEIGHT - TOP_BAR_HEIGHT - BOTTOM_BAR_HEIGHT
    preview_width = CANVAS_WIDTH - PREVIEW_MARGIN * 2
    if frame is None:
        cv2.putText(
            canvas,
            "Waiting for camera frame...",
            (330, preview_top + preview_height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        display_frame = frame.copy()
        if assessment and assessment["found"] and pattern_size is not None:
            cv2.drawChessboardCorners(
                display_frame,
                pattern_size,
                assessment["corners"],
                True,
            )
        preview = fit_image(display_frame, preview_width, preview_height)
        canvas[
            preview_top : preview_top + preview_height,
            PREVIEW_MARGIN : PREVIEW_MARGIN + preview_width,
        ] = preview
        border_color = (
            (40, 210, 60)
            if assessment and assessment["good"]
            else (40, 170, 230)
        )
        cv2.rectangle(
            canvas,
            (PREVIEW_MARGIN, preview_top),
            (PREVIEW_MARGIN + preview_width - 1, preview_top + preview_height - 1),
            border_color,
            4 if assessment and assessment["good"] else 2,
        )

    selected_name = camera_names[state.selected] if camera_names else "?"
    count = saved_counts[state.selected]
    cv2.putText(
        canvas,
        f"CAM {state.selected + 1} / {selected_name}    saved: {count}",
        (20, CANVAS_HEIGHT - 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    guidance = assessment["message"] if assessment else status_text
    guidance_color = (
        (60, 255, 80) if assessment and assessment["good"] else (100, 220, 255)
    )
    cv2.putText(
        canvas,
        guidance,
        (20, CANVAS_HEIGHT - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        guidance_color,
        2 if assessment and assessment["good"] else 1,
        cv2.LINE_AA,
    )
    draw_button(canvas, SAVE_BUTTON, "SAVE", color=(45, 145, 205))
    draw_button(canvas, QUIT_BUTTON, "QUIT", color=(70, 70, 180))
    if preview_fps is not None:
        cv2.putText(
            canvas,
            f"Preview: {preview_fps:4.1f} FPS",
            (CANVAS_WIDTH - 205, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (80, 230, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def center_window():
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        root.destroy()
        cv2.moveWindow(
            WINDOW_NAME,
            max(0, (screen_width - CANVAS_WIDTH) // 2),
            max(0, (screen_height - CANVAS_HEIGHT) // 2),
        )
    except Exception:
        # A preview still works on systems where Tk or screen geometry is unavailable.
        pass


def save_snapshot(frame, destination, image_format, jpeg_quality):
    destination.parent.mkdir(parents=True, exist_ok=True)
    parameters = (
        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        if image_format == "jpg"
        else [cv2.IMWRITE_PNG_COMPRESSION, 3]
    )
    if not cv2.imwrite(str(destination), frame.getCvFrame(), parameters):
        raise RuntimeError(f"Failed to write image: {destination}")


def frame_key(frame):
    return frame.getSequenceNum() if frame is not None else None


def saved_counts_metadata(saved_counts):
    return {
        f"cam{index + 1}": count for index, count in enumerate(saved_counts)
    }


def create_session_metadata(args, started_at, device_id, camera_names):
    selected_index = args.camera - 1
    return {
        "started_at": started_at.isoformat(timespec="microseconds"),
        "status": "running",
        "device_id": device_id,
        "camera_mapping": {
            f"cam{index + 1}": name
            for index, name in enumerate(camera_names)
        },
        "sensor_fps": args.fps,
        "sensor_resolution": list(SENSOR_RESOLUTION),
        "transport_format": "auto_best_performance",
        "streaming_mode": "single_camera_per_run",
        "selected_camera": f"cam{args.camera}",
        "selected_socket": camera_names[selected_index],
        "image_format": args.format,
        "jpeg_quality": args.jpeg_quality if args.format == "jpg" else None,
        "chessboard_inner_corners": [args.pattern_cols, args.pattern_rows],
        "quality_thresholds": {
            "min_board_area_ratio": MIN_BOARD_AREA_RATIO,
            "max_board_area_ratio": MAX_BOARD_AREA_RATIO,
            "min_border_ratio": MIN_BORDER_RATIO,
            "min_sharpness": MIN_SHARPNESS,
        },
        "quality_assessment_fps": args.assessment_fps,
        "captures": [],
    }


def create_session_directories(session_dir):
    session_dir.mkdir(parents=True, exist_ok=False)
    for camera_number in range(1, CAMERA_COUNT + 1):
        (session_dir / f"cam{camera_number}").mkdir()


def create_camera_queue(pipeline, socket, fps):
    camera = pipeline.create(dai.node.Camera)
    camera.setSensorType(SENSOR_TYPE)
    camera.build(
        socket,
        sensorResolution=SENSOR_RESOLUTION,
        sensorFps=fps,
    )
    output = camera.requestFullResolutionOutput(fps=fps)
    queue = output.createOutputQueue()
    queue.setMaxSize(1)
    queue.setBlocking(False)
    return queue


@dataclass
class PreviewRate:
    """Estimate preview FPS over a short rolling time window."""

    sample_seconds: float = FPS_SAMPLE_SECONDS
    frame_times: deque = field(default_factory=deque)
    value: float = 0.0

    def add_frame(self, now):
        self.frame_times.append(now)
        cutoff = now - self.sample_seconds
        while len(self.frame_times) > 1 and self.frame_times[0] < cutoff:
            self.frame_times.popleft()
        if len(self.frame_times) > 1:
            elapsed = self.frame_times[-1] - self.frame_times[0]
            if elapsed > 0:
                self.value = (len(self.frame_times) - 1) / elapsed
        return self.value


class AssessmentWorker:
    """Run throttled chessboard checks without blocking the preview loop."""

    def __init__(self, pattern_size, assessment_fps):
        self.pattern_size = pattern_size
        self.interval = 1.0 / assessment_fps
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="chessboard-assessment",
        )
        self.future = None
        self.future_key = None
        self.last_started = float("-inf")
        self.result = None
        self.result_key = None

    def poll(self):
        if self.future is None or not self.future.done():
            return False
        completed_result = self.future.result()
        result_is_current = (
            self.result_key is None or self.future_key >= self.result_key
        )
        if result_is_current:
            self.result = completed_result
            self.result_key = self.future_key
        self.future = None
        self.future_key = None
        return result_is_current

    def submit_if_due(self, frame, now):
        key = frame_key(frame)
        if (
            frame is None
            or key == self.result_key
            or self.future is not None
            or now - self.last_started < self.interval
        ):
            return
        self.future_key = key
        self.future = self.executor.submit(
            assess_calibration_frame,
            frame.getCvFrame().copy(),
            self.pattern_size,
        )
        self.last_started = now

    def assess(self, frame):
        key = frame_key(frame)
        if key != self.result_key:
            self.result = assess_calibration_frame(
                frame.getCvFrame(),
                self.pattern_size,
            )
            self.result_key = key
        return self.result

    def close(self):
        self.executor.shutdown(wait=True)


def save_capture(
    frame,
    assessment,
    args,
    session_dir,
    camera_names,
    saved_counts,
):
    camera_index = args.camera - 1
    camera_number = args.camera
    saved_counts[camera_index] += 1
    index = saved_counts[camera_index]
    host_time = datetime.now().astimezone()
    filename = (
        f"cam{camera_number}_{index:04d}_"
        f"{host_time.strftime('%Y%m%d_%H%M%S_%f')}.{args.format}"
    )
    relative_path = Path(f"cam{camera_number}") / filename
    save_snapshot(
        frame,
        session_dir / relative_path,
        args.format,
        args.jpeg_quality,
    )
    capture = {
        "camera": f"cam{camera_number}",
        "socket": camera_names[camera_index],
        "file": relative_path.as_posix(),
        "index": index,
        "host_saved_at": host_time.isoformat(timespec="microseconds"),
        "device_timestamp_us": timestamp_us(frame),
        "sequence": frame.getSequenceNum(),
        "width": frame.getWidth(),
        "height": frame.getHeight(),
        "calibration_quality": {
            key: value
            for key, value in assessment.items()
            if key != "corners"
        },
    }
    return relative_path, capture


def run(args):
    started_at = datetime.now().astimezone()
    session_dir = args.output_dir / started_at.strftime("%Y%m%d_%H%M%S_%f")
    saved_counts = [0] * CAMERA_COUNT
    state = UiState(selected=args.camera - 1)
    latest_frame = None
    rendered_frame_key = None
    preview_rate = PreviewRate()
    view_dirty = False
    status_text = f"CAM {args.camera} selected for this run; click SAVE to capture"
    run_status = "completed"
    error_text = None

    with dai.Device() as device, dai.Pipeline(device) as pipeline:
        sockets = sorted(device.getConnectedCameras(), key=lambda socket: socket.name)
        if len(sockets) != CAMERA_COUNT:
            raise RuntimeError(
                f"Expected {CAMERA_COUNT} cameras, found {len(sockets)}: "
                f"{[socket.name for socket in sockets]}"
            )
        camera_names = [socket.name for socket in sockets]
        selected_socket = sockets[state.selected]
        queue = create_camera_queue(pipeline, selected_socket, args.fps)

        pipeline.start()
        create_session_directories(session_dir)
        metadata = create_session_metadata(
            args,
            started_at,
            device.getDeviceId(),
            camera_names,
        )
        write_json_atomic(session_dir / "session.json", metadata)

        print(f"Device: {device.getDeviceId()}")
        print(f"Camera mapping: {metadata['camera_mapping']}")
        print(f"Saving calibration images to: {session_dir}")
        print(f"Active camera: CAM {args.camera} ({selected_socket.name})")
        print("Mouse: SAVE / QUIT. Keyboard: Space / q.")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, state.on_mouse)
        cv2.imshow(
            WINDOW_NAME,
            make_view(None, camera_names, state, saved_counts, status_text),
        )
        center_window()

        assessment_worker = AssessmentWorker(
            (args.pattern_cols, args.pattern_rows),
            args.assessment_fps,
        )
        try:
            while pipeline.isRunning() and not state.quit_requested:
                message = queue.tryGet()
                if message is not None:
                    if not isinstance(message, dai.ImgFrame):
                        raise RuntimeError(
                            f"Unexpected camera message type: {type(message)}"
                        )
                    latest_frame = message
                    if state.waiting_for_frame:
                        state.waiting_for_frame = False
                        status_text = f"CAM {state.selected + 1} ready"
                        view_dirty = True

                selected_key = frame_key(latest_frame)
                now = time.monotonic()
                if assessment_worker.poll():
                    view_dirty = True
                assessment_worker.submit_if_due(latest_frame, now)

                new_preview_frame = selected_key != rendered_frame_key
                if new_preview_frame or view_dirty:
                    if new_preview_frame and selected_key is not None:
                        preview_rate.add_frame(now)
                    preview_image = (
                        latest_frame.getCvFrame()
                        if latest_frame is not None
                        else None
                    )
                    cv2.imshow(
                        WINDOW_NAME,
                        make_view(
                            preview_image,
                            camera_names,
                            state,
                            saved_counts,
                            status_text,
                            assessment_worker.result,
                            (args.pattern_cols, args.pattern_rows),
                            preview_rate.value,
                        ),
                    )
                    rendered_frame_key = selected_key
                    view_dirty = False

                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    state.save_requested = True
                elif key in (ord("q"), 27):
                    state.quit_requested = True

                if state.save_requested:
                    state.save_requested = False
                    if state.waiting_for_frame:
                        status_text = (
                            f"CAM {state.selected + 1} is starting; save ignored"
                        )
                        view_dirty = True
                        continue
                    if latest_frame is None:
                        status_text = "No frame available yet; nothing saved"
                        view_dirty = True
                        continue

                    saved_assessment = assessment_worker.assess(latest_frame)
                    relative_path, capture = save_capture(
                        latest_frame,
                        saved_assessment,
                        args,
                        session_dir,
                        camera_names,
                        saved_counts,
                    )
                    metadata["captures"].append(capture)
                    metadata["saved_counts"] = saved_counts_metadata(saved_counts)
                    write_json_atomic(session_dir / "session.json", metadata)
                    status_text = f"Saved {relative_path.as_posix()}"
                    view_dirty = True
                    print(status_text)

            if not state.quit_requested and not pipeline.isRunning():
                raise RuntimeError("The DepthAI pipeline stopped unexpectedly")
        except KeyboardInterrupt:
            run_status = "interrupted"
            print("\nStopped by user.")
        except Exception as exc:
            run_status = "error"
            error_text = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                pipeline.stop()
                assessment_worker.close()
            finally:
                metadata.update(
                    {
                        "ended_at": datetime.now()
                        .astimezone()
                        .isoformat(timespec="microseconds"),
                        "status": run_status,
                        "saved_counts": saved_counts_metadata(saved_counts),
                        "error": error_text,
                    }
                )
                write_json_atomic(session_dir / "session.json", metadata)
                cv2.destroyAllWindows()

    print(f"Finished. Saved images: {dict(enumerate(saved_counts, start=1))}")
    print(f"Session directory: {session_dir}")
    return session_dir


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except (RuntimeError, OSError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
