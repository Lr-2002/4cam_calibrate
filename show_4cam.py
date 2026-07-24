#!/usr/bin/env python3

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import depthai as dai
import numpy as np

from capture_4cam_sync import (
    CAMERA_COUNT,
    extract_frames,
    save_group,
    timestamp_us,
    write_json_atomic,
)

WINDOW_NAME = "OAK 4-Camera View"
TILE_WIDTH = 640
TILE_HEIGHT = 400
SENSOR_FPS = 30.0
SYNC_THRESHOLD_US = round(1_000_000 / (2 * SENSOR_FPS))
SYNC_ATTEMPTS = 5
JPEG_QUALITY = 95
OUTPUT_DIR = Path("soft_sync_captures")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Preview the four cameras with optional JPEG capture."
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="save synchronized frame groups to soft_sync_captures",
    )
    return parser.parse_args(argv)


def make_tile(frame, name, offset_us=0):
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 1:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    scale = min(TILE_WIDTH / frame.shape[1], TILE_HEIGHT / frame.shape[0])
    width = max(1, round(frame.shape[1] * scale))
    height = max(1, round(frame.shape[0] * scale))
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

    tile = cv2.copyMakeBorder(
        resized,
        (TILE_HEIGHT - height) // 2,
        TILE_HEIGHT - height - (TILE_HEIGHT - height) // 2,
        (TILE_WIDTH - width) // 2,
        TILE_WIDTH - width - (TILE_WIDTH - width) // 2,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    cv2.putText(
        tile,
        f"{name}  +{offset_us} us",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return tile


def make_waiting_view():
    view = np.zeros((TILE_HEIGHT * 2, TILE_WIDTH * 2, 3), dtype=np.uint8)
    cv2.putText(
        view,
        "Waiting for four camera frames...",
        (40, view.shape[0] // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return view


def main():
    args = parse_args()
    started_at = datetime.now().astimezone()
    session_dir = None
    saved_groups = 0
    status = "completed"
    error_text = None
    session_metadata = None

    with dai.Device() as device, dai.Pipeline(device) as pipeline:
        sockets = sorted(
            device.getConnectedCameras(), key=lambda socket: socket.name
        )
        if len(sockets) != CAMERA_COUNT:
            raise RuntimeError(
                f"Expected {CAMERA_COUNT} cameras, found {len(sockets)}: "
                f"{[socket.name for socket in sockets]}"
            )
        camera_names = [socket.name for socket in sockets]

        sync = pipeline.create(dai.node.Sync)
        sync.setSyncThreshold(timedelta(microseconds=SYNC_THRESHOLD_US))
        sync.setSyncAttempts(SYNC_ATTEMPTS)

        for socket in sockets:
            camera = pipeline.create(dai.node.Camera).build(
                socket, sensorFps=SENSOR_FPS
            )
            camera.requestFullResolutionOutput(fps=SENSOR_FPS).link(
                sync.inputs[socket.name]
            )

        output_queue = sync.out.createOutputQueue()
        output_queue.setMaxSize(4)
        output_queue.setBlocking(True)

        pipeline.start()
        if args.save:
            session_dir = OUTPUT_DIR / started_at.strftime("%Y%m%d_%H%M%S_%f")
            session_dir.mkdir(parents=True, exist_ok=False)
            session_metadata = {
                "started_at": started_at.isoformat(timespec="microseconds"),
                "status": "running",
                "device_id": device.getDeviceId(),
                "cameras": camera_names,
                "sensor_fps": SENSOR_FPS,
                "sync_method": "device_timestamp_sync_node",
                "sync_threshold_us": SYNC_THRESHOLD_US,
                "sync_attempts": SYNC_ATTEMPTS,
                "image_format": "jpg",
                "jpeg_quality": JPEG_QUALITY,
            }
            write_json_atomic(session_dir / "session.json", session_metadata)

        print(
            f"Soft-sync threshold: {SYNC_THRESHOLD_US} us "
            f"({SYNC_ATTEMPTS} attempts before fallback)"
        )
        if args.save:
            print(f"Saving synchronized groups to: {session_dir}")
        else:
            print("Saving disabled; preview only.")
        print("Press q in the preview window to stop.")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, TILE_WIDTH * 2, TILE_HEIGHT * 2)
        cv2.imshow(WINDOW_NAME, make_waiting_view())
        cv2.waitKey(1)

        try:
            while pipeline.isRunning():
                message = output_queue.tryGet()
                if message is None:
                    if cv2.waitKey(1) == ord("q"):
                        break
                    continue
                if not isinstance(message, dai.MessageGroup):
                    raise RuntimeError(
                        f"Unexpected Sync output type: {type(message)}"
                    )

                frames = extract_frames(message, camera_names)
                timestamps = {
                    name: timestamp_us(frame) for name, frame in frames.items()
                }
                reference_us = min(timestamps.values())
                span_us = max(timestamps.values()) - reference_us
                save_status = (
                    f"saved={saved_groups + 1}" if args.save else "save=off"
                )

                tiles = [
                    make_tile(
                        frames[name].getCvFrame(),
                        name,
                        timestamps[name] - reference_us,
                    )
                    for name in camera_names
                ]
                camera_grid = cv2.vconcat(
                    [cv2.hconcat(tiles[:2]), cv2.hconcat(tiles[2:])]
                )
                cv2.putText(
                    camera_grid,
                    (
                        f"SOFT SYNC  skew={span_us} us  "
                        f"{save_status}"
                    ),
                    (12, camera_grid.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_NAME, camera_grid)
                key = cv2.waitKey(1)

                if args.save:
                    group_index = saved_groups + 1
                    save_group(
                        session_dir,
                        group_index,
                        frames,
                        "jpg",
                        JPEG_QUALITY,
                    )
                    saved_groups = group_index

                if key == ord("q"):
                    break
        except KeyboardInterrupt:
            status = "interrupted"
            print("\nStopped by user.")
        except Exception as exc:
            status = "error"
            error_text = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            pipeline.stop()
            if session_metadata is not None and session_dir is not None:
                session_metadata.update(
                    {
                        "ended_at": datetime.now().astimezone().isoformat(
                            timespec="microseconds"
                        ),
                        "status": status,
                        "saved_groups": saved_groups,
                        "error": error_text,
                    }
                )
                write_json_atomic(session_dir / "session.json", session_metadata)
            cv2.destroyAllWindows()

    if args.save:
        print(f"Saved {saved_groups} synchronized group(s) to {session_dir}")
    else:
        print("Preview stopped; no frames were saved.")


if __name__ == "__main__":
    main()
