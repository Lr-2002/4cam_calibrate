#!/usr/bin/env python3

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
from show_4cam import TILE_HEIGHT, TILE_WIDTH, make_tile

# OAK-4P-New FSIN wiring and external-trigger setup:
# https://www.oakchina.cn/faq/oak-4p-new%E5%A6%82%E4%BD%95%E5%AE%9E%E7%8E%B0%E5%9B%9B%E7%9B%B8%E6%9C%BA%E7%A1%AC%E4%BB%B6%E5%90%8C%E6%AD%A5%EF%BC%9F/
WINDOW_NAME = "OAK 4-Camera Hardware Sync"
SENSOR_FPS = 30.0
MAX_SKEW_US = 1_000
JPEG_QUALITY = 95
OUTPUT_DIR = Path("hardware_sync_captures")


def make_waiting_view():
    view = np.zeros((TILE_HEIGHT * 2, TILE_WIDTH * 2, 3), dtype=np.uint8)
    cv2.putText(
        view,
        "HARDWARE SYNC  waiting for external FSIN pulse",
        (40, view.shape[0] // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return view


def main():
    started_at = datetime.now().astimezone()
    session_dir = OUTPUT_DIR / started_at.strftime("%Y%m%d_%H%M%S_%f")
    saved_groups = 0
    status = "completed"
    error_text = None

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
        sync.setSyncThreshold(timedelta(microseconds=MAX_SKEW_US))
        sync.setSyncAttempts(-1)

        for socket in sockets:
            camera = pipeline.create(dai.node.Camera).build(
                socket, sensorFps=SENSOR_FPS
            )
            camera.initialControl.setFrameSyncMode(
                dai.CameraControl.FrameSyncMode.INPUT
            )
            camera.requestFullResolutionOutput(fps=SENSOR_FPS).link(
                sync.inputs[socket.name]
            )

        output_queue = sync.out.createOutputQueue()
        output_queue.setMaxSize(4)
        output_queue.setBlocking(True)

        pipeline.start()
        session_dir.mkdir(parents=True, exist_ok=False)
        session_metadata = {
            "started_at": started_at.isoformat(timespec="microseconds"),
            "status": "running",
            "device_id": device.getDeviceId(),
            "cameras": camera_names,
            "sensor_fps": SENSOR_FPS,
            "frame_sync_mode": "INPUT",
            "trigger_source": "external_1.8v_high_level_fsin",
            "sync_method": "external_hardware_trigger_and_device_sync_node",
            "max_skew_us": MAX_SKEW_US,
            "image_format": "jpg",
            "jpeg_quality": JPEG_QUALITY,
        }
        write_json_atomic(session_dir / "session.json", session_metadata)

        print(f"Hardware-sync timestamp limit: {MAX_SKEW_US} us")
        print(f"Saving synchronized groups to: {session_dir}")
        print(
            "Waiting for a continuous 1.8 V high-level FSIN signal at "
            f"{SENSOR_FPS:g} FPS. Press q in the preview window to stop."
        )

        stop_requested = False
        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, TILE_WIDTH * 2, TILE_HEIGHT * 2)
            cv2.imshow(WINDOW_NAME, make_waiting_view())

            while pipeline.isRunning() and not stop_requested:
                message = output_queue.tryGet()
                if message is None:
                    stop_requested = cv2.waitKey(1) == ord("q")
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
                if span_us > MAX_SKEW_US:
                    raise RuntimeError(
                        "Hardware-synchronized group exceeded timestamp limit: "
                        f"{span_us} > {MAX_SKEW_US} us"
                    )

                group_index = saved_groups + 1
                save_group(
                    session_dir,
                    group_index,
                    frames,
                    "jpg",
                    JPEG_QUALITY,
                )
                saved_groups = group_index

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
                        f"HARDWARE SYNC  skew={span_us} us  "
                        f"saved={saved_groups}"
                    ),
                    (12, camera_grid.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_NAME, camera_grid)
                stop_requested = cv2.waitKey(1) == ord("q")

            if not stop_requested and not pipeline.isRunning():
                raise RuntimeError("The DepthAI pipeline stopped unexpectedly")
        except KeyboardInterrupt:
            status = "interrupted"
            print("\nStopped by user.")
        except Exception as exc:
            status = "error"
            error_text = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                pipeline.stop()
            finally:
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

    print(f"Saved {saved_groups} synchronized group(s) to {session_dir}")


if __name__ == "__main__":
    main()
