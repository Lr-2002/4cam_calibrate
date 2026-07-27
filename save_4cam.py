#!/usr/bin/env python3

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import depthai as dai

from capture_4cam_sync import (
    CAMERA_COUNT,
    extract_frames,
    save_group,
    write_json_atomic,
)

SENSOR_FPS = 30.0
SYNC_ATTEMPTS = 5
JPEG_QUALITY = 95
OUTPUT_DIR = Path("save_4cam_captures")
SENSOR_RESOLUTION = (1280, 800)
SENSOR_TYPE = dai.CameraSensorType.COLOR
OUTPUT_TYPE = dai.ImgFrame.Type.BGR888p
ENCODER_INPUT_TYPE = dai.ImgFrame.Type.NV12


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Save synchronized full-resolution frames from all four cameras "
            "without previewing or annotating them."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"parent directory for capture sessions (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=0,
        help="number of four-camera groups to save; 0 runs until Ctrl-C (default: 0)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=SENSOR_FPS,
        help=f"sensor FPS (default: {SENSOR_FPS:g})",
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
    args = parser.parse_args(argv)

    if args.count < 0:
        parser.error("--count must not be negative")
    if args.fps <= 0:
        parser.error("--fps must be greater than zero")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    return args


def extract_encoded_frames(message, expected_names):
    received_names = set(message.getMessageNames())
    if received_names != set(expected_names):
        raise RuntimeError(
            "Incomplete synchronized group: "
            f"expected {expected_names}, received {sorted(received_names)}"
        )

    frames = {}
    for name in expected_names:
        frame = message[name]
        if not isinstance(frame, dai.EncodedFrame):
            raise RuntimeError(f"Unexpected message type for {name}: {type(frame)}")
        frames[name] = frame
    return frames


def run_capture(args):
    started_at = datetime.now().astimezone()
    session_dir = args.output_dir / started_at.strftime("%Y%m%d_%H%M%S_%f")
    saved_groups = 0
    last_sequences = {}
    sequence_gap_events = 0
    status = "completed"
    error_text = None
    device_encoded = args.format == "jpg"
    pipeline_frame_type = ENCODER_INPUT_TYPE if device_encoded else OUTPUT_TYPE

    with dai.Device() as device, dai.Pipeline(device) as pipeline:
        sockets = sorted(device.getConnectedCameras(), key=lambda socket: socket.name)
        if len(sockets) != CAMERA_COUNT:
            raise RuntimeError(
                f"Expected {CAMERA_COUNT} cameras, found {len(sockets)}: "
                f"{[socket.name for socket in sockets]}"
            )
        camera_names = [socket.name for socket in sockets]

        sync_threshold_us = round(1_000_000 / (2 * args.fps))
        sync = pipeline.create(dai.node.Sync)
        sync.setSyncThreshold(timedelta(microseconds=sync_threshold_us))
        sync.setSyncAttempts(SYNC_ATTEMPTS)

        for socket in sockets:
            camera = pipeline.create(dai.node.Camera)
            camera.setSensorType(SENSOR_TYPE)
            camera.build(
                socket,
                sensorResolution=SENSOR_RESOLUTION,
                sensorFps=args.fps,
            )
            camera_output = camera.requestFullResolutionOutput(
                type=pipeline_frame_type,
                fps=args.fps,
            )
            if device_encoded:
                encoder = pipeline.create(dai.node.VideoEncoder)
                encoder.setDefaultProfilePreset(
                    args.fps,
                    dai.VideoEncoderProperties.Profile.MJPEG,
                )
                encoder.setQuality(args.jpeg_quality)
                camera_output.link(encoder.input)
                encoder.out.link(sync.inputs[socket.name])
            else:
                camera_output.link(sync.inputs[socket.name])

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
            "sensor_fps": args.fps,
            "sync_method": "device_timestamp_sync_node",
            "sync_threshold_us": sync_threshold_us,
            "sync_attempts": SYNC_ATTEMPTS,
            "sensor_type": SENSOR_TYPE.name,
            "frame_type": pipeline_frame_type.name,
            "sensor_resolution": list(SENSOR_RESOLUTION),
            "image_format": args.format,
            "jpeg_quality": args.jpeg_quality if args.format == "jpg" else None,
            "jpeg_encoding": "device_mjpeg" if device_encoded else None,
            "requested_groups": args.count,
            "annotated": False,
            "preview_enabled": False,
        }
        write_json_atomic(session_dir / "session.json", session_metadata)

        print(f"Device: {device.getDeviceId()}")
        print(f"Cameras: {', '.join(camera_names)}")
        print(f"Saving unannotated frames to: {session_dir}")
        print("Press Ctrl-C to stop.")

        try:
            while pipeline.isRunning() and (
                args.count == 0 or saved_groups < args.count
            ):
                message = output_queue.tryGet()
                if message is None:
                    time.sleep(0.001)
                    continue
                if not isinstance(message, dai.MessageGroup):
                    raise RuntimeError(f"Unexpected Sync output type: {type(message)}")

                frames = (
                    extract_encoded_frames(message, camera_names)
                    if device_encoded
                    else extract_frames(message, camera_names)
                )
                group_index = saved_groups + 1
                group_dir, reference_us, span_us, sequences = save_group(
                    session_dir,
                    group_index,
                    frames,
                    args.format,
                    args.jpeg_quality,
                    encoded=device_encoded,
                )

                for name, sequence in sequences.items():
                    previous = last_sequences.get(name)
                    if previous is not None and sequence != previous + 1:
                        sequence_gap_events += 1
                        print(
                            f"Warning: {name} sequence jumped from "
                            f"{previous} to {sequence}",
                            file=sys.stderr,
                        )
                    last_sequences[name] = sequence

                saved_groups = group_index
                print(
                    f"Saved group {saved_groups:06d}: "
                    f"t={reference_us} us, span={span_us} us -> {group_dir.name}"
                )

            if not pipeline.isRunning() and (
                args.count == 0 or saved_groups < args.count
            ):
                raise RuntimeError(
                    "The DepthAI pipeline stopped before capture completed"
                )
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
                        "ended_at": datetime.now()
                        .astimezone()
                        .isoformat(timespec="microseconds"),
                        "status": status,
                        "saved_groups": saved_groups,
                        "sequence_gap_events": sequence_gap_events,
                        "last_sequences": last_sequences,
                        "error": error_text,
                    }
                )
                write_json_atomic(session_dir / "session.json", session_metadata)

    print(f"Saved {saved_groups} synchronized group(s) to {session_dir}")
    return session_dir


def main(argv=None):
    args = parse_args(argv)
    try:
        run_capture(args)
    except (RuntimeError, OSError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
