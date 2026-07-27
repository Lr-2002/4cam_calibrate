#!/usr/bin/env python3

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Mapping, cast

import cv2
import depthai as dai


CAMERA_COUNT = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Capture externally triggered, hardware-synchronized frames from the "
            "four cameras on one OAK-4P device."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("sync_captures"),
        help="parent directory for capture sessions (default: sync_captures)",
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
        default=30.0,
        help="sensor FPS; the external trigger must not exceed it (default: 30)",
    )
    parser.add_argument(
        "--max-skew-us",
        type=int,
        default=1_000,
        help="maximum timestamp span allowed within one group (default: 1000 us)",
    )
    parser.add_argument(
        "--trigger-timeout",
        type=float,
        default=10.0,
        help="seconds to wait for the next synchronized group (default: 10)",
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
        default=95,
        help="JPEG quality from 1 to 100 (default: 95)",
    )
    args = parser.parse_args()

    if args.count < 0:
        parser.error("--count must not be negative")
    if args.fps <= 0:
        parser.error("--fps must be greater than zero")
    if args.max_skew_us <= 0:
        parser.error("--max-skew-us must be greater than zero")
    if args.trigger_timeout <= 0:
        parser.error("--trigger-timeout must be greater than zero")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    return args


def timestamp_us(frame: dai.Buffer) -> int:
    timestamp = frame.getTimestampDevice()
    return (
        (timestamp.days * 86_400 + timestamp.seconds) * 1_000_000
        + timestamp.microseconds
    )


def write_json_atomic(path: Path, data: dict[str, object]) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def save_group(
    session_dir: Path,
    group_index: int,
    frames: Mapping[str, dai.ImgFrame | dai.EncodedFrame],
    image_format: str,
    jpeg_quality: int,
    *,
    encoded: bool = False,
) -> tuple[Path, int, int, dict[str, int]]:
    if encoded and image_format != "jpg":
        raise ValueError("encoded frames can only be saved as jpg")

    timestamps = {name: timestamp_us(frame) for name, frame in frames.items()}
    reference_us = min(timestamps.values())
    span_us = max(timestamps.values()) - reference_us
    group_name = f"group_{group_index:06d}_t{reference_us:016d}us"
    final_dir = session_dir / group_name
    temporary_dir = session_dir / f".{group_name}.tmp"
    if final_dir.exists() or temporary_dir.exists():
        raise RuntimeError(f"Capture group already exists: {final_dir}")

    temporary_dir.mkdir()
    try:
        camera_metadata: dict[str, object] = {}
        parameters = (
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            if image_format == "jpg"
            else [cv2.IMWRITE_PNG_COMPRESSION, 3]
        )
        for name in sorted(frames):
            frame = frames[name]
            image_path = temporary_dir / f"{name}.{image_format}"
            if encoded:
                with image_path.open("wb") as image_file:
                    image_file.write(memoryview(frame.getData()))
            else:
                image = cast(dai.ImgFrame, frame).getCvFrame()
                if not cv2.imwrite(str(image_path), image, parameters):
                    raise RuntimeError(f"Failed to write image: {image_path}")
            camera_metadata[name] = {
                "file": image_path.name,
                "sequence": frame.getSequenceNum(),
                "device_timestamp_us": timestamps[name],
                "offset_from_earliest_us": timestamps[name] - reference_us,
                "width": frame.getWidth(),
                "height": frame.getHeight(),
            }

        metadata = {
            "group_index": group_index,
            "host_received_at": datetime.now().astimezone().isoformat(
                timespec="microseconds"
            ),
            "reference_device_timestamp_us": reference_us,
            "timestamp_span_us": span_us,
            "cameras": camera_metadata,
        }
        write_json_atomic(temporary_dir / "metadata.json", metadata)
        temporary_dir.replace(final_dir)
    except Exception:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    sequences = {name: frame.getSequenceNum() for name, frame in frames.items()}
    return final_dir, reference_us, span_us, sequences


def extract_frames(
    message: dai.MessageGroup, expected_names: list[str]
) -> dict[str, dai.ImgFrame]:
    received_names = set(message.getMessageNames())
    if received_names != set(expected_names):
        raise RuntimeError(
            "Incomplete synchronized group: "
            f"expected {expected_names}, received {sorted(received_names)}"
        )

    frames: dict[str, dai.ImgFrame] = {}
    for name in expected_names:
        frame = message[name]
        if not isinstance(frame, dai.ImgFrame):
            raise RuntimeError(f"Unexpected message type for {name}: {type(frame)}")
        frames[name] = frame
    return frames


def run_capture(args: argparse.Namespace) -> Path:
    started_at = datetime.now().astimezone()
    output_dir: Path = args.output_dir
    session_dir = output_dir / started_at.strftime("%Y%m%d_%H%M%S_%f")
    saved_groups = 0
    first_reference_us: int | None = None
    last_reference_us: int | None = None
    last_sequences: dict[str, int] = {}
    sequence_gaps = 0
    status = "completed"
    error_text: str | None = None

    device = dai.Device()
    with device:
        with dai.Pipeline(device) as pipeline:
            sockets = sorted(
                device.getConnectedCameras(), key=lambda socket: socket.name
            )
            if len(sockets) != CAMERA_COUNT:
                raise RuntimeError(
                    f"Exactly {CAMERA_COUNT} cameras are required; found "
                    f"{len(sockets)}: {[socket.name for socket in sockets]}"
                )

            camera_names = [socket.name for socket in sockets]
            sync = pipeline.create(dai.node.Sync)
            sync.setSyncThreshold(timedelta(microseconds=args.max_skew_us))
            sync.setSyncAttempts(-1)

            for socket in sockets:
                camera = pipeline.create(dai.node.Camera).build(
                    socket, sensorFps=args.fps
                )
                camera.initialControl.setFrameSyncMode(
                    dai.CameraControl.FrameSyncMode.INPUT
                )
                camera.requestFullResolutionOutput(fps=args.fps).link(
                    sync.inputs[socket.name]
                )

            output_queue = sync.out.createOutputQueue()
            output_queue.setMaxSize(4)
            output_queue.setBlocking(True)
            pipeline.start()

            session_dir.mkdir(parents=True, exist_ok=False)
            session_metadata: dict[str, object] = {
                "started_at": started_at.isoformat(timespec="microseconds"),
                "status": "running",
                "device_id": device.getDeviceId(),
                "cameras": camera_names,
                "sensor_fps": args.fps,
                "frame_sync_mode": "INPUT",
                "sync_method": "external_hardware_trigger_and_device_sync_node",
                "max_skew_us": args.max_skew_us,
                "image_format": args.format,
                "requested_groups": args.count,
            }
            write_json_atomic(session_dir / "session.json", session_metadata)

            print(f"Device: {device.getDeviceId()}")
            print(f"Cameras: {', '.join(camera_names)}")
            print(f"Output: {session_dir}")
            print(
                "Waiting for the external 1.8 V high-level trigger on the OAK-4P "
                "FSIN input. Press Ctrl-C to stop."
            )

            last_received_at = time.monotonic()
            try:
                while pipeline.isRunning() and (
                    args.count == 0 or saved_groups < args.count
                ):
                    message = output_queue.tryGet()
                    if message is None:
                        if time.monotonic() - last_received_at >= args.trigger_timeout:
                            raise RuntimeError(
                                "No synchronized four-camera group arrived within "
                                f"{args.trigger_timeout:g} seconds. Check the external "
                                "1.8 V FSIN trigger and its frequency."
                            )
                        time.sleep(0.001)
                        continue

                    last_received_at = time.monotonic()
                    if not isinstance(message, dai.MessageGroup):
                        raise RuntimeError(
                            f"Unexpected Sync output type: {type(message)}"
                        )
                    frames = extract_frames(message, camera_names)
                    device_timestamps = [timestamp_us(frame) for frame in frames.values()]
                    reference_us = min(device_timestamps)
                    span_us = max(device_timestamps) - reference_us
                    if span_us > args.max_skew_us:
                        raise RuntimeError(
                            f"Synchronized group exceeded --max-skew-us: "
                            f"{span_us} > {args.max_skew_us} us"
                        )
                    if last_reference_us is not None and reference_us <= last_reference_us:
                        raise RuntimeError(
                            "Synchronized groups arrived out of timestamp order: "
                            f"{reference_us} <= {last_reference_us} us"
                        )

                    group_index = saved_groups + 1
                    group_dir, reference_us, span_us, sequences = save_group(
                        session_dir,
                        group_index,
                        frames,
                        args.format,
                        args.jpeg_quality,
                    )
                    for name, sequence in sequences.items():
                        previous = last_sequences.get(name)
                        if previous is not None and sequence != previous + 1:
                            sequence_gaps += 1
                            print(
                                f"Warning: {name} sequence jumped "
                                f"from {previous} to {sequence}",
                                file=sys.stderr,
                            )
                        last_sequences[name] = sequence

                    saved_groups = group_index
                    if first_reference_us is None:
                        first_reference_us = reference_us
                    last_reference_us = reference_us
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
                session_metadata.update(
                    {
                        "ended_at": datetime.now().astimezone().isoformat(
                            timespec="microseconds"
                        ),
                        "status": status,
                        "saved_groups": saved_groups,
                        "first_reference_device_timestamp_us": first_reference_us,
                        "last_reference_device_timestamp_us": last_reference_us,
                        "sequence_gap_events": sequence_gaps,
                        "error": error_text,
                    }
                )
                write_json_atomic(session_dir / "session.json", session_metadata)

    print(f"Saved {saved_groups} synchronized four-camera group(s) to {session_dir}")
    return session_dir


def main() -> int:
    args = parse_args()
    try:
        run_capture(args)
    except (RuntimeError, OSError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
