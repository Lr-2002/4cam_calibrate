#!/usr/bin/env python3

import argparse
import json
import math
import statistics
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import cv2
import depthai as dai
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure device-timestamp alignment across all connected cameras."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="measurement duration in seconds (default: 10)",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=1,
        help="print one timestamp group out of every N groups (default: 1)",
    )
    parser.add_argument(
        "--capture-count",
        type=int,
        default=1,
        help="number of four-camera image groups to save; 0 disables saving (default: 1)",
    )
    parser.add_argument(
        "--capture-every",
        type=int,
        default=30,
        help="save one group every N matched groups (default: 30)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("captures"),
        help="directory for captured images (default: captures)",
    )
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be greater than zero")
    if args.print_every <= 0:
        parser.error("--print-every must be greater than zero")
    if args.capture_count < 0:
        parser.error("--capture-count must not be negative")
    if args.capture_every <= 0:
        parser.error("--capture-every must be greater than zero")
    return args


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def timestamp_us(frame: dai.ImgFrame) -> int:
    return round(frame.getTimestampDevice().total_seconds() * 1_000_000)


def make_contact_tile(
    image: np.ndarray,
    label: str,
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    label_height = 44
    available_height = height - label_height
    scale = min(width / image.shape[1], available_height / image.shape[0])
    resized = cv2.resize(
        image,
        (round(image.shape[1] * scale), round(image.shape[0] * scale)),
        interpolation=cv2.INTER_AREA,
    )
    tile = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = label_height + (available_height - resized.shape[0]) // 2
    tile[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    cv2.putText(
        tile,
        label,
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return tile


def save_capture_group(
    output_dir: Path,
    sequence: int,
    samples: dict[str, tuple[int, dai.ImgFrame]],
    reference: str,
) -> Path:
    group_dir = output_dir / f"seq_{sequence:06d}"
    group_dir.mkdir(parents=True, exist_ok=True)
    reference_us = samples[reference][0]
    tiles = []
    camera_metadata: dict[str, dict[str, int | str]] = {}
    metadata = {
        "sequence": sequence,
        "reference": reference,
        "cameras": camera_metadata,
    }

    for name, (device_timestamp_us, frame) in samples.items():
        offset_us = device_timestamp_us - reference_us
        image = frame.getCvFrame()
        image_path = group_dir / f"{name}.jpg"
        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError(f"Failed to write {image_path}")
        camera_metadata[name] = {
            "device_timestamp_us": device_timestamp_us,
            "offset_from_reference_us": offset_us,
            "image": image_path.name,
        }
        tiles.append(
            make_contact_tile(
                image,
                f"{name}  seq={sequence}  delta={offset_us:+d} us",
            )
        )

    rows = [
        np.hstack(tiles[index : index + 2])
        for index in range(0, len(tiles), 2)
    ]
    if len(rows) == 1:
        contact_sheet = rows[0]
    else:
        contact_sheet = np.vstack(rows)
    contact_path = group_dir / "contact_sheet.jpg"
    if not cv2.imwrite(str(contact_path), contact_sheet):
        raise RuntimeError(f"Failed to write {contact_path}")
    (group_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return contact_path


def main() -> None:
    args = parse_args()
    device = dai.Device()

    with dai.Pipeline(device) as pipeline:
        queues = {}
        sockets = sorted(device.getConnectedCameras(), key=str)
        if len(sockets) < 2:
            raise RuntimeError(
                f"At least two cameras are required; found {len(sockets)}"
            )

        for socket in sockets:
            camera = pipeline.create(dai.node.Camera).build(socket)
            queue = camera.requestFullResolutionOutput().createOutputQueue()
            queue.setMaxSize(8)
            queue.setBlocking(False)
            queues[socket.name] = queue

        names = list(queues)
        reference = names[0]
        pending: dict[int, dict[str, tuple[int, dai.ImgFrame]]] = {}
        latest_sequence = -1
        stale_groups = 0
        spans_us: list[int] = []
        deltas_us: dict[str, list[int]] = {name: [] for name in names}
        captures_saved = 0
        capture_session = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")

        pipeline.start()
        print(f"Cameras: {', '.join(names)}")
        print(f"Reference: {reference}; timestamps are from the device clock")
        print("Press Ctrl-C to stop early.\n")

        started = time.monotonic()
        try:
            while pipeline.isRunning() and time.monotonic() - started < args.duration:
                received = False
                for name, queue in queues.items():
                    for message in queue.tryGetAll():
                        if not isinstance(message, dai.ImgFrame):
                            continue
                        received = True
                        sequence = message.getSequenceNum()
                        latest_sequence = max(latest_sequence, sequence)
                        pending.setdefault(sequence, {})[name] = (
                            timestamp_us(message),
                            message,
                        )

                complete = [
                    sequence
                    for sequence, timestamps in pending.items()
                    if len(timestamps) == len(names)
                ]
                for sequence in sorted(complete):
                    samples = pending.pop(sequence)
                    timestamps = {
                        name: device_timestamp_us
                        for name, (device_timestamp_us, _) in samples.items()
                    }
                    reference_us = timestamps[reference]
                    offsets = {
                        name: timestamps[name] - reference_us for name in names
                    }
                    span_us = max(timestamps.values()) - min(timestamps.values())
                    spans_us.append(span_us)
                    for name in names:
                        deltas_us[name].append(offsets[name])

                    if len(spans_us) % args.print_every == 0:
                        offset_text = "  ".join(
                            f"{name}={offsets[name]:+d} us" for name in names
                        )
                        print(
                            f"seq={sequence:6d}  "
                            f"t_ref={reference_us / 1_000_000:12.6f} s  "
                            f"{offset_text}  span={span_us:d} us"
                        )

                    should_capture = (
                        captures_saved < args.capture_count
                        and len(spans_us) % args.capture_every == 0
                    )
                    if should_capture:
                        contact_path = save_capture_group(
                            capture_session,
                            sequence,
                            samples,
                            reference,
                        )
                        captures_saved += 1
                        print(f"Saved capture: {contact_path}")

                # Frames this far behind the newest sequence can no longer be paired.
                stale = [
                    sequence
                    for sequence in pending
                    if sequence < latest_sequence - 16
                ]
                for sequence in stale:
                    pending.pop(sequence)
                    stale_groups += 1

                if not received:
                    time.sleep(0.001)
        except KeyboardInterrupt:
            print("\nStopped by user.")

        trailing_groups = len(pending)

    print("\nSame-sequence alignment summary (device timestamps)")
    if not spans_us:
        raise RuntimeError(
            "No complete timestamp groups were received. "
            "Check that all cameras use matching frame rates."
        )

    print(f"Matched groups: {len(spans_us)}")
    print(f"Saved image groups: {captures_saved}")
    print(
        f"Unmatched groups: stale={stale_groups}, "
        f"still buffered at stop={trailing_groups}"
    )
    print(
        "Timestamp span: "
        f"min={min(spans_us):.0f} us, "
        f"mean={statistics.fmean(spans_us):.1f} us, "
        f"p95={percentile(spans_us, 0.95):.0f} us, "
        f"max={max(spans_us):.0f} us"
    )
    print(f"Per-camera offset relative to {reference}:")
    for name in names:
        values = deltas_us[name]
        print(
            f"  {name}: mean={statistics.fmean(values):+.1f} us, "
            f"min={min(values):+d} us, max={max(values):+d} us"
        )


if __name__ == "__main__":
    main()
