import contextlib
import io
import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

import depthai as dai

import capture_4cam_sync
import save_4cam


class FakeFrame:
    def __init__(self, payload, sequence, timestamp_us, width=1280, height=800):
        self._payload = payload
        self._sequence = sequence
        self._timestamp = timedelta(microseconds=timestamp_us)
        self._width = width
        self._height = height

    def getCvFrame(self):
        raise AssertionError("encoded save path should not decode frames")

    def getData(self):
        return self._payload

    def getSequenceNum(self):
        return self._sequence

    def getTimestampDevice(self):
        return self._timestamp

    def getWidth(self):
        return self._width

    def getHeight(self):
        return self._height


class FakeRawFrame(FakeFrame):
    def getCvFrame(self):
        return object()


class FailingDataFrame(FakeFrame):
    def getData(self):
        raise OSError("simulated encoded-frame read failure")


class SaveFourCameraParseArgsTests(unittest.TestCase):
    def test_parse_args_defaults_remain_compatible(self):
        args = save_4cam.parse_args([])

        self.assertEqual(args.output_dir, save_4cam.OUTPUT_DIR)
        self.assertEqual(args.count, 0)
        self.assertEqual(args.fps, save_4cam.SENSOR_FPS)
        self.assertEqual(args.format, "jpg")
        self.assertEqual(args.jpeg_quality, save_4cam.JPEG_QUALITY)

    def test_parse_args_validation_remains_compatible(self):
        cases = [
            (["--count", "-1"], "--count must not be negative"),
            (["--fps", "0"], "--fps must be greater than zero"),
            (["--jpeg-quality", "101"], "--jpeg-quality must be between 1 and 100"),
        ]

        for argv, message in cases:
            with self.subTest(argv=argv):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit):
                        save_4cam.parse_args(argv)
                self.assertIn(message, stderr.getvalue())


class ExtractEncodedFramesTests(unittest.TestCase):
    def test_extracts_typed_encoded_frames_from_message_group(self):
        message = dai.MessageGroup()
        for name, sequence in (("CAM_A", 11), ("CAM_B", 12)):
            frame = dai.EncodedFrame()
            frame.setData(f"jpeg-{name}".encode())
            frame.setSequenceNum(sequence)
            message[name] = frame

        frames = save_4cam.extract_encoded_frames(message, ["CAM_A", "CAM_B"])

        self.assertEqual(list(frames), ["CAM_A", "CAM_B"])
        self.assertTrue(
            all(isinstance(frame, dai.EncodedFrame) for frame in frames.values())
        )
        self.assertEqual(frames["CAM_A"].getSequenceNum(), 11)
        self.assertEqual(bytes(frames["CAM_B"].getData()), b"jpeg-CAM_B")


class SaveGroupEncodedJpegTests(unittest.TestCase):
    def test_save_group_keeps_existing_raw_frame_path_by_default(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            session_dir = Path(temporary_root) / "session"
            session_dir.mkdir()
            frames = {"CAM_A": FakeRawFrame(b"unused", 1, 100_000)}

            with mock.patch(
                "capture_4cam_sync.cv2.imwrite", return_value=True
            ) as imwrite:
                group_dir, _, _, _ = capture_4cam_sync.save_group(
                    session_dir,
                    1,
                    frames,
                    "jpg",
                    95,
                )

            imwrite.assert_called_once()
            written_path = Path(imwrite.call_args.args[0])
            self.assertEqual(written_path.name, "CAM_A.jpg")
            self.assertTrue(written_path.parent.name.startswith(".group_"))
            self.assertTrue(written_path.parent.name.endswith(".tmp"))
            self.assertTrue(group_dir.is_dir())

    def test_save_group_writes_encoded_jpeg_bytes_directly_and_preserves_metadata(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary_root:
            session_dir = Path(temporary_root) / "session"
            session_dir.mkdir()
            frames = {
                "CAM_A": FakeFrame(b"\xff\xd8cam-a\xff\xd9", 11, 100_000),
                "CAM_B": FakeFrame(b"\xff\xd8cam-b\xff\xd9", 12, 100_120),
                "CAM_C": FakeFrame(b"\xff\xd8cam-c\xff\xd9", 13, 100_240),
                "CAM_D": FakeFrame(b"\xff\xd8cam-d\xff\xd9", 14, 100_360),
            }

            with mock.patch("capture_4cam_sync.cv2.imwrite") as imwrite:
                group_dir, reference_us, span_us, sequences = (
                    capture_4cam_sync.save_group(
                        session_dir,
                        7,
                        frames,
                        "jpg",
                        95,
                        encoded=True,
                    )
                )

            imwrite.assert_not_called()
            self.assertEqual(group_dir.name, "group_000007_t0000000000100000us")
            self.assertTrue(group_dir.is_dir())
            self.assertFalse(
                (session_dir / ".group_000007_t0000000000100000us.tmp").exists()
            )
            self.assertEqual(reference_us, 100_000)
            self.assertEqual(span_us, 360)
            self.assertEqual(
                sequences,
                {"CAM_A": 11, "CAM_B": 12, "CAM_C": 13, "CAM_D": 14},
            )

            metadata = json.loads((group_dir / "metadata.json").read_text())
            self.assertEqual(metadata["group_index"], 7)
            self.assertEqual(metadata["reference_device_timestamp_us"], 100_000)
            self.assertEqual(metadata["timestamp_span_us"], 360)

            for name, frame in frames.items():
                image_path = group_dir / f"{name}.jpg"
                self.assertEqual(image_path.read_bytes(), frame.getData())
                self.assertEqual(metadata["cameras"][name]["file"], image_path.name)
                self.assertEqual(
                    metadata["cameras"][name]["sequence"],
                    frame.getSequenceNum(),
                )
                self.assertEqual(metadata["cameras"][name]["width"], frame.getWidth())
                self.assertEqual(
                    metadata["cameras"][name]["height"],
                    frame.getHeight(),
                )

    def test_save_group_rejects_encoded_png(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            session_dir = Path(temporary_root) / "session"
            session_dir.mkdir()
            frames = {"CAM_A": FakeFrame(b"\xff\xd8only-jpeg\xff\xd9", 1, 100_000)}

            with self.assertRaisesRegex(ValueError, "encoded.*jpg|jpeg"):
                capture_4cam_sync.save_group(
                    session_dir,
                    1,
                    frames,
                    "png",
                    95,
                    encoded=True,
                )

            self.assertEqual(list(session_dir.iterdir()), [])

    def test_encoded_write_failure_removes_partial_group(self):
        with tempfile.TemporaryDirectory() as temporary_root:
            session_dir = Path(temporary_root) / "session"
            session_dir.mkdir()
            frames = {
                "CAM_A": FakeFrame(b"first-frame", 1, 100_000),
                "CAM_B": FailingDataFrame(b"unused", 2, 100_100),
            }

            with self.assertRaisesRegex(OSError, "simulated encoded-frame"):
                capture_4cam_sync.save_group(
                    session_dir,
                    1,
                    frames,
                    "jpg",
                    95,
                    encoded=True,
                )

            self.assertEqual(list(session_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
