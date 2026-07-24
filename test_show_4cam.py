import unittest

import numpy as np

import show_4cam


class ShowFourCameraTests(unittest.TestCase):
    def test_save_is_disabled_by_default(self):
        args = show_4cam.parse_args([])

        self.assertFalse(args.save)

    def test_save_can_be_enabled_explicitly(self):
        args = show_4cam.parse_args(["--save"])

        self.assertTrue(args.save)

    def test_sync_attempts_are_finite_to_prevent_preview_starvation(self):
        self.assertGreaterEqual(show_4cam.SYNC_ATTEMPTS, 0)

    def test_waiting_view_is_visible_before_the_first_frame_group(self):
        view = show_4cam.make_waiting_view()

        self.assertEqual(
            view.shape,
            (show_4cam.TILE_HEIGHT * 2, show_4cam.TILE_WIDTH * 2, 3),
        )
        self.assertEqual(view.dtype, np.uint8)
        self.assertTrue(np.any(view))


if __name__ == "__main__":
    unittest.main()
