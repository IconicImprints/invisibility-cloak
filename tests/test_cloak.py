from contextlib import ExitStack
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import invisibility_cloak as app


class CloakTests(unittest.TestCase):
    def test_red_across_hue_boundary(self):
        hsv = np.full((80, 80, 3), (179, 230, 160), np.uint8)
        hsv[:, 40:, 0] = 1
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertEqual(app.cloth_alpha(frame).min(), 1)
        hsv[:, :, 0] = 60
        self.assertEqual(app.cloth_alpha(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)).max(), 0)

    def test_red_replaced_other_colors_preserved(self):
        frame = np.zeros((80, 120, 3), np.uint8)
        frame[:, :40] = (0, 0, 220)
        frame[:, 40:80] = (0, 200, 0)
        frame[:, 80:] = (100, 100, 100)
        background = np.full_like(frame, (180, 40, 20))
        alpha = app.cloth_alpha(frame)
        output = app.composite(frame, background, alpha)
        np.testing.assert_array_equal(output[40, 20], background[40, 20])
        np.testing.assert_array_equal(output[40, 60:], frame[40, 60:])

    def test_cleanup_removes_speckle_and_feathers_edges(self):
        frame = np.zeros((80, 80, 3), np.uint8)
        frame[20:60, 20:60] = (0, 0, 220)
        frame[5, 5] = (0, 0, 220)
        alpha = app.cloth_alpha(frame)
        self.assertEqual(alpha[5, 5], 0)
        self.assertEqual(alpha[40, 40], 1)
        self.assertTrue(np.any((alpha > 0) & (alpha < 1)))
        self.assertTrue(np.isfinite(alpha).all())

    def test_outline_box_from_face_scales_and_offsets(self):
        face = np.array([100, 50, 200, 200], np.float32)
        box = app.outline_box_from_face(face, np.array([1.5, 1.4]),
                                        np.array([0.0, -0.1]))
        np.testing.assert_allclose(box, [50, -10, 300, 280], atol=1e-5)

    def test_map_points_box_moves_and_scales(self):
        points = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32)
        mapped = app.map_points_box(points, np.array([0, 0, 10, 10]),
                                    np.array([100, 50, 20, 20]))
        np.testing.assert_allclose(
            mapped, [[100, 50], [120, 50], [120, 70], [100, 70]], atol=1e-5)

    def test_closed_contour_smoothing_rounds_corners(self):
        points = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32)
        smoothed = app.smooth_closed_points(points, passes=1)
        np.testing.assert_allclose(smoothed[1], [7.5, 2.5], atol=1e-5)
        self.assertEqual(smoothed.shape, points.shape)

    def test_composite_blend_and_shape_validation(self):
        frame = np.zeros((4, 4, 3), np.uint8)
        background = np.full_like(frame, 200)
        output = app.composite(frame, background, np.full((4, 4), 0.25))
        np.testing.assert_array_equal(output, np.full_like(frame, 50))
        with self.assertRaises(ValueError):
            app.composite(frame, background[:2], np.zeros((4, 4)))

    def test_countdown_median_and_recapture(self):
        capture = app.BackgroundCapture(countdown=2, samples=3)
        frame = np.full((4, 4, 3), 40, np.uint8)
        capture.start(10)
        self.assertFalse(capture.update(frame, 11.9))
        self.assertEqual(len(capture.frames), 0)
        self.assertFalse(capture.update(frame, 12))
        self.assertFalse(capture.update(np.full_like(frame, 255), 12.1))
        self.assertTrue(capture.update(frame, 12.2))
        np.testing.assert_array_equal(capture.background, frame)
        self.assertFalse(capture.active)
        self.assertEqual(len(capture.frames), 0)
        capture.start(20)
        capture.update(np.zeros_like(frame), 22)
        capture.start(23)
        self.assertEqual(len(capture.frames), 0)
        np.testing.assert_array_equal(capture.background, frame)

    def test_capture_owns_frames_and_handles_shape_change(self):
        capture = app.BackgroundCapture(countdown=0, samples=2)
        capture.start(0)
        frame = np.full((4, 4, 3), 50, np.uint8)
        capture.update(frame, 0)
        frame[:] = 0
        np.testing.assert_array_equal(capture.frames[0], np.full_like(frame, 50))
        larger = np.full((8, 8, 3), 80, np.uint8)
        self.assertFalse(capture.update(larger, 1))
        self.assertTrue(capture.update(larger, 2))
        np.testing.assert_array_equal(capture.background, larger)

    def test_red_felt_preserved_while_peach_and_pink_are_rejected(self):
        # Peach and pink examples previously passed the broader red preset.
        examples = [(5, 130, 240, False), (10, 180, 220, False),
                    (0, 185, 180, False), (177, 190, 180, False),
                    (5, 230, 180, False), (173, 230, 180, False),
                    (177, 120, 240, False), (168, 220, 220, False),
                    (0, 240, 210, True), (177, 236, 148, True),
                    (178, 216, 45, True), (0, 255, 20, False)]
        for hue, sat, value, expected in examples:
            with self.subTest(hue=hue, saturation=sat, value=value):
                frame = cv2.cvtColor(np.full((100, 100, 3), (hue, sat, value), np.uint8),
                                     cv2.COLOR_HSV2BGR)
                self.assertEqual(bool(app.cloth_alpha(frame)[50, 50]), expected)


class AppTests(unittest.TestCase):
    def setup_app(self, stack):
        camera = stack.enter_context(patch.object(cv2, "VideoCapture")).return_value
        camera.isOpened.return_value = True
        frame = np.full((120, 160, 3), (100, 40, 20), np.uint8)
        frame[:, :80] = (30, 20, 10)
        camera.read.return_value = (True, frame)
        for name in ("namedWindow", "resizeWindow", "destroyWindow", "setMouseCallback"):
            stack.enter_context(patch.object(cv2, name))
        stack.enter_context(patch.object(app, "chip"))
        show = stack.enter_context(patch.object(cv2, "imshow"))
        destroy = stack.enter_context(patch.object(cv2, "destroyAllWindows"))
        keys = stack.enter_context(patch.object(cv2, "waitKey", return_value=ord("q")))
        stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
        return camera, frame, show, destroy, keys

    def test_self_test_never_opens_camera(self):
        with patch.object(cv2, "VideoCapture") as camera:
            self.assertEqual(app.run(["--self-test"]), 0)
            camera.assert_not_called()

    def test_real_loop_captures_clean_mirrored_background(self):
        with ExitStack() as stack:
            camera, frame, show, destroy, keys = self.setup_app(stack)
            keys.side_effect = [ord("b"), -1, ord("q")]
            blend = stack.enter_context(patch.object(app, "composite", wraps=app.composite))
            self.assertEqual(app.run(["--countdown", "0", "--samples", "1"]), 0)
            self.assertEqual(blend.call_count, 3)
            np.testing.assert_array_equal(blend.call_args.args[1], cv2.flip(frame, 1))
            np.testing.assert_array_equal(show.call_args.args[1], cv2.flip(frame, 1))
            camera.release.assert_called_once()
            destroy.assert_called_once()

    def test_automatic_setup_and_default_red_without_setup_keys(self):
        with ExitStack() as stack:
            camera, background, show, destroy, keys = self.setup_app(stack)
            cloth = cv2.cvtColor(np.full_like(background, (179, 230, 160)), cv2.COLOR_HSV2BGR)
            camera.read.side_effect = [(True, background), (True, cloth)]
            keys.side_effect = [-1, ord("q")]
            blend = stack.enter_context(patch.object(app, "composite", wraps=app.composite))
            self.assertEqual(app.run(["--detect", "cloth", "--countdown", "0",
                                      "--samples", "1"]), 0)
            self.assertEqual(blend.call_count, 2)
            np.testing.assert_array_equal(blend.call_args.args[1], cv2.flip(background, 1))
            self.assertEqual(blend.call_args.args[2].min(), 1)

    def test_mask_toggle_shows_mask_and_closes_window(self):
        with ExitStack() as stack:
            camera, frame, show, destroy, keys = self.setup_app(stack)
            keys.side_effect = [ord("m"), ord("m"), ord("q")]
            self.assertEqual(app.run(["--countdown", "0", "--samples", "1"]), 0)
            masks = [call.args[1] for call in show.call_args_list if call.args[0] == app.MASK]
            self.assertTrue(masks)
            np.testing.assert_array_equal(masks[0], (app.cloth_alpha(cv2.flip(frame, 1)) * 255).astype(np.uint8))
            cv2.destroyWindow.assert_called_once_with(app.MASK)

    def test_escape_and_window_close_release_camera(self):
        for key, visible in [(27, 1), (-1, 0)]:
            with self.subTest(key=key), ExitStack() as stack:
                camera, frame, show, destroy, keys = self.setup_app(stack)
                keys.return_value = key
                cv2.getWindowProperty.return_value = visible
                self.assertEqual(app.run([]), 0)
                camera.release.assert_called_once()
                destroy.assert_called_once()

    def test_camera_errors_release_resources(self):
        for failure in ("open", "read", "processing"):
            with self.subTest(failure=failure), ExitStack() as stack:
                camera, frame, show, destroy, keys = self.setup_app(stack)
                if failure == "open":
                    camera.isOpened.return_value = False
                elif failure == "read":
                    camera.read.return_value = (False, None)
                else:
                    stack.enter_context(patch.object(app, "cloth_alpha", side_effect=RuntimeError("test error")))
                run_args = ["--detect", "cloth"] if failure == "processing" else []
                self.assertEqual(app.run(run_args), 1)
                camera.release.assert_called_once()
                destroy.assert_called_once()

    def test_invalid_capture_settings(self):
        for args in (["--samples", "0"], ["--countdown", "nan"], ["--width", "0"]):
            with self.subTest(args=args), patch.object(cv2, "VideoCapture") as camera:
                with self.assertRaises(SystemExit) as error:
                    app.run(args)
                self.assertEqual(error.exception.code, 2)
                camera.assert_not_called()


if __name__ == "__main__":
    unittest.main()
