import unittest

import numpy as np

from zephyr.augment import (
    AugmentConfig,
    apply_spatial,
    blur,
    homography,
    resample,
    warp,
    zoom,
)


def _dot(size=21, at=(10, 14)) -> np.ndarray:
    """One frame, one channel: a bright dot on a dark field."""
    block = np.zeros((1, 1, size, size), np.float32)
    block[0, 0, at[0], at[1]] = 255.0
    return block


def _centre(block: np.ndarray) -> tuple[float, float]:
    image = block[0, 0]
    ys, xs = np.indices(image.shape)
    return float((ys * image).sum() / image.sum()), float(
        (xs * image).sum() / image.sum()
    )


class ZoomTests(unittest.TestCase):
    def test_a_factor_of_one_leaves_the_block_alone(self):
        block = (
            np.random.default_rng(0).uniform(0, 255, (3, 2, 21, 21)).astype(np.float32)
        )
        np.testing.assert_allclose(zoom(block, 1.0), block, atol=1e-3)

    def test_zoom_moves_a_dot_away_from_the_centre(self):
        y, x = _centre(zoom(_dot(at=(10, 14)), 1.5))
        self.assertAlmostEqual(y, 10.0, places=1)
        self.assertAlmostEqual(x, 16.0, places=1)

    def test_edges_are_repeated_not_zero(self):
        block = np.full((1, 1, 21, 21), 90.0, np.float32)
        np.testing.assert_allclose(zoom(block, 0.9), block, atol=1e-3)


class RotationTests(unittest.TestCase):
    def test_a_quarter_turn_moves_a_dot_round_the_centre(self):
        # 4 px right of the centre (10, 10); cv2 turns counter-clockwise on screen
        y, x = _centre(zoom(_dot(at=(10, 14)), 1.0, angle=90.0))
        self.assertAlmostEqual(y, 6.0, places=1)
        self.assertAlmostEqual(x, 10.0, places=1)


class BlurTests(unittest.TestCase):
    def test_blur_keeps_the_mean_and_spreads_a_dot(self):
        frames = _dot()[:, 0]
        out = blur(frames, 1.0)
        self.assertAlmostEqual(float(out.sum()), 255.0, places=2)
        self.assertLess(float(out.max()), 255.0 / 4)
        np.testing.assert_array_equal(blur(frames, 0.0), frames)

    def test_apply_spatial_blurs_the_gray_frames(self):
        block = (
            np.random.default_rng(3).uniform(0, 255, (2, 1, 21, 21)).astype(np.float32)
        )
        out = apply_spatial(
            block.copy(), np.random.default_rng(4), AugmentConfig(blur=2.0)
        )
        self.assertLess(float(out.std()), float(block.std()))


class ApplySpatialTests(unittest.TestCase):
    def _block(self) -> np.ndarray:
        return (
            np.random.default_rng(1).uniform(0, 255, (4, 1, 21, 21)).astype(np.float32)
        )

    def test_off_by_default_and_draws_nothing_extra(self):
        base = AugmentConfig(shift_px=4, noise=2.0)
        again = AugmentConfig(shift_px=4, noise=2.0, scale=0.0, rotation=0.0, blur=0.0)
        a = apply_spatial(self._block(), np.random.default_rng(5), base)
        b = apply_spatial(self._block(), np.random.default_rng(5), again)
        np.testing.assert_array_equal(a, b)

    def test_enabled_by_scale_alone(self):
        self.assertFalse(AugmentConfig().enabled)
        self.assertTrue(AugmentConfig(scale=0.1).enabled)
        self.assertTrue(AugmentConfig(rotation=5.0).enabled)
        self.assertTrue(AugmentConfig(blur=0.5).enabled)

    def test_scale_changes_the_block_and_keeps_its_shape(self):
        out = apply_spatial(
            self._block(), np.random.default_rng(2), AugmentConfig(scale=0.2)
        )
        self.assertEqual(out.shape, (4, 1, 21, 21))
        self.assertFalse(np.allclose(out, self._block()))


class HomographyTests(unittest.TestCase):
    def test_identity_without_knobs(self):
        np.testing.assert_allclose(homography(21, 21), np.eye(3), atol=1e-12)

    def test_zoom_and_rotation_match_zoom(self):
        block = (
            np.random.default_rng(6).uniform(0, 255, (2, 1, 21, 21)).astype(np.float32)
        )
        np.testing.assert_allclose(
            warp(block, homography(21, 21, 1.2, 30.0)),
            zoom(block, 1.2, 30.0),
            atol=1e-2,
        )

    def test_shear_moves_a_dot_sideways_with_its_row(self):
        # 4 px below the centre (10, 10): an x shear of 45 degrees moves it 4 px in x
        y, x = _centre(warp(_dot(at=(14, 10)), homography(21, 21, shear=(45.0, 0.0))))
        self.assertAlmostEqual(y, 14.0, places=1)
        self.assertAlmostEqual(x, 14.0, places=1)

    def test_aspect_keeps_the_area(self):
        matrix = homography(21, 21, aspect=1.5)
        self.assertAlmostEqual(float(np.linalg.det(matrix[:2, :2])), 1.0, places=6)
        self.assertAlmostEqual(matrix[0, 0] / matrix[1, 1], 1.5, places=6)

    def test_corners_go_where_they_are_moved(self):
        corners = np.array([[2, 1], [-1, 2], [0, -2], [1, 0]], np.float64)
        matrix = homography(21, 21, corners=corners)
        square = np.array(
            [[0, 0, 1], [20, 0, 1], [20, 20, 1], [0, 20, 1]], np.float64
        )
        moved = (matrix @ square.T).T
        np.testing.assert_allclose(
            moved[:, :2] / moved[:, 2:], square[:, :2] + corners, atol=1e-4
        )


class NewKnobTests(unittest.TestCase):
    def _block(self) -> np.ndarray:
        return (
            np.random.default_rng(7).uniform(0, 255, (4, 1, 21, 21)).astype(np.float32)
        )

    def test_old_configs_draw_what_they_always_drew(self):
        # The new knobs off draw nothing, so the old augmentation is unchanged.
        old = AugmentConfig(
            shift_px=4, scale=0.1, rotation=5.0, brightness=0.15, noise=2.0
        )
        a = apply_spatial(self._block(), np.random.default_rng(8), old)
        rng = np.random.default_rng(8)
        factor, angle = rng.uniform(0.9, 1.1), rng.uniform(-5.0, 5.0)
        b = apply_spatial(
            zoom(self._block(), float(factor), float(angle)),
            rng,
            AugmentConfig(shift_px=4, brightness=0.15, noise=2.0),
        )
        np.testing.assert_allclose(a, b, atol=1e-4)

    def test_each_knob_enables_and_changes_the_block(self):
        for knob, value in {
            "shear": 15.0,
            "aspect": 0.3,
            "perspective": 0.1,
            "resample": 0.6,
            "illumination": 0.3,
        }.items():
            with self.subTest(knob=knob):
                config = AugmentConfig(**{knob: value})
                self.assertTrue(config.enabled)
                out = apply_spatial(self._block(), np.random.default_rng(9), config)
                self.assertEqual(out.shape, (4, 1, 21, 21))
                self.assertFalse(np.allclose(out, self._block()))

    def test_geometry_is_the_same_in_every_frame(self):
        # One frame repeated stays one frame repeated: one draw per window.
        block = np.repeat(self._block()[:1], 5, axis=0)
        config = AugmentConfig(
            scale=0.3,
            rotation=20.0,
            shear=10.0,
            aspect=0.2,
            perspective=0.1,
            shift_px=3,
            resample=0.5,
            illumination=0.2,
            brightness=0.1,
            contrast=0.1,
            blur=1.0,
        )
        out = apply_spatial(block, np.random.default_rng(10), config)
        for t in range(1, 5):
            np.testing.assert_allclose(out[t], out[0], atol=1e-4)

    def test_resample_helper(self):
        frames = self._block()[:, 0]
        np.testing.assert_array_equal(resample(frames, 1.0), frames)
        self.assertLess(float(resample(frames, 0.3).std()), float(frames.std()))


if __name__ == "__main__":
    unittest.main()
