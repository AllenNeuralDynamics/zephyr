"""The pooled branch: shapes, alignment, which head reads it, default unchanged."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from zephyr.config import TrainParams
from zephyr.evaluate import load_checkpoint
from zephyr.model import BreathingNet, PooledBranch, TemporalNet
from zephyr.train import ZEPHYR


class PooledBranchTests(unittest.TestCase):
    def test_keeps_the_sequence_length_for_any_factor(self):
        for factor in (2, 3, 4, 5):
            branch = PooledBranch(8, factor).eval()
            for t in (37, 40, 64):
                self.assertEqual(branch(torch.randn(2, 8, t)).shape, (2, 8, t))

    def test_adds_no_lag(self):
        # Identity body, flat upsampling kernel, identity norms: an impulse comes
        # back centred on the frames its pooled sample averaged.
        for factor in (2, 3, 4):
            branch = PooledBranch(1, factor).eval()
            with torch.no_grad():
                branch.body[0].weight.zero_()
                branch.body[0].weight[0, 0, 1] = 1.0
                branch.up[0].weight.fill_(1.0)
            for module in (branch.body, branch.up):
                module[1] = nn.Identity()
                module[2] = nn.Identity()
            x = torch.zeros(1, 1, 60)
            cell = 5 * factor
            x[0, 0, cell : cell + factor] = 1.0
            y = branch(x)[0, 0].detach().numpy()
            centre = (np.arange(60) * y).sum() / y.sum()
            self.assertAlmostEqual(centre, cell + (factor - 1) / 2, places=4)

    def test_refuses_a_factor_below_two(self):
        with self.assertRaises(ValueError):
            PooledBranch(8, 1)


class TemporalNetTests(unittest.TestCase):
    def test_default_network_has_no_branch(self):
        keys = TemporalNet(16).state_dict().keys()
        self.assertFalse(any(k.startswith("signal_branch") for k in keys))

    def test_onset_head_does_not_read_the_branch(self):
        net = TemporalNet(16, channels=8, signal_pool=2).eval()
        x = torch.randn(1, 50, 16)
        _, onset = net(x)
        with torch.no_grad():
            for p in net.signal_branch.parameters():
                p.add_(1.0)
        signal_after, onset_after = net(x)
        torch.testing.assert_close(onset, onset_after)
        self.assertEqual(signal_after.shape, (1, 50))

    def test_pooled_and_both_onset_heads_read_the_branch(self):
        x = torch.randn(1, 50, 16)
        for onset_input, width in (("pooled", 8), ("both", 16)):
            net = TemporalNet(
                16, channels=8, signal_pool=2, onset_input=onset_input
            ).eval()
            self.assertEqual(net.onset_head.in_channels, width)
            _, onset = net(x)
            with torch.no_grad():
                for p in net.signal_branch.parameters():
                    p.add_(1.0)
            _, onset_after = net(x)
            self.assertFalse(torch.allclose(onset, onset_after))
            self.assertEqual(onset_after.shape, (1, 50))

    def test_onset_input_needs_the_branch(self):
        with self.assertRaises(ValueError):
            TemporalNet(16, onset_input="both")

    def test_branch_widens_the_receptive_field(self):
        self.assertGreater(
            TemporalNet(16, signal_pool=4).receptive_field,
            TemporalNet(16).receptive_field,
        )


class SignalPoolPlumbingTests(unittest.TestCase):
    def test_default_is_off_and_not_recorded(self):
        params = TrainParams()
        self.assertEqual(params.signal_pool, 1)
        self.assertEqual(ZEPHYR.kwargs(params), {})

    def test_a_non_positive_pool_is_an_error(self):
        with self.assertRaises(ValueError):
            TrainParams(signal_pool=0)

    def test_onset_input_without_the_branch_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "needs signal_pool > 1"):
            TrainParams(onset_input="pooled")
        with self.assertRaises(ValueError):
            TrainParams(signal_pool=2, onset_input="smoothed")

    def test_checkpoint_rebuilds_the_branch(self):
        params = TrainParams(signal_pool=2, onset_input="both")
        kwargs = ZEPHYR.kwargs(params)
        self.assertEqual(kwargs, {"signal_pool": 2, "onset_input": "both"})
        model = ZEPHYR.build(params, 0.0, 1.0, **kwargs)
        state = {
            "model": model.state_dict(),
            "mean": 0.0,
            "std": 1.0,
            "arch": "zephyr",
            "arch_kwargs": kwargs,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            torch.save(state, path)
            loaded, *_ = load_checkpoint(path, torch.device("cpu"))
        self.assertIsInstance(loaded, BreathingNet)
        self.assertIsNotNone(loaded.temporal.signal_branch)
        self.assertEqual(loaded.temporal.onset_input, "both")


def _frames(t=9, size=32, seed=0) -> torch.Tensor:
    return torch.randn(
        2, t, 1, size, size, generator=torch.Generator().manual_seed(seed)
    )


class TemporalKernelTests(unittest.TestCase):
    def test_default_encoder_is_per_frame_with_its_old_keys(self):
        model = BreathingNet()
        self.assertIsNone(model.encoder.stem)
        self.assertFalse(any("stem" in k for k in model.state_dict()))
        self.assertEqual(
            model.state_dict()["encoder.trunk.0.weight"].shape, (32, 1, 5, 5)
        )
        self.assertEqual(ZEPHYR.kwargs(TrainParams()), {})

    def test_the_stem_sees_neighbouring_frames_and_only_them(self):
        for kernel, reach in ((1, 0), (3, 1), (5, 2)):
            model = BreathingNet(temporal_kernel=kernel).eval()
            x = _frames()
            changed = x.clone()
            changed[:, 4] += 1.0  # one frame changes
            with torch.no_grad():
                moved = (model.encode(changed) - model.encode(x)).abs().amax(dim=(0, 2))
            touched = sorted(int(i) for i in torch.nonzero(moved > 1e-6))
            self.assertEqual(touched, list(range(4 - reach, 5 + reach)), kernel)

    def test_chunks_give_the_same_embeddings_as_one_pass(self):
        model = BreathingNet(temporal_kernel=3).eval()
        x = _frames(t=11)
        with torch.no_grad():
            whole = model.encode(x)
            for chunk in (2, 6, 7, 100):
                torch.testing.assert_close(model.encode(x, chunk=chunk), whole)

    def test_even_kernels_are_refused(self):
        with self.assertRaisesRegex(ValueError, "odd"):
            TrainParams(temporal_kernel=2)
        with self.assertRaisesRegex(ValueError, "odd"):
            BreathingNet(temporal_kernel=4)

    def test_checkpoint_rebuilds_the_stem(self):
        params = TrainParams(temporal_kernel=3)
        kwargs = ZEPHYR.kwargs(params)
        self.assertEqual(kwargs, {"temporal_kernel": 3})
        model = ZEPHYR.build(params, 0.0, 1.0, **kwargs)
        state = {
            "model": model.state_dict(),
            "mean": 0.0,
            "std": 1.0,
            "arch": "zephyr",
            "arch_kwargs": kwargs,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            torch.save(state, path)
            loaded, *_ = load_checkpoint(path, torch.device("cpu"))
        self.assertEqual(loaded.encoder.temporal_kernel, 3)
        self.assertIsNotNone(loaded.encoder.stem)


class ViewInvarianceKnobTests(unittest.TestCase):
    def test_defaults_keep_the_paper_network_and_are_not_recorded(self):
        model = BreathingNet()
        self.assertEqual(model.encoder.spatial_pool, "grid")
        self.assertFalse(model.center_input)
        self.assertEqual(model.state_dict()["encoder.head.2.weight"].shape, (128, 512))
        self.assertEqual(ZEPHYR.kwargs(TrainParams()), {})

    def test_global_pools_read_one_vector_per_channel(self):
        for pool, width in (("avg", 128), ("avgmax", 256)):
            model = BreathingNet(spatial_pool=pool).eval()
            self.assertEqual(
                model.state_dict()["encoder.head.2.weight"].shape, (128, width)
            )
            with torch.no_grad():
                self.assertEqual(model.encode(_frames()).shape, (2, 9, 128))

    def test_global_pools_ignore_where_the_pattern_is(self):
        # A pattern moved within the crop (circularly, so no content leaves it) gives
        # the same trunk map shifted, so a pool over the whole map gives the same
        # embedding; the 2 x 2 grid does not.
        x = torch.zeros(1, 1, 1, 32, 32)
        x[..., 4:12, 4:12] = 1.0
        moved = torch.roll(x, shifts=(16, 16), dims=(-2, -1))
        for pool, same in (("avg", True), ("avgmax", True), ("grid", False)):
            torch.manual_seed(0)
            encoder = BreathingNet(spatial_pool=pool).encoder.eval()
            for m in encoder.modules():
                if isinstance(m, nn.Conv2d):
                    m.padding_mode = "circular"
            with torch.no_grad():
                a, b = encoder.encode_sequence(x), encoder.encode_sequence(moved)
            self.assertEqual(torch.allclose(a, b, atol=1e-5), same, pool)

    def test_unknown_pools_are_refused(self):
        with self.assertRaises(ValueError):
            BreathingNet(spatial_pool="max")
        with self.assertRaises(ValueError):
            TrainParams(spatial_pool="max")

    def test_centering_ignores_each_pixels_static_level(self):
        model = BreathingNet(center_input=True).eval()
        x = _frames()
        offset = torch.randn(1, 1, 1, 32, 32)  # a static image added to every frame
        with torch.no_grad():
            torch.testing.assert_close(model.encode(x + offset), model.encode(x))
        plain = BreathingNet().eval()
        with torch.no_grad():
            self.assertFalse(torch.allclose(plain.encode(x + offset), plain.encode(x)))

    def test_checkpoint_rebuilds_both_knobs(self):
        params = TrainParams(spatial_pool="avgmax", center_input=True)
        kwargs = ZEPHYR.kwargs(params)
        self.assertEqual(kwargs, {"spatial_pool": "avgmax", "center_input": True})
        model = ZEPHYR.build(params, 0.0, 1.0, **kwargs)
        state = {
            "model": model.state_dict(),
            "mean": 0.0,
            "std": 1.0,
            "arch": "zephyr",
            "arch_kwargs": kwargs,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            torch.save(state, path)
            loaded, *_ = load_checkpoint(path, torch.device("cpu"))
        self.assertEqual(loaded.encoder.spatial_pool, "avgmax")
        self.assertTrue(loaded.center_input)


class EmbeddingBottleneckTests(unittest.TestCase):
    def test_default_width_is_not_recorded(self):
        self.assertEqual(TrainParams().embed, 128)
        self.assertEqual(ZEPHYR.kwargs(TrainParams()), {})

    def test_narrow_embedding_reaches_the_tcn(self):
        params = TrainParams(embed=16)
        kwargs = ZEPHYR.kwargs(params)
        self.assertEqual(kwargs, {"embed": 16})
        model = ZEPHYR.build(params, 0.0, 1.0, **kwargs).eval()
        with torch.no_grad():
            self.assertEqual(model.encode(_frames()).shape, (2, 9, 16))
        self.assertEqual(model.state_dict()["encoder.head.2.weight"].shape, (16, 512))

    def test_a_non_positive_width_is_an_error(self):
        with self.assertRaises(ValueError):
            TrainParams(embed=0)

    def test_checkpoint_rebuilds_the_width(self):
        params = TrainParams(embed=16)
        kwargs = ZEPHYR.kwargs(params)
        model = ZEPHYR.build(params, 0.0, 1.0, **kwargs)
        state = {
            "model": model.state_dict(),
            "mean": 0.0,
            "std": 1.0,
            "arch": "zephyr",
            "arch_kwargs": kwargs,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            torch.save(state, path)
            loaded, *_ = load_checkpoint(path, torch.device("cpu"))
        self.assertEqual(loaded.encoder.embed, 16)


class MotionOrbitNormTests(unittest.TestCase):
    def test_defaults_are_off_and_not_recorded(self):
        model = BreathingNet()
        self.assertFalse(model.input_diff or model.orbit_pool or model.embed_norm)
        self.assertEqual(ZEPHYR.kwargs(TrainParams()), {})

    def test_input_diff_ignores_a_static_image_and_zeroes_the_first_frame(self):
        model = BreathingNet(input_diff=True).eval()
        x = _frames()
        offset = torch.randn(1, 1, 1, 32, 32)
        with torch.no_grad():
            torch.testing.assert_close(model.encode(x + offset), model.encode(x))
            first = model.encoder.encode_sequence(torch.zeros_like(x[:, :1]))
            torch.testing.assert_close(model.encode(x)[:, :1], first)

    def test_orbit_pool_ignores_turning_and_mirroring_the_crop(self):
        torch.manual_seed(0)
        model = BreathingNet(orbit_pool=True, widths=(8, 8, 8, 8)).eval()
        x = _frames()
        with torch.no_grad():
            base = model.encode(x)
            for moved in (torch.rot90(x, 1, (-2, -1)), x.flip(-1), x.flip(-2)):
                torch.testing.assert_close(model.encode(moved), base, atol=1e-5, rtol=0)
        plain = BreathingNet(widths=(8, 8, 8, 8)).eval()
        with torch.no_grad():
            self.assertFalse(torch.allclose(plain.encode(x.flip(-1)), plain.encode(x)))

    def test_orbit_pool_trains_with_gradients(self):
        model = BreathingNet(orbit_pool=True, widths=(8, 8, 8, 8)).train()
        model.encode(_frames()).sum().backward()
        self.assertIsNotNone(model.encoder.trunk[0].weight.grad)

    def test_orbit_pool_refuses_a_non_square_crop(self):
        with self.assertRaises(ValueError):
            BreathingNet(orbit_pool=True).encode(torch.zeros(1, 3, 1, 32, 48))

    def test_embed_norm_standardizes_what_the_tcn_reads(self):
        model = BreathingNet(embed_norm=True).eval()
        seen = []
        model.temporal.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
        t = torch.arange(9.0).expand(2, -1)
        with torch.no_grad():
            model(_frames(), t, t)
        e = seen[0]
        torch.testing.assert_close(e.mean(1), torch.zeros(2, 128), atol=1e-5, rtol=0)
        constant = e.std(1) < 1e-3  # a channel that never changes stays at 0
        torch.testing.assert_close(
            e.std(1)[~constant], torch.ones(2, 128)[~constant], atol=0.05, rtol=0
        )

    def test_checkpoint_rebuilds_every_option(self):
        params = TrainParams(
            input_diff=True, orbit_pool=True, embed_norm=True, widths=(16, 32, 48, 64)
        )
        kwargs = ZEPHYR.kwargs(params)
        self.assertEqual(
            kwargs,
            {
                "input_diff": True,
                "orbit_pool": True,
                "embed_norm": True,
                "widths": [16, 32, 48, 64],
            },
        )
        model = ZEPHYR.build(params, 0.0, 1.0, **kwargs)
        state = {
            "model": model.state_dict(),
            "mean": 0.0,
            "std": 1.0,
            "arch": "zephyr",
            "arch_kwargs": kwargs,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            torch.save(state, path)
            loaded, *_ = load_checkpoint(path, torch.device("cpu"))
        self.assertTrue(loaded.input_diff and loaded.orbit_pool and loaded.embed_norm)
        self.assertEqual(loaded.state_dict()["encoder.trunk.0.weight"].shape[0], 16)


if __name__ == "__main__":
    unittest.main()
