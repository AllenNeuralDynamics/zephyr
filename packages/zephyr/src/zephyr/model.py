"""CNN frame encoder + dilated TCN sequence decoder.

``FrameEncoder`` runs on each gray frame (a ``temporal_kernel > 1`` first layer spans
that many neighbours); ``TemporalNet`` sees only the vector sequence, with dilated
convolutions for a wide receptive field in few layers. The encoder runs on the *selection* grid and the TCN on the 60 Hz *output* grid, joined
by :func:`resample_embeddings` using real frame timestamps. Non-causal on purpose:
inference is offline on complete clips, so padding is symmetric.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

SPATIAL_POOLS = ("grid", "avg", "avgmax")
"""The frame encoder's final pooling (:class:`FrameEncoder`'s *spatial_pool*)."""


class GlobalAvgMaxPool(nn.Module):
    """(N, C, H, W) -> (N, 2C, 1, 1): the average and the max over the whole map."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [x.mean((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)], 1
        )


class FrameEncoder(nn.Module):
    """Encode one gray crop to an *embed*-dimensional vector.

    Downsamples by 2 at every stage.  The final pooling keeps a small spatial
    grid rather than collapsing to a single vector: a global average would let
    opposite-signed motion in different parts of the crop cancel out, which
    would destroy directional information the loss needs.

    With *temporal_kernel* > 1 (odd) the first stage is a 3D convolution over that
    many neighbouring frames (``stem``), so the encoder sees pixel-level change
    between frames itself; the later stages stay per frame.  Sequences go through
    :meth:`encode_sequence`.

    *spatial_pool* picks that final pooling: ``grid`` (the default, a *pool* x *pool*
    average grid whose cells are read by position) or one that ignores position:
    ``avg`` (average over the whole map) or ``avgmax`` (average and max over the whole
    map, concatenated), so a camera that moves the anatomy within the crop does not
    change which weights read it.
    """

    def __init__(
        self,
        widths: tuple[int, ...] = (32, 64, 96, 128),
        embed: int = 128,
        pool: int = 2,
        dropout: float = 0.0,
        temporal_kernel: int = 1,
        spatial_pool: str = "grid",
    ) -> None:
        super().__init__()
        if spatial_pool not in SPATIAL_POOLS:
            raise ValueError(f"unknown spatial_pool {spatial_pool!r}")
        if temporal_kernel < 1 or temporal_kernel % 2 == 0:
            raise ValueError(
                f"temporal_kernel must be odd and >= 1, got {temporal_kernel}"
            )
        self.temporal_kernel = temporal_kernel
        # Only built when used, so a per-frame encoder keeps its parameters (and
        # checkpoint keys) exactly as before the option existed.
        self.stem = None
        if temporal_kernel > 1:
            self.stem = nn.Sequential(
                nn.Conv3d(
                    1,
                    widths[0],
                    (temporal_kernel, 5, 5),
                    stride=(1, 2, 2),
                    padding=(temporal_kernel // 2, 2, 2),
                    bias=False,
                ),
                nn.BatchNorm3d(widths[0]),
                nn.GELU(),
            )
        layers: list[nn.Module] = []
        prev = 1 if self.stem is None else widths[0]
        for i, width in enumerate(widths):
            if i == 0 and self.stem is not None:
                continue
            kernel = 5 if i == 0 else 3
            layers += [
                nn.Conv2d(
                    prev, width, kernel, stride=2, padding=kernel // 2, bias=False
                ),
                nn.BatchNorm2d(width),
                nn.GELU(),
            ]
            prev = width
        self.trunk = nn.Sequential(*layers)
        self.spatial_pool = spatial_pool
        self.pool = {
            "grid": lambda: nn.AdaptiveAvgPool2d(pool),
            "avg": lambda: nn.AdaptiveAvgPool2d(1),
            "avgmax": GlobalAvgMaxPool,
        }[spatial_pool]()
        pooled = {"grid": prev * pool * pool, "avg": prev, "avgmax": 2 * prev}[
            spatial_pool
        ]
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(pooled, embed),
            nn.GELU(),
        )
        self.embed = embed

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """(N, 1, H, W) -> (N, embed): frames, or the stem's output for them."""
        return self.head(self.pool(self.trunk(frames)))

    def encode_sequence(
        self, features: torch.Tensor, chunk: int | None = None
    ) -> torch.Tensor:
        """(B, T, 1, H, W) -> (B, T, embed).

        *chunk* bounds how many frames go through the network at once.  Chunks of
        the stem overlap by ``temporal_kernel // 2`` frames, so the result is the
        same as one pass: zero padding in time happens only at the sequence ends.
        """
        b, t = features.shape[:2]
        if self.stem is None:
            flat = features.reshape(b * t, *features.shape[2:])
            parts = [flat] if chunk is None else torch.split(flat, chunk)
            return torch.cat([self(part) for part in parts]).view(b, t, -1)

        x = features.transpose(1, 2)  # B, C, T, H, W
        step = t if chunk is None else max(1, chunk // b)
        halo = self.temporal_kernel // 2
        out = []
        for start in range(0, t, step):
            lo, hi = max(0, start - halo), min(t, start + step + halo)
            keep = slice(start - lo, start - lo + min(step, t - start))
            stem = self.stem(x[:, :, lo:hi])[:, :, keep]  # B, W0, t', h, w
            frames = stem.transpose(1, 2).reshape(-1, stem.shape[1], *stem.shape[3:])
            out.append(self(frames).view(b, -1, self.embed))
        return torch.cat(out, dim=1)


def resample_embeddings(
    embeddings: torch.Tensor, t_in: torch.Tensor, t_out: torch.Tensor
) -> torch.Tensor:
    """``(B, T_in, E)`` sampled at *t_in* -> ``(B, T_out, E)`` at *t_out*.

    Linear interpolation; targets outside the input span clamp rather than
    extrapolate. Both time arrays must be relative to the window (not absolute
    clip time), for float32 precision.
    """
    n_in = embeddings.shape[1]
    if n_in < 2:
        raise ValueError("resampling needs at least two input samples")

    right = torch.searchsorted(t_in.contiguous(), t_out.contiguous()).clamp(1, n_in - 1)
    left = right - 1
    t0 = t_in.gather(1, left)
    t1 = t_in.gather(1, right)
    # clamp_min guards a repeated timestamp; clamp(0, 1) turns what would be
    # extrapolation at the edges into a hold.
    weight = ((t_out - t0) / (t1 - t0).clamp_min(1e-9)).clamp(0.0, 1.0).unsqueeze(-1)

    embed = embeddings.shape[-1]
    low = embeddings.gather(1, left.unsqueeze(-1).expand(-1, -1, embed))
    high = embeddings.gather(1, right.unsqueeze(-1).expand(-1, -1, embed))
    return low + (high - low) * weight


class ResidualBlock(nn.Module):
    """Two dilated non-causal convolutions with a residual connection."""

    def __init__(
        self, channels: int, dilation: int, kernel: int = 3, dropout: float = 0.1
    ) -> None:
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.body = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel,
                dilation=dilation,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                channels,
                channels,
                kernel,
                dilation=dilation,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))


class PooledBranch(nn.Module):
    """Re-derive features at ``1 / factor`` of the frame rate, then return to it.

    The encoder sees each frame alone, so its estimation noise is independent from
    frame to frame and the correlation loss barely notices it.  Averaging over
    *factor* frames removes that noise; a stride-*factor* transposed convolution
    brings the sequence back with a smooth learned kernel.  The upsampling kernel
    of each pooled sample is centred on the frames it averaged, so the branch adds
    no lag.
    """

    def __init__(self, channels: int, factor: int, kernel: int = 3) -> None:
        super().__init__()
        if factor < 2:
            raise ValueError(f"pooling factor must be at least 2, got {factor}")
        self.factor = factor
        self.pool = nn.AvgPool1d(factor, factor)
        self.body = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        # Kernel 2k (even k) or 2k - 1 (odd k) with padding k // 2 gives exactly
        # k outputs per pooled sample, centred on the frames that sample averaged.
        self.up = nn.Sequential(
            nn.ConvTranspose1d(
                channels,
                channels,
                2 * factor - factor % 2,
                stride=factor,
                padding=factor // 2,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )

    @property
    def receptive_field(self) -> int:
        """Extra output frames the branch adds to the trunk's span (an upper bound)."""
        return 5 * self.factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T) -> (B, C, T)."""
        t = x.shape[-1]
        pad = (-t) % self.factor
        if pad:
            x = F.pad(x, (0, pad), mode="replicate")
        return self.up(self.body(self.pool(x)))[..., :t]


class TemporalNet(nn.Module):
    """Dilated residual stack over the frame-embedding sequence.

    With ``signal_pool > 1`` the signal head reads the stack's output through a
    :class:`PooledBranch`.  *onset_input* says what the onset head reads: the
    full-rate output (``full``), the branch's (``pooled``), or both concatenated
    (``both``), so it can take timing from one and stability from the other.  With
    *phase_head* a third head reads the same input as the onset head and returns the
    breath phase as an unnormalised ``(sin, cos)`` pair, a training signal only.
    """

    def __init__(
        self,
        embed: int,
        channels: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        kernel: int = 3,
        dropout: float = 0.1,
        signal_pool: int = 1,
        onset_input: str = "full",
        phase_head: bool = False,
    ) -> None:
        super().__init__()
        if onset_input not in ("full", "pooled", "both"):
            raise ValueError(f"unknown onset_input {onset_input!r}")
        if onset_input != "full" and signal_pool < 2:
            raise ValueError(f"onset_input {onset_input!r} needs signal_pool > 1")
        self.onset_input = onset_input
        self.project = nn.Conv1d(embed, channels, 1)
        self.blocks = nn.Sequential(
            *[ResidualBlock(channels, d, kernel, dropout) for d in dilations]
        )
        # Only built when used, so a signal_pool = 1 network has exactly the
        # parameters (and checkpoint keys) it had before the option existed.
        self.signal_branch = (
            PooledBranch(channels, signal_pool) if signal_pool > 1 else None
        )
        self.signal_head = nn.Conv1d(channels, 1, 1)
        onset_width = 2 * channels if onset_input == "both" else channels
        self.onset_head = nn.Conv1d(onset_width, 1, 1)
        # Only built when used, like the branch: a network without it keeps its keys.
        self.phase_head = nn.Conv1d(onset_width, 2, 1) if phase_head else None
        self.kernel = kernel
        self.dilations = dilations

    @property
    def receptive_field(self) -> int:
        """Output-frame span each prediction depends on."""
        trunk = 1 + 2 * (self.kernel - 1) * sum(self.dilations)
        if self.signal_branch is None:
            return trunk
        return trunk + self.signal_branch.receptive_field

    def forward(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """(B, T, embed) -> signal (B, T) and onset logits (B, T), then the phase
        (B, T, 2) as ``(sin, cos)`` when the network has a phase head."""
        x = self.blocks(self.project(embeddings.transpose(1, 2)))
        s = x if self.signal_branch is None else self.signal_branch(x)
        o = {"full": x, "pooled": s, "both": torch.cat([x, s], dim=1)}[self.onset_input]
        out = (self.signal_head(s).squeeze(1), self.onset_head(o).squeeze(1))
        if self.phase_head is None:
            return out
        return (*out, self.phase_head(o).transpose(1, 2))


def orbit(features: torch.Tensor) -> torch.Tensor:
    """(B, T, C, H, W) -> (8B, T, C, H, W): the frames under each of the 8 rotations by
    90 degrees and mirrorings of a square crop, stacked along the batch."""
    if features.shape[-1] != features.shape[-2]:
        raise ValueError(
            f"orbit_pool needs square crops, got {tuple(features.shape[-2:])}"
        )
    turns = [torch.rot90(features, k, dims=(-2, -1)) for k in range(4)]
    return torch.cat([*turns, *[t.flip(-1) for t in turns]])


class BreathingNet(nn.Module):
    """The full model: per-frame CNN on gray frames (optionally a 3D first layer), then
    TCN. *spatial_pool* is the encoder's final pooling (:class:`FrameEncoder`);
    *center_input* subtracts each pixel's mean over the window before encoding;
    *input_diff* encodes the change from the previous frame instead of the frame;
    *orbit_pool* averages the embeddings of the 8 rotations and mirrorings of the crop;
    *embed_norm* standardizes each embedding channel over the window before the TCN."""

    def __init__(
        self,
        widths: tuple[int, ...] = (32, 64, 96, 128),
        embed: int = 128,
        tcn_channels: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        dropout: float = 0.1,
        encoder_dropout: float = 0.0,
        signal_pool: int = 1,
        onset_input: str = "full",
        temporal_kernel: int = 1,
        phase_head: bool = False,
        spatial_pool: str = "grid",
        center_input: bool = False,
        input_diff: bool = False,
        orbit_pool: bool = False,
        embed_norm: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = FrameEncoder(
            widths,
            embed=embed,
            dropout=encoder_dropout,
            temporal_kernel=temporal_kernel,
            spatial_pool=spatial_pool,
        )
        self.center_input = center_input
        self.input_diff = input_diff
        self.orbit_pool = orbit_pool
        self.embed_norm = embed_norm
        self.temporal = TemporalNet(
            embed,
            channels=tcn_channels,
            dilations=dilations,
            dropout=dropout,
            signal_pool=signal_pool,
            onset_input=onset_input,
            phase_head=phase_head,
        )

    @property
    def receptive_field(self) -> int:
        """Output-grid samples per prediction."""
        return self.temporal.receptive_field

    def encode(self, features: torch.Tensor, chunk: int | None = None) -> torch.Tensor:
        """(B, T, 1, H, W) -> (B, T, embed).

        *chunk* bounds how many frames go through the CNN at once.  Under
        ``no_grad`` this caps activation memory without changing the result,
        which is what makes whole-clip inference fit in 8 GB.  It is not useful
        during training, where activations must be retained anyway.

        With *center_input* every pixel's mean over the window is subtracted first,
        so the encoder sees only what changes within the window (the motion), not
        the crop's static appearance. With *input_diff* each frame is replaced by its
        change from the previous one (the window's first frame by zeros). With
        *orbit_pool* the embedding is the mean over the crop's 8 rotations by 90 degrees
        and mirrorings, so it does not change when the crop is turned or mirrored.
        """
        if self.center_input:
            features = features - features.mean(dim=1, keepdim=True)
        if self.input_diff:
            features = torch.diff(features, dim=1, prepend=features[:, :1])
        if not self.orbit_pool:
            return self.encoder.encode_sequence(features, chunk)
        # One copy at a time; in training each copy's activations are recomputed in
        # the backward pass, so memory stays that of one copy rather than eight.
        total = 0
        for copy in orbit(features).chunk(8):
            if torch.is_grad_enabled():
                total = total + checkpoint(
                    self.encoder.encode_sequence, copy, chunk, use_reentrant=False
                )
            else:
                total = total + self.encoder.encode_sequence(copy, chunk)
        return total / 8

    def forward(
        self,
        features: torch.Tensor,
        t_in: torch.Tensor,
        t_out: torch.Tensor,
        chunk: int | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """``(B, T_in, 1, H, W)`` -> signal and onset logits, both ``(B, T_out)``,
        then the phase ``(B, T_out, 2)`` with a phase head (:class:`TemporalNet`).

        *t_in*/*t_out* per :func:`resample_embeddings`.
        """
        embeddings = resample_embeddings(
            self.encode(features, chunk=chunk), t_in, t_out
        )
        if self.embed_norm:
            # Over the window the network is given (training and inference windows
            # differ in length), as center_input's mean is.
            mean = embeddings.mean(dim=1, keepdim=True)
            std = embeddings.std(dim=1, keepdim=True)
            embeddings = (embeddings - mean) / (std + 1e-5)
        return self.temporal(embeddings)


def pearson_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    """``1 - r`` per sequence, averaged over the batch.

    Correlation rather than MSE because the evaluation metric is amplitude-
    invariant and the target's own amplitude is arbitrary, so MSE would spend
    capacity fitting a scale that is not scored.
    """
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    numerator = (pred * target).sum(dim=-1)
    denominator = pred.norm(dim=-1) * target.norm(dim=-1) + eps
    return 1.0 - (numerator / denominator).mean()


def multiscale_pearson_loss(
    pred: torch.Tensor, target: torch.Tensor, scales: tuple[int, ...] = (1, 4, 16)
) -> torch.Tensor:
    """``pearson_loss`` averaged over average-pooled copies of the sequence.

    A single whole-window correlation is dominated by whichever component holds
    the most variance in that window, which leaves slower structure free to be
    wrong without moving the loss.  Pooling by a larger factor averages the
    fast component away and leaves the slow envelope as the dominant signal at
    that scale, so an error there is no longer invisible.  Scale 1 is the
    original per-frame signal; each additional scale also folds in an implicit
    amplitude/shape constraint.
    """
    total = pred.new_zeros(())
    for scale in scales:
        if scale > 1:
            p = F.avg_pool1d(pred.unsqueeze(1), scale).squeeze(1)
            t = F.avg_pool1d(target.unsqueeze(1), scale).squeeze(1)
        else:
            p, t = pred, target
        total = total + pearson_loss(p, t)
    return total / len(scales)


def onset_bce(onset_logits: torch.Tensor, onset_true: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy against the onset heatmap, ``pos_weight`` from the batch's
    own positive ratio (see :class:`BreathingLoss`)."""
    pos_frac = onset_true.mean().clamp_min(1e-3)
    pos_weight = (1.0 - pos_frac) / pos_frac
    return F.binary_cross_entropy_with_logits(
        onset_logits, onset_true, pos_weight=pos_weight.detach()
    )


def phase_loss(
    phase_pred: torch.Tensor, phase_true: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean ``1 - cos(φ̂ - φ)`` over the *mask*-ed samples, 0 when there are none.

    *phase_pred* is ``(B, T, 2)`` ``(sin, cos)``, normalised here to the unit circle,
    so only its angle is scored; *phase_true* is in radians.
    """
    unit = F.normalize(phase_pred, dim=-1, eps=1e-6)
    agreement = unit[..., 0] * torch.sin(phase_true) + unit[..., 1] * torch.cos(
        phase_true
    )
    weight = mask.to(agreement.dtype)
    return ((1.0 - agreement) * weight).sum() / weight.sum().clamp_min(1.0)


class BreathingLoss(nn.Module):
    """Multi-scale correlation loss on the trace, plus auxiliary terms.

    ``w_corr`` / ``scales``
        See :func:`multiscale_pearson_loss`.
    ``w_onset``
        Binary cross-entropy against a soft event-onset heatmap.  A head that
        has to localise onsets sharpens the trunk's temporal resolution beyond
        what a smooth correlation target demands.  ``pos_weight`` is set per
        batch from the target's own positive ratio rather than a fixed
        constant, since that ratio varies with the signal's own rate.
    ``w_phase``
        :func:`phase_loss` on the phase head, when the network has one (the
        phase arguments are given). The onset target is a bump at each inhalation,
        so on a slow cycle nearly every sample is a negative; the phase supervises
        every sample of the cycle, whatever its length.
    """

    def __init__(
        self,
        w_corr: float = 1.0,
        w_onset: float = 0.5,
        scales: tuple[int, ...] = (1, 4, 16),
        w_phase: float = 0.0,
    ) -> None:
        super().__init__()
        self.w_corr = w_corr
        self.w_onset = w_onset
        self.scales = scales
        self.w_phase = w_phase

    def forward(
        self,
        signal_pred: torch.Tensor,
        onset_logits: torch.Tensor,
        signal_true: torch.Tensor,
        onset_true: torch.Tensor,
        phase_pred: torch.Tensor | None = None,
        phase_true: torch.Tensor | None = None,
        phase_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        corr = multiscale_pearson_loss(signal_pred, signal_true, self.scales)
        onset = onset_bce(onset_logits, onset_true)
        total = self.w_corr * corr + self.w_onset * onset
        stats = {"corr": float(1.0 - corr.detach()), "onset": float(onset.detach())}
        if phase_pred is not None:
            phase = phase_loss(phase_pred, phase_true, phase_mask)
            total = total + self.w_phase * phase
            stats["phase"] = float(phase.detach())
        return total, {"loss": float(total.detach()), **stats}
