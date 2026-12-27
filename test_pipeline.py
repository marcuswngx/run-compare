import numpy as np
import pytest

from pipeline import FPS, align, similarity_matrix, warp_path


def track(progress, seed=0, noise=0.0, shared=3.0):
    """Fake embeddings: a scene that changes smoothly along the track."""
    rng = np.random.default_rng(1)
    knots = rng.normal(size=(400, 64))
    pos = progress * 399
    k = np.minimum(pos.astype(int), 398)
    f = (pos - k)[:, None]
    scene = knots[k] * (1 - f) + knots[k + 1] * f
    noise = np.random.default_rng(seed).normal(size=scene.shape) * noise
    return scene + shared * np.ones(64) + noise


def two_runs(noise=0.7):
    """A takes 60 s, B takes 63 s and loses its time unevenly."""
    ta, tb = np.arange(601) / FPS, np.arange(631) / FPS
    pa = ta / 60
    u = tb / 63
    pb = u + 0.03 * np.sin(2 * np.pi * u)
    truth = np.interp(pa, pb, tb) - ta
    return track(pa, 1, noise), track(pb, 2, noise, shared=5.0), truth


def test_recovers_known_gap():
    a, b, truth = two_runs()
    result, _ = align(a, b)
    err = np.abs(result.gap - truth)
    assert np.median(err) < 0.1
    assert np.percentile(err, 95) < 0.3


def test_same_run_has_no_gap():
    a, _, _ = two_runs()
    result, _ = align(a, a)
    assert np.abs(result.gap).max() < 0.02


def test_endpoints_and_forward_only():
    a, b, _ = two_runs()
    result, _ = align(a, b)
    assert result.gap[0] == pytest.approx(0, abs=1e-6)
    assert result.gap[-1] == pytest.approx(3.0, abs=1e-6)
    assert (np.diff(result.time_b) >= 0).all()


def test_swapping_runs_flips_gap():
    a, b, _ = two_runs()
    ab, _ = align(a, b)
    ba, _ = align(b, a)
    back = np.interp(ab.time_b, ba.time_a, ba.gap)
    assert np.median(np.abs(ab.gap + back)) < 0.1


def test_band_limits_path_and_is_reported():
    a, b, _ = two_runs()
    path = warp_path(similarity_matrix(a, b), band_s=1.0)
    line = path[:, 0] * 630 / 600
    assert np.abs(path[:, 1] - line).max() <= 1.0 * FPS
    assert align(a, b, band_s=1.0)[0].band_hit > 0.1
    assert align(a, b)[0].band_hit == 0


def test_stop_on_track():
    """B stops for 4 s halfway. The gap must step up there, not spread out."""
    pa = np.arange(601) / 600
    pb = np.concatenate([np.linspace(0, .5, 301), np.full(40, .5), np.linspace(.5, 1, 301)[1:]])
    result, _ = align(track(pa, 1, .4), track(pb, 2, .4))
    assert abs(result.gap[250]) < 0.3
    assert abs(result.gap[350] - 4.0) < 0.3
