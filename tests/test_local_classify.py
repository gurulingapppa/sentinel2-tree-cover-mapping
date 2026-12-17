"""Unit tests for the local (numpy) classification core.

These run on small synthetic rasters, so they need no Earth Engine account
and no downloaded imagery.
"""
import numpy as np
import pytest

from treecover import config
from treecover.local_classify import (
    classify,
    classify_green_duration,
    compute_persistence_features,
    detect_bimodal_cropping,
    fill_and_smooth,
    otsu_threshold_np,
)

T = 36  # composites per year


def _forest_curve():
    """Evergreen canopy: high NDVI all year, small seasonal wobble."""
    t = np.arange(T)
    return 0.75 + 0.05 * np.sin(2 * np.pi * t / T)


def _crop_curve():
    """Single-season crop: bare soil most of the year, one green peak."""
    t = np.arange(T)
    return 0.15 + 0.55 * np.exp(-((t - 18) ** 2) / 20)


def _double_crop_curve():
    """Kharif + Rabi: two well-separated green-up cycles."""
    t = np.arange(T)
    return 0.15 + 0.5 * np.exp(-((t - 8) ** 2) / 6) + 0.5 * np.exp(-((t - 26) ** 2) / 6)


def _stack(curves_2d):
    """(H, W) grid of 1-D curves -> (T, H, W) stack."""
    H, W = len(curves_2d), len(curves_2d[0])
    out = np.empty((T, H, W), dtype=np.float32)
    for i in range(H):
        for j in range(W):
            out[:, i, j] = curves_2d[i][j]
    return out


def test_otsu_splits_bimodal_distribution():
    rng = np.random.default_rng(0)
    low, high = rng.normal(0.2, 0.03, 5000), rng.normal(0.7, 0.03, 5000)
    thr = otsu_threshold_np(np.concatenate([low, high]))
    # Every threshold inside the empty gap is equally optimal, so check the
    # split itself rather than an exact value.
    assert (low < thr).mean() > 0.99
    assert (high >= thr).all()


def test_otsu_ignores_nan_and_handles_empty():
    assert otsu_threshold_np(np.array([np.nan, np.nan])) == 0.0
    thr = otsu_threshold_np(np.array([0.1, 0.1, np.nan, 0.9, 0.9]))
    assert 0.1 <= thr <= 0.9


def test_fill_and_smooth_fills_cloud_gaps_and_keeps_empty_pixels_null():
    stack = _stack([[_forest_curve(), _forest_curve()]])
    stack[5:9, 0, 0] = np.nan          # a 40-day cloudy gap
    stack[0:3, 0, 0] = np.nan          # gap at the series start (edge extrapolation)
    stack[:, 0, 1] = np.nan            # never observed all year
    filled = fill_and_smooth(stack)
    assert not np.isnan(filled[:, 0, 0]).any()
    assert np.isnan(filled[:, 0, 1]).all()
    # gap-filled values stay close to the true canopy signal
    assert np.abs(filled[:, 0, 0] - _forest_curve()).max() < 0.1


def test_fill_and_smooth_without_smoothing_returns_writable_array():
    # Regression: pandas 3 returns read-only arrays from interpolate();
    # the no-smoothing path used to fail when writing NaN back.
    stack = _stack([[_forest_curve(), _forest_curve()]])
    stack[:, 0, 1] = np.nan
    filled = fill_and_smooth(stack, rolling_window=1, gaussian_sigma=0)
    assert np.isnan(filled[:, 0, 1]).all()
    np.testing.assert_allclose(filled[:, 0, 0], _forest_curve(), atol=1e-6)


def test_persistence_features_separate_forest_from_crop():
    stack = _stack([[_forest_curve(), _crop_curve()]])
    ndvi_min, ndvi_max, ndvi_amp = compute_persistence_features(stack)
    assert ndvi_min[0, 0] > ndvi_min[0, 1]      # forest keeps a high annual minimum
    assert ndvi_amp[0, 0] < ndvi_amp[0, 1]      # crops swing much more
    np.testing.assert_allclose(ndvi_amp, ndvi_max - ndvi_min)


def test_classify_respects_dynamic_world_confidence_gates():
    # 1 x 4 grid: DW confident-tree, DW confident-non-tree, two uncertain pixels
    dw = np.array([[0.9, 0.05, 0.4, 0.4]], dtype=np.float32)
    ndvi_min = np.array([[0.1, 0.9, 0.7, 0.1]], dtype=np.float32)
    ndvi_amp = np.array([[0.9, 0.05, 0.1, 0.6]], dtype=np.float32)
    out = classify(dw, ndvi_min, ndvi_amp, min_thr=0.5, amp_thr=0.3)
    # confident pixels are copied from DW even when NDVI disagrees
    assert out[0, 0] == 1 and out[0, 1] == 0
    # uncertain pixels are decided by the persistence rule
    assert out[0, 2] == 1 and out[0, 3] == 0
    assert out.dtype == np.uint8


def test_confidence_band_is_well_formed():
    assert 0 < config.DW_LOW_CONF < config.DW_HIGH_CONF < 1


def test_bimodal_detector_flags_double_cropping_not_forest():
    grid = [[_forest_curve()] * 4 + [_crop_curve()] * 4 + [_double_crop_curve()] * 4]
    is_bimodal, _ = detect_bimodal_cropping(_stack(grid))
    assert not is_bimodal[0, :4].any()      # forest
    assert is_bimodal[0, 8:].all()          # double-cropped fields


def test_green_duration_excludes_bimodal_pixels():
    stack = _stack([[_forest_curve(), _double_crop_curve()]])
    is_bimodal = np.array([[False, True]])
    is_tree, _ = classify_green_duration(stack, is_bimodal)
    assert is_tree[0, 1] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
