import numpy as np

from scripts.pretrained_reuse.calibrate_subsevir_dinov2_input_map import rgb_views


def test_fixed_rgb_views_preserve_satellite_radar_controls():
    features = np.zeros((1, 2, 2, 4), dtype=np.float32)
    features[..., 0] = 0.25  # ir069
    features[..., 1] = 0.75  # ir107
    features[..., 2] = 0.5  # vil
    features[..., 3] = 0.0  # vis
    indices = {"ir069": 0, "ir107": 1, "vil": 2, "vis": 3}
    lower = {name: 0.0 for name in indices}
    upper = {name: 1.0 for name in indices}

    views = rgb_views(features, indices, lower, upper)

    np.testing.assert_allclose(views["satellite_only"][0, 0, 0], [0.0, 0.25, 0.75])
    np.testing.assert_allclose(views["radar_only"][0, 0, 0], [0.5, 0.5, 0.5])
    np.testing.assert_allclose(views["combined"][0, 0, 0], [0.5, 0.0, 0.5])
    assert all(value.shape == (1, 2, 2, 3) for value in views.values())
