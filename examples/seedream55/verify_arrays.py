"""Verify mathematical invariants without creating image data or loading models."""
import json
import numpy as np
from mechanisms import pack2, unpack2, flow_pair, weighted_mse, joint_attention, protected_composite


def verify():
    z = np.arange(2 * 16 * 8 * 6).reshape(2, 16, 8, 6)
    assert np.array_equal(z, unpack2(pack2(z), 8, 6))
    rng = np.random.default_rng(17)
    z0, noise = rng.normal(size=(2, 12, 64)), rng.normal(size=(2, 12, 64))
    sigma = np.array([0.2, 0.7])
    z_sigma, velocity = flow_pair(z0, noise, sigma)
    np.testing.assert_allclose(z_sigma - sigma[:, None, None] * velocity, z0)
    valid = np.ones((2, 12, 1))
    valid[:, -2:] = 0
    invalid = velocity.copy()
    invalid[:, -2:] = np.nan
    assert weighted_mse(invalid, velocity, valid) == 0
    assert weighted_mse(velocity + 1, velocity, valid) == 1
    try:
        weighted_mse(velocity, velocity, np.zeros_like(valid))
        raise AssertionError('Empty supervision must be rejected')
    except ValueError:
        pass
    text = rng.normal(size=(1, 3, 8))
    image = rng.normal(size=(1, 5, 8))
    text_valid = np.array([[True, True, False]])
    _, baseline = joint_attention(text, text, text, image, image, image, text_valid)
    changed = text.copy()
    changed[:, 2] = 1e5
    _, masked = joint_attention(changed, changed, changed, image, image, image, text_valid)
    np.testing.assert_allclose(baseline, masked)
    _, unmasked = joint_attention(changed, changed, changed, image, image, image, np.ones_like(text_valid))
    assert not np.allclose(baseline, unmasked)
    source = rng.random((3, 3, 4))
    generated = rng.random((3, 3, 4))
    alpha = np.zeros((1, 3, 4))
    alpha[:, 1, :2] = 1
    result = protected_composite(source, generated, alpha)
    np.testing.assert_array_equal(result[:, alpha[0] == 0], source[:, alpha[0] == 0])
    np.testing.assert_array_equal(result[:, alpha[0] == 1], generated[:, alpha[0] == 1])
    return {'checks': ['pack_roundtrip', 'flow_direction', 'loss_padding_invariance',
                       'empty_supervision_rejected', 'attention_padding_invariance', 'pixel_copy'],
            'image_data_created': False, 'model_weights_loaded': False}


if __name__ == '__main__':
    print(json.dumps(verify()))
