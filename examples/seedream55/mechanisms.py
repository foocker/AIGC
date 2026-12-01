"""Array mechanisms accompanying attributed real illustrations in the book."""
import numpy as np


def pack2(z):
    b, c, h, w = z.shape
    if h % 2 or w % 2:
        raise ValueError('Latent axes must be divisible by two')
    return z.reshape(b, c, h // 2, 2, w // 2, 2).transpose(0, 2, 4, 1, 3, 5).reshape(b, h * w // 4, c * 4)


def unpack2(tokens, height, width):
    b, n, channels = tokens.shape
    if height % 2 or width % 2 or n != height * width // 4 or channels % 4:
        raise ValueError('Inconsistent packed shape')
    return tokens.reshape(b, height // 2, width // 2, channels // 4, 2, 2).transpose(0, 3, 1, 4, 2, 5).reshape(b, channels // 4, height, width)


def flow_pair(z0, epsilon, sigma):
    sigma = np.asarray(sigma).reshape(-1, 1, 1)
    return (1 - sigma) * z0 + sigma * epsilon, epsilon - z0


def weighted_mse(pred, target, valid, importance=None):
    weight = np.broadcast_to(valid, pred.shape).astype(np.float64)
    if importance is not None:
        weight = weight * np.broadcast_to(importance, pred.shape)
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError('Weights must be finite and nonnegative')
    axes = tuple(range(1, pred.ndim))
    denominator = weight.sum(axis=axes)
    eligible = denominator > 0
    if not eligible.any():
        raise ValueError('No supervised samples')
    # Ignore invalid entries before squaring, including possible NaNs in padding.
    error = np.where(weight > 0, pred.astype(np.float64) - target, 0)
    numerator = (weight * error ** 2).sum(axis=axes)
    return float(np.mean(numerator[eligible] / denominator[eligible]))


def joint_attention(q_text, k_text, v_text, q_image, k_image, v_image, text_valid):
    """B,L,D, one head. Projections/normalization/position coding are upstream."""
    q = np.concatenate([q_text, q_image], axis=1)
    k = np.concatenate([k_text, k_image], axis=1)
    v = np.concatenate([v_text, v_image], axis=1)
    valid = np.concatenate([text_valid, np.ones(q_image.shape[:2], dtype=bool)], axis=1)
    score = q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1])
    score = np.where(valid[:, None, :], score, -np.inf)
    score -= score.max(axis=-1, keepdims=True)
    probability = np.exp(score)
    probability /= probability.sum(axis=-1, keepdims=True)
    out = probability @ v
    count = q_text.shape[1]
    return out[:, :count], out[:, count:]


def protected_composite(source, generated, alpha):
    out = source.copy()
    active = alpha[0] > 0
    out[:, active] = (alpha[:, active] * generated[:, active]
                      + (1 - alpha[:, active]) * source[:, active])
    return out
