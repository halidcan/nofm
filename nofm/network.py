"""NOFM network: a DeepONet with a branch net for the zone and the load and a trunk net for the crack state.

    log10 da/dN = log10 C + m log10 dK + g_0
    log10 dG    = g_1

The network learns g_0 and g_1. Forward pass, gradients and the Adam optimiser are written in numpy (float32).
"""
import math

import numpy as np

from . import mechanics as mech
from .weld_zones import ZONES

WIDTH, OUTPUTS, P = 64, 2, 50
BRANCH = (7, WIDTH, WIDTH, WIDTH, OUTPUTS * P)
TRUNK = (3, WIDTH, WIDTH, WIDTH, OUTPUTS * P)
LAYERS = len(BRANCH) - 1
SCALE = np.float32(1 / math.sqrt(P))
LOG_DK = 8               # column of log10 dK in the input matrix
SLOPE_STEP = 0.05        # step in log10 dK for the slope term
LOG_C, LOG_E = math.log10(mech.C), math.log10(mech.E_PLANE_STRAIN)


def _count(sizes):
    return sum(sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(len(sizes) - 1))


N_BRANCH, N_TRUNK = _count(BRANCH), _count(TRUNK)
N_PARAMETERS = N_BRANCH + N_TRUNK + OUTPUTS


# training labels

def make_labels(k_gb, load_cases, copies=3, points=40, seed=0, load_cov=0.04, sigma_c=0.15, noise=0.04):
    """Inputs and labels from the growth law, with one undisturbed path and `copies` disturbed paths per load case and zone.

    The stress range has a normal scatter (load_cov), C a log-normal scatter (sigma_c) and every label a relative noise.
    """
    rng = np.random.default_rng(seed)
    inputs, labels = [], []
    for diameter, nominal_range, mean in load_cases:
        a = mech.crack_depths(diameter, points)
        k_unit, k_residual = mech.stress_intensity_path(diameter, a)
        mean_stress = mean * mech.breaking_stress(diameter)
        for zone in ZONES:
            for copy in range(copies + 1):
                stress_range, c_factor = nominal_range, 1.0
                if copy > 0:
                    stress_range = nominal_range * (1 + load_cov * rng.standard_normal())
                    c_factor = math.exp(sigma_c * rng.standard_normal())
                dk, ratio = mech.driving_force(stress_range, mean_stress, k_unit, k_residual)
                rate = mech.growth_rate(dk, ratio, zone, k_gb) * c_factor
                rate = rate * np.abs(1 + noise * rng.standard_normal(points))
                energy = dk ** 2 / mech.E_PLANE_STRAIN * np.abs(1 + noise * rng.standard_normal(points))
                inputs.append(mech.network_inputs(zone, stress_range, mean_stress, a, diameter, dk, ratio))
                labels.append(np.column_stack([np.log10(rate), np.log10(energy)]))
    return np.vstack(inputs), np.vstack(labels)


# network

def initial_parameters(seed):
    rng = np.random.default_rng(seed)
    parts = []
    for sizes in (BRANCH, TRUNK):
        for i in range(LAYERS):
            parts.append(rng.standard_normal(sizes[i] * sizes[i + 1]) * math.sqrt(2 / sizes[i]))
            parts.append(np.zeros(sizes[i + 1]))
    parts.append(np.zeros(OUTPUTS))
    return np.concatenate(parts).astype(np.float32)


def dropout_masks(rng, rows, rate):
    """Masks for the hidden layers of both nets. One row gives the same mask for all points of a crack path."""
    if rate <= 0:
        return None
    keep = np.float32(1 - rate)
    return [[(rng.random((rows, WIDTH), dtype=np.float32) >= rate) / keep for _ in range(LAYERS - 1)] for _ in range(2)]


def _net_forward(params, sizes, x, masks):
    store, start = [], 0
    for layer in range(LAYERS):
        n_in, n_out = sizes[layer], sizes[layer + 1]
        weights = params[start:start + n_in * n_out].reshape(n_in, n_out)
        z = x @ weights + params[start + n_in * n_out:start + n_in * n_out + n_out]
        activation = None
        output = z
        if layer < LAYERS - 1:
            activation = np.tanh(z)
            output = activation if masks is None else activation * masks[layer]
        store.append((x, activation, weights, start, n_in, n_out))
        x = output
        start += n_in * n_out + n_out
    return x, store


def _net_backward(gradient, offset, store, delta, masks):
    for layer in range(LAYERS - 1, -1, -1):
        x, activation, weights, start, n_in, n_out = store[layer]
        if layer < LAYERS - 1:
            if masks is not None:
                delta = delta * masks[layer]
            delta = delta * (1 - activation * activation)
        first = offset + start
        gradient[first:first + n_in * n_out] += (x.T @ delta).ravel()
        gradient[first + n_in * n_out:first + n_in * n_out + n_out] += delta.sum(0)
        if layer:
            delta = delta @ weights.T


def forward(params, x, masks=None, keep_store=False):
    """Standardised outputs for standardised inputs x."""
    branch_masks, trunk_masks = masks if masks else (None, None)
    b, branch_store = _net_forward(params[:N_BRANCH], BRANCH, x[:, :BRANCH[0]], branch_masks)
    t, trunk_store = _net_forward(params[N_BRANCH:N_BRANCH + N_TRUNK], TRUNK, x[:, BRANCH[0]:], trunk_masks)
    product = b * t
    out = np.stack([product[:, :P].sum(1), product[:, P:].sum(1)], 1) * SCALE + params[-OUTPUTS:]
    return (out, (b, t, branch_store, trunk_store)) if keep_store else out


def backward(gradient, store, delta, masks):
    b, t, branch_store, trunk_store = store
    branch_masks, trunk_masks = masks if masks else (None, None)
    spread = np.repeat(delta * SCALE, P, axis=1)
    _net_backward(gradient, 0, branch_store, spread * t, branch_masks)
    _net_backward(gradient, N_BRANCH, trunk_store, spread * b, trunk_masks)
    gradient[-OUTPUTS:] += delta.sum(0)


def predict(params, x, norm, masks=None):
    """log10 da/dN (m/cycle) and log10 dG (kJ/m2) for inputs in physical units."""
    x_mean, x_std, y_mean, y_std = norm
    out = forward(params, ((x - x_mean) / x_std).astype(np.float32), masks).astype(float) * y_std + y_mean
    out[:, 0] += LOG_C + mech.M * x[:, LOG_DK]
    return out


# training

def loss_and_gradient(params, x, target, x_physical, norm, weight_griffith, weight_slope, weight_decay, masks):
    _, x_std, y_mean, y_std = norm
    n = len(x)
    out, store = forward(params, x, masks, True)
    error = out - target
    delta = 2 * error / error.size

    griffith = out[:, 1] * y_std[1] + y_mean[1] - (2 * x_physical[:, LOG_DK] - LOG_E)
    delta[:, 1] += weight_griffith * 2 * griffith * y_std[1] / n

    shifted = x.copy()
    shifted[:, LOG_DK] += np.float32(SLOPE_STEP / x_std[LOG_DK])
    out_shifted, store_shifted = forward(params, shifted, masks, True)
    slope = (out_shifted[:, 0] - out[:, 0]) * y_std[0] / SLOPE_STEP      # slope minus m
    slope_delta = weight_slope * 2 * slope / n * y_std[0] / SLOPE_STEP
    delta[:, 0] -= slope_delta
    delta_shifted = np.zeros_like(delta)
    delta_shifted[:, 0] = slope_delta

    gradient = np.zeros_like(params)
    backward(gradient, store, delta.astype(np.float32), masks)
    backward(gradient, store_shifted, delta_shifted.astype(np.float32), masks)
    losses = [float((v * v).mean()) for v in (error, griffith, slope, params)]
    return losses, gradient + 2 * weight_decay * params / len(params)


def train(x, y, seed=1, steps=4000, batch=4096, learning_rate=2e-3, dropout=0.1, weight_griffith=0.1, weight_slope=0.1,
          weight_decay=5e-6, split=0.8, path_points=40):
    """Adam with cosine decay. The parameters with the lowest validation error are returned.

    Complete crack paths (path_points consecutive rows) are assigned to the training or the validation set, so that no
    path is part of both.
    """
    rng = np.random.default_rng(seed)
    paths = rng.permutation(len(x) // path_points)
    rows = (paths[:, None] * path_points + np.arange(path_points)).ravel()
    n_train = int(split * len(paths)) * path_points
    training, validation = rows[:n_train], rows[n_train:]

    target = y.copy()
    target[:, 0] -= LOG_C + mech.M * x[:, LOG_DK]
    norm = x[training].mean(0), x[training].std(0), target[training].mean(0), target[training].std(0)
    x_scaled = ((x - norm[0]) / norm[1]).astype(np.float32)
    target = ((target - norm[2]) / norm[3]).astype(np.float32)

    params = initial_parameters(seed)
    first, second = np.zeros_like(params), np.zeros_like(params)
    best_error, best = 1e9, params
    check = validation[:20000]
    history = []
    for step in range(1, steps + 1):
        rows = training[rng.integers(0, n_train, batch)]
        masks = dropout_masks(rng, batch, dropout)
        losses, gradient = loss_and_gradient(params, x_scaled[rows], target[rows], x[rows], norm, weight_griffith,
                                             weight_slope, weight_decay, masks)
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient * gradient
        rate = learning_rate * 0.5 * (1 + math.cos(math.pi * step / steps))
        update = rate * (first / (1 - 0.9 ** step)) / (np.sqrt(second / (1 - 0.999 ** step)) + 1e-8)
        params = (params - update).astype(np.float32)
        if step % 50 == 0:
            error = float(((forward(params, x_scaled[check]) - target[check]) ** 2).mean())
            history.append((step, *losses, error))
            if error < best_error:
                best_error, best = error, params.copy()

    rmse = np.sqrt(((predict(best, x[validation], norm) - y[validation]) ** 2).mean(0))
    metrics = {"training_samples": n_train, "validation_samples": len(validation), "mse_standardised": best_error,
               "rmse_growth_rate": float(rmse[0]), "rmse_energy": float(rmse[1])}
    return best, norm, metrics, history


# use of a trained network

def save(path, params, norm, history=()):
    np.savez(path, params=params, x_mean=norm[0], x_std=norm[1], y_mean=norm[2], y_std=norm[3], history=np.array(history))


def load(path):
    with np.load(path) as f:
        return f["params"], (f["x_mean"], f["x_std"], f["y_mean"], f["y_std"])


def crack_path(diameter, stress_range, mean, zone, case="link", n=600):
    """Crack depths and network inputs along one crack path."""
    a = mech.crack_depths(diameter, n)
    mean_stress = mean * mech.breaking_stress(diameter)
    dk, ratio = mech.driving_force(stress_range, mean_stress, *mech.stress_intensity_path(diameter, a, case))
    return a, mech.network_inputs(zone, stress_range, mean_stress, a, diameter, dk, ratio)


def network_life(params, norm, diameter, stress_range, mean, zone, case="link"):
    a, x = crack_path(diameter, stress_range, mean, zone, case)
    return mech.cycles(a, 10 ** predict(params, x, norm)[:, 0])


def sampled_lives(params, norm, diameter, stress_range, mean, zone, samples=100, dropout=0.1, seed=99):
    """Lives with Monte Carlo dropout, one mask per crack path."""
    a, x = crack_path(diameter, stress_range, mean, zone)
    rng = np.random.default_rng(seed)
    return np.array([mech.cycles(a, 10 ** predict(params, x, norm, dropout_masks(rng, 1, dropout))[:, 0])
                     for _ in range(samples)])


def path_errors(params, norm, k_gb, load_cases):
    """Errors on 200 crack depths per path: slope at constant R_eff, Griffith relation and growth rate."""
    slope, griffith, rate = [], [], []
    for diameter, stress_range, mean in load_cases:
        for zone in ZONES:
            _, x = crack_path(diameter, stress_range, mean, zone, n=200)
            y = predict(params, x, norm)
            shifted = x.copy()
            shifted[:, LOG_DK] += 0.02
            slope.append((predict(params, shifted, norm)[:, 0] - y[:, 0]) / 0.02 - mech.M)
            griffith.append(y[:, 1] - np.log10((10 ** x[:, LOG_DK]) ** 2 / mech.E_PLANE_STRAIN))
            rate.append(y[:, 0] - np.log10(mech.growth_rate(10 ** x[:, LOG_DK], x[:, 9], zone, k_gb)))
    slope, griffith, rate = (np.concatenate(v) for v in (slope, griffith, rate))
    return {"slope_mean": float(abs(slope).mean()), "slope_max": float(abs(slope).max()),
            "griffith_mean": float(abs(griffith).mean()), "rate_rmse": float(np.sqrt((rate ** 2).mean()))}


def life_errors(params, norm, k_gb, load_cases):
    """RMS and maximum of log10(network life / integrated growth law) over all load cases and zones."""
    error = np.array([math.log10(network_life(params, norm, *c, zone) / mech.propagation_life(*c, zone, k_gb))
                      for c in load_cases for zone in ZONES])
    return {"life_rms": float(np.sqrt((error ** 2).mean())), "life_max": float(abs(error).max())}
