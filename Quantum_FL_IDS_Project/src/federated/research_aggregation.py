"""Quantum-Native Federated Security & Aggregation Components:
- QCFI: Quantum Client Fidelity & Integrity Scoring via PennyLane Quantum State Fidelity
- QPAS: Quantum-Probabilistic Adaptive Client Selection (Born-rule / softmax trust amplitudes)
- QTRA: Quantum Trust-Weighted Robust Aggregation (adaptive clipping + MAD + QCFI fidelity weights)
"""
from __future__ import annotations
import numpy as np


def clip_update(update, max_norm: float = 1.0):
    u = np.asarray(update, dtype=float)
    n = float(np.linalg.norm(u))
    return u * min(1.0, max_norm / (n + 1e-12))


def qcfi_quantum_fidelity_scores(
    qvic_model,
    client_weights: list[np.ndarray],
    global_weights: np.ndarray,
    X_probe: np.ndarray,
) -> dict:
    """Computes Quantum Client Fidelity & Integrity (QCFI) scores.
    1. Evaluates each client's quantum statevector |psi(x_m, w_k)> on a shared probe batch.
    2. Computes the coordinate-wise median reference quantum weights w_med.
    3. Measures mean Quantum State Fidelity F_k = mean_m |<psi(x_m, w_k) | psi(x_m, w_med)>|^2.
    4. Combines State Fidelity with parameter-delta cosine/norm consistency against median delta.
    """
    W = np.asarray(client_weights, dtype=float)
    w_med = np.median(W, axis=0)
    deltas = W - global_weights[None, :]
    d_med = np.median(deltas, axis=0)
    d_med_norm = float(np.linalg.norm(d_med)) + 1e-12
    med_delta_norm = float(np.median(np.linalg.norm(deltas, axis=1))) + 1e-12

    ref_states = qvic_model.get_probe_states(X_probe, w_med)

    state_fidelities = []
    cosine_alignments = []
    norm_ratios = []
    integrity_scores = []

    for k, wk in enumerate(client_weights):
        psi_k = qvic_model.get_probe_states(X_probe, wk)
        overlaps = np.sum(psi_k * np.conj(ref_states), axis=-1)
        fidelity = float(np.mean(np.abs(overlaps) ** 2))
        state_fidelities.append(fidelity)

        dk = deltas[k]
        dk_norm = float(np.linalg.norm(dk)) + 1e-12
        cos_sim = float(np.dot(dk, d_med) / (dk_norm * d_med_norm))
        cos_score = 0.5 * (cos_sim + 1.0)
        cosine_alignments.append(cos_score)

        # Penalize anomalous update norms (e.g., 10x weight scaling)
        ratio = dk_norm / med_delta_norm
        norm_ratios.append(ratio)
        norm_penalty = float(np.exp(-max(0.0, ratio - 2.0)))

        # Combined QCFI integrity score in [0, 1]
        integrity = float(np.clip(0.55 * fidelity + 0.25 * cos_score + 0.20 * norm_penalty, 0.0, 1.0))
        integrity_scores.append(integrity)

    return {
        'state_fidelities': state_fidelities,
        'cosine_alignments': cosine_alignments,
        'norm_ratios': norm_ratios,
        'integrity_scores': integrity_scores,
    }


def qtra_aggregate(
    updates,
    integrity_scores: list[float] | None = None,
    max_norm: float | None = None,
    temperature: float = 0.5,
    noise_multiplier: float = 0.0,
    rng=None,
):
    """QTRA: Quantum Trust-Weighted Robust Aggregation.
    Clips anomalous client deltas, computes MAD-standardized distances from coordinate median,
    and weights updates by QCFI quantum fidelity * exp(-robust_z / temperature).
    """
    U = np.asarray(updates, dtype=float)
    if U.ndim != 2 or len(U) < 2:
        raise ValueError('updates must be a 2-D array with >= 2 clients')
    if temperature <= 0 or noise_multiplier < 0:
        raise ValueError('invalid QTRA parameter')

    raw_norms = np.linalg.norm(U, axis=1)
    if max_norm is None:
        max_norm = max(1e-8, 2.0 * float(np.median(raw_norms)))

    C = np.stack([clip_update(u, max_norm) for u in U])
    center = np.median(C, axis=0)
    distances = np.linalg.norm(C - center, axis=1)
    med = float(np.median(distances))
    mad = float(np.median(np.abs(distances - med)))
    robust_z = np.maximum(0.0, (distances - med) / (1.4826 * mad + 1e-8))

    dist_weights = np.exp(-robust_z / temperature)
    if integrity_scores is not None:
        qcfi = np.clip(np.asarray(integrity_scores, dtype=float), 0.01, 1.0)
        # Sharpen trust separation so low-fidelity poisoned clients receive near-zero weight
        weights = dist_weights * (qcfi ** 4)
    else:
        weights = dist_weights

    if not np.isfinite(weights).all() or weights.sum() <= 1e-12:
        weights = np.ones(len(C), dtype=float)
    weights = weights / weights.sum()

    result = np.average(C, axis=0, weights=weights)
    if noise_multiplier > 0:
        rng = np.random.default_rng() if rng is None else rng
        result = result + rng.normal(0, noise_multiplier * max_norm, size=result.shape)

    return result, {
        'client_weights': weights.tolist(),
        'update_norms': raw_norms.tolist(),
        'clipped_norms': np.linalg.norm(C, axis=1).tolist(),
        'median_distance': med,
        'mad_distance': mad,
    }


def qpas_selection_probabilities(trust_ema: np.ndarray, beta: float = 6.0) -> np.ndarray:
    """QPAS: Quantum-Probabilistic Adaptive Client Selection amplitudes |alpha_k|^2."""
    logits = beta * (np.asarray(trust_ema, dtype=float) - np.max(trust_ema))
    probs = np.exp(logits)
    probs = probs / np.sum(probs)
    return probs


def qpas_select_clients(trust_ema: np.ndarray, k_select: int, rng: np.random.Generator, beta: float = 6.0):
    probs = qpas_selection_probabilities(trust_ema, beta=beta)
    k_select = min(k_select, len(probs))
    selected = rng.choice(len(probs), size=k_select, replace=False, p=probs)
    return sorted(selected.tolist()), probs


# Backward-compatible alias
def tara_aggregate(updates, max_norm=None, temperature=1.0, noise_multiplier=0.0, rng=None):
    return qtra_aggregate(
        updates,
        integrity_scores=None,
        max_norm=max_norm,
        temperature=temperature,
        noise_multiplier=noise_multiplier,
        rng=rng,
    )
