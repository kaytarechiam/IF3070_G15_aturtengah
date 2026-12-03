from itertools import combinations_with_replacement

import numpy as np
from scipy.spatial.distance import cdist

from .regression_features import (
    KEEPER_SKILLS,
    POOLED_POSITIONS,
    POSITION_FAMILIES,
    SKILL_GROUPS,
    TECHNICAL_SKILLS,
)


def _products(left, right):
    return (left[:, :, None] * right[:, None, :]).reshape(len(left), -1)


def _quadratic_columns(values):
    pairs = combinations_with_replacement(range(values.shape[1]), 2)
    return np.column_stack([values[:, i] * values[:, j] for i, j in pairs])


def _linear_splines(values, knots):
    knots = np.asarray(knots, dtype=float)
    values = np.clip(values, knots[0], knots[-1])
    right = np.clip(np.searchsorted(knots, values, side="right"), 1, len(knots) - 1)
    left = right - 1
    fraction = (values - knots[left]) / (knots[right] - knots[left])

    basis = np.zeros((len(values), len(knots)))
    rows = np.arange(len(values))
    basis[rows, left] = 1 - fraction
    basis[rows, right] = fraction
    return basis


def _technical_attributes(frame):
    skills = frame[list(TECHNICAL_SKILLS)].copy()
    keeper_average = frame[list(KEEPER_SKILLS)].mean(axis=1)
    skills["akselerasi"] = skills["akselerasi"].fillna(frame["kecepatan_sprint"])

    for name in ("kiper_posisi", "kiper_refleks"):
        skills[name] = skills[name].fillna(keeper_average)

    values = np.column_stack((
        (skills.fillna(50).to_numpy(dtype=float) - 50) / 16,
        (frame["potensi"].fillna(70).to_numpy(dtype=float) - 70) / 7,
        (frame["usia"].fillna(25).to_numpy(dtype=float) - 25) / 5,
        frame["reputasi_internasional"].fillna(1.5).to_numpy(dtype=float) - 1.5,
    ))
    return np.clip(values, -3.5, 3.5)


def _gaussian_kernel(left, right):
    distances = cdist(left, right, metric="sqeuclidean")
    distances *= -0.5 / 7.2**2
    return np.exp(distances, out=distances)


def fit_skill_basis(frame):
    values = _technical_attributes(frame)
    rng = np.random.default_rng(83)
    indices = rng.choice(len(values), size=min(420, len(values)), replace=False)
    anchors = values[indices]

    eigenvalues, eigenvectors = np.linalg.eigh(_gaussian_kernel(anchors, anchors))
    keep = eigenvalues > max(eigenvalues.max() * 1e-5, 1e-8)
    normalization = eigenvectors[:, keep] / np.sqrt(eigenvalues[keep] + 1e-4)
    return anchors, normalization


def transform_skill_basis(frame, basis):
    anchors, normalization = basis
    return _gaussian_kernel(_technical_attributes(frame), anchors) @ normalization


def technical_interactions(frame, *, compact=False):
    age = frame["usia"].fillna(25).to_numpy(dtype=float)
    potential = frame["potensi"].fillna(70).to_numpy(dtype=float)
    goalkeeper = frame[list(KEEPER_SKILLS)].mean(axis=1).ge(35).to_numpy()
    finance = frame[["nilai_pasar", "klausul_pelepasan", "gaji"]].to_numpy(dtype=float)
    observed = np.isfinite(finance) & (finance > 0)
    skill_groups = np.column_stack([
        frame[list(columns)].mean(axis=1).fillna(50).to_numpy(dtype=float) - 50
        for columns in SKILL_GROUPS.values()
    ])

    if compact:
        technical = _technical_attributes(frame)
        age_basis = _linear_splines(age, (16, 20, 22, 24, 26, 28, 30, 34, 40))
        potential_basis = _linear_splines(potential, (46, 55, 60, 65, 70, 75, 80, 85, 92))
        signals = technical[:, [3, 9, 13, 19, 21, 23, 25, 26, 34, 35]]
        age_signals = np.column_stack((
            technical[:, 34], goalkeeper, observed, signals[:, [2, 6]],
        ))
        skill_masks = np.column_stack((
            np.ones(len(frame)),
            goalkeeper,
            ~observed[:, 0],
            frame["posisi_utama"].isna(),
        ))

        return np.column_stack((
            _products(age_basis, potential_basis),
            _products(age_basis, age_signals),
            _products(observed, signals),
            _products(_quadratic_columns(skill_groups / 16), skill_masks),
        ))

    position_names = frame["posisi_utama"].fillna("Unknown").replace(POSITION_FAMILIES)
    position = np.column_stack([
        position_names.eq(name) for name in (*POOLED_POSITIONS, "Unknown")
    ])
    columns = [
        "reaksi", "ketenangan", "kontrol_bola", "umpan_pendek", "visi",
        "skill_dribel", "kekuatan", "kiper_menyelam", "potensi",
        "posisi_mental", "penyelesaian", "kesadaran_menjaga",
    ]
    core = (frame[columns].fillna(50).to_numpy(dtype=float) - 50) / 20
    skills = skill_groups / 20
    age_basis = _linear_splines(age, (16, 18, 20, 22, 23, 24, 25, 26, 27, 28, 30, 33, 37, 44))
    potential_basis = _linear_splines(potential, (46, 53, 58, 63, 68, 73, 78, 83, 89, 96))

    attack = frame[["penyelesaian", "posisi_mental", "tembakan_jarak_jauh"]].mean(axis=1).fillna(50)
    defense = frame[["kesadaran_menjaga", "tekel_berdiri", "intersepsi"]].mean(axis=1).fillna(50)
    midfield = frame[["visi", "kontrol_bola", "umpan_pendek", "umpan_panjang"]].mean(axis=1).fillna(50)
    role_scores = np.column_stack((
        (attack - midfield + 7) / 10,
        (defense - midfield + 4) / 10,
        np.zeros(len(frame)),
    ))
    role_weights = np.exp(role_scores - role_scores.max(axis=1, keepdims=True))
    role_weights /= role_weights.sum(axis=1, keepdims=True)
    missing_position = position_names.eq("Unknown").to_numpy()
    role_weights *= (missing_position & ~goalkeeper)[:, None]

    feature_products = _quadratic_columns(core[:, [0, 1, 2, 3, 5, 8, 9, 10, 11]])
    group_products = _quadratic_columns(skills)

    return np.column_stack((
        age_basis,
        potential_basis,
        _products(age_basis, potential_basis),
        _products(age_basis * (~goalkeeper)[:, None], ((potential - 70) / 10)[:, None]),
        _products(age_basis, goalkeeper[:, None]),
        _products(age_basis, position),
        _products(age_basis, core[:, [0, 1, 8]]),
        _products(observed, core),
        _products(observed, position),
        _products(observed, skills),
        _products(skills, goalkeeper[:, None]),
        _products(observed, age_basis),
        _products(role_weights, np.column_stack((core, skills, age_basis, observed))),
        feature_products,
        group_products,
        _products(feature_products, np.column_stack((goalkeeper, missing_position, ~observed[:, 0]))),
        _products(group_products, position),
    ))

def market_value_interactions(frame):
    age = frame["usia"].fillna(25).to_numpy(dtype=float)
    potential = frame["potensi"].fillna(70).to_numpy(dtype=float)
    market = frame["nilai_pasar"].fillna(0).clip(lower=0).to_numpy(dtype=float)
    market_observed = market > 0
    release_observed = frame["klausul_pelepasan"].gt(0).to_numpy()
    goalkeeper = frame[list(KEEPER_SKILLS)].mean(axis=1).ge(35).to_numpy()
    established = frame["reputasi_internasional"].fillna(1).gt(1).to_numpy()

    age_basis = _linear_splines(age, (16, 20, 23, 25, 28, 31, 35, 44))
    potential_basis = _linear_splines(potential, (46, 55, 61, 66, 71, 77, 84, 96))
    market_basis = _linear_splines(
        np.log1p(market), (9, 11.8, 12.6, 13.2, 13.8, 14.4, 15.0, 15.8, 16.8, 19)
    )
    market_basis *= market_observed[:, None]

    skills = frame[
        ["kontrol_bola", "umpan_pendek", "visi", "ketenangan", "reaksi"]
    ].fillna(50).to_numpy(dtype=float) / 20

    context = np.column_stack((
        age_basis,
        potential_basis,
        goalkeeper,
        established,
        market_observed,
        release_observed,
        skills,
        age_basis * goalkeeper[:, None],
    ))
    return _products(market_basis, context)


def fit_rating_gap_bounds(frame, target):
    ages = frame["usia"].to_numpy(dtype=float)
    gap = target.to_numpy(dtype=float) - frame["potensi"].to_numpy(dtype=float)
    valid = np.isfinite(ages) & np.isfinite(gap)
    ages, gap = ages[valid], gap[valid]
    if not len(gap):
        raise ValueError("Rating bounds require valid age, potential, and rating values.")

    older = gap[ages >= 35]
    fallback = older if len(older) >= 40 else gap
    bounds = {}

    for age in range(int(np.floor(ages.min())) - 2, int(np.ceil(ages.max())) + 3):
        group = gap[ages == age]
        if len(group) < 40:
            group = gap[np.abs(ages - age) <= 2]
        if len(group) >= 40:
            bounds[age] = (group.min(), group.max())

    return bounds, (fallback.min(), fallback.max())


def clip_rating_to_age_bounds(predictions, frame, rating_gap_bounds):
    bounds, fallback = rating_gap_bounds
    limits = np.asarray([bounds.get(age, fallback) for age in frame["usia"]])
    potential = frame["potensi"].to_numpy(dtype=float)
    clipped = np.clip(predictions, potential + limits[:, 0], potential + limits[:, 1])
    return np.where(np.isfinite(potential), clipped, predictions)