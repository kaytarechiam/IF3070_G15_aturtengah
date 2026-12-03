import numpy as np
import pandas as pd


KEEPER_SKILLS = ("kiper_menyelam", "kiper_menangkap", "kiper_menendang")

SKILL_GROUPS = {
    "pace": ("akselerasi", "kecepatan_sprint"),
    "shooting": ("penyelesaian", "kekuatan_tembakan", "tembakan_jarak_jauh", "posisi_mental"),
    "passing": ("umpan_pendek", "umpan_panjang", "visi", "umpan_silang"),
    "control": ("kontrol_bola", "skill_dribel", "kelincahan"),
    "defending": ("intersepsi", "kesadaran_menjaga", "tekel_berdiri", "tekel_meluncur"),
    "keeping": KEEPER_SKILLS,
}

FINANCIAL_KNOTS = {
    "gaji": (500, (7.5, 9.0, 10.8)),
    "nilai_pasar": (30_000, (13.0, 14.5, 16.0)),
    "klausul_pelepasan": (12_000, (13.0, 14.5, 16.5)),
}

ATTRIBUTE_KNOTS = {
    "reaksi": (52, 64, 75),
    "potensi": (62, 71, 78),
    "usia": (21, 25, 30),
    "ketenangan": (48, 62, 76),
}

POSITIONS = (
    "Bek Kanan", "Bek Kiri", "Bek Tengah", "Gelandang Bertahan", "Gelandang Kanan",
    "Gelandang Kiri", "Gelandang Serang", "Gelandang Tengah", "Kiper",
    "Penyerang Sayap Kanan", "Penyerang Sayap Kiri", "Penyerang Tengah",
)

POSITION_FAMILIES = {
    "Bek Kanan": "Bek Samping",
    "Bek Kiri": "Bek Samping",
    "Gelandang Kanan": "Gelandang Sayap",
    "Gelandang Kiri": "Gelandang Sayap",
    "Penyerang Sayap Kanan": "Penyerang Sayap",
    "Penyerang Sayap Kiri": "Penyerang Sayap",
}

POOLED_POSITIONS = tuple(sorted({
    POSITION_FAMILIES.get(position, position)
    for position in POSITIONS
}))

TECHNICAL_SKILLS = (
    "umpan_silang", "penyelesaian", "akurasi_sundulan", "umpan_pendek",
    "tendangan_voli", "skill_dribel", "lengkung_bola", "akurasi_tendangan_bebas",
    "umpan_panjang", "kontrol_bola", "akselerasi", "kecepatan_sprint",
    "kelincahan", "reaksi", "keseimbangan", "kekuatan_tembakan", "lompatan",
    "stamina", "kekuatan", "tembakan_jarak_jauh", "agresivitas", "intersepsi",
    "posisi_mental", "visi", "penalti", "ketenangan", "kesadaran_menjaga",
    "tekel_berdiri", "tekel_meluncur", "kiper_menyelam", "kiper_menangkap",
    "kiper_menendang", "kiper_posisi", "kiper_refleks",
)

POSITION_SKILLS = {
    "Bek": (
        "kesadaran_menjaga", "intersepsi", "tekel_berdiri", "tekel_meluncur",
        "akurasi_sundulan", "kekuatan", "kecepatan_sprint", "umpan_silang", "umpan_pendek",
    ),
    "Gelandang": (
        "umpan_pendek", "umpan_panjang", "visi", "kontrol_bola", "skill_dribel",
        "intersepsi", "penyelesaian", "posisi_mental", "tembakan_jarak_jauh", "stamina",
    ),
    "Penyerang": (
        "penyelesaian", "posisi_mental", "kontrol_bola", "skill_dribel", "kecepatan_sprint",
        "akurasi_sundulan", "ketenangan", "kekuatan_tembakan", "umpan_silang", "reaksi",
    ),
    "Kiper": (*KEEPER_SKILLS, "kiper_posisi", "kiper_refleks"),
}


def player_groups(frame):
    tier = frame["level_liga"].round()
    keeper_score = frame[list(KEEPER_SKILLS)].mean(axis=1)
    role = frame["posisi_utama"].fillna("Unknown").str.split().str[0]
    role = role.mask(role.eq("Unknown") & keeper_score.ge(35), "Kiper")
    return role, tier


def build_rating_features(frame, *, pooled_positions=False):
    role, tier = player_groups(frame)
    age = frame["usia"] - 25
    potential = frame["potensi"] - 70
    skills = {
        name: frame[list(columns)].mean(axis=1) - 50
        for name, columns in SKILL_GROUPS.items()
    }
    keeper_profile = skills["keeping"].ge(-15)

    derived = {
        **{f"tier_{value}": tier.eq(value) for value in (2, 3, 4)},
        "league_missing": tier.isna(),
        "keeper_profile": keeper_profile,
        "keeper_profile_skill": keeper_profile * skills["keeping"],
        "age_squared": (age / 5) ** 2,
        "age_x_potential": age * potential,
        **{f"{name}_score": score for name, score in skills.items()},
    }

    for column in (
        "nilai_pasar", "klausul_pelepasan", "akselerasi", "tinggi_cm",
        "berat_kg", "kiper_posisi", "kiper_refleks",
    ):
        derived[f"{column}_missing"] = frame[column].isna()

    for column in ("nilai_pasar", "gaji"):
        derived[f"{column}_zero"] = frame[column].eq(0)

    for group in POSITION_SKILLS:
        membership = role.eq(group)
        derived[f"role_{group}"] = membership
        for name, score in skills.items():
            derived[f"{group}_x_{name}"] = membership * score
        for column in ("potensi", "reaksi", "ketenangan", "usia"):
            derived[f"{group}_x_{column}"] = membership * frame[column]

    for column, (floor, knots) in FINANCIAL_KNOTS.items():
        positive = frame[column].gt(0)
        log_value = np.log1p(frame[column].clip(lower=floor)).where(positive, 0.0)
        derived[f"{column}_positive_log"] = log_value
        derived[f"{column}_x_age"] = log_value * age
        derived[f"{column}_x_potential"] = log_value * potential

        for knot in knots:
            derived[f"{column}_hinge_{knot}"] = (log_value - knot).clip(lower=0)
        for value in (2, 3, 4):
            derived[f"{column}_x_tier_{value}"] = log_value * tier.eq(value)

    for column, knots in ATTRIBUTE_KNOTS.items():
        for knot in knots:
            derived[f"{column}_hinge_{knot}"] = (frame[column] - knot).clip(lower=0)

    for position in POSITIONS:
        position_labels = frame["posisi_utama"]
    position_names = POSITIONS

    if pooled_positions:
        position_labels = position_labels.replace(POSITION_FAMILIES)
        position_names = POOLED_POSITIONS

    for position in position_names:
        membership = position_labels.eq(position)
        group = position.split()[0]
        skill_columns = TECHNICAL_SKILLS if pooled_positions else POSITION_SKILLS[group]

        for name in ("pace", "shooting", "passing", "control", "defending"):
            derived[f"position_{position}_x_{name}"] = membership * skills[name]

        for column in skill_columns:
            value = frame[column] - 50
            if column in ("kiper_posisi", "kiper_refleks"):
                value = value.fillna(skills["keeping"])
            elif column == "akselerasi":
                value = value.fillna(frame["kecepatan_sprint"] - 50)

            derived[f"position_{position}_x_{column}"] = membership * value

        for column in FINANCIAL_KNOTS:
            derived[f"position_{position}_x_{column}"] = (
                membership * derived[f"{column}_positive_log"]
            )

    engineered = pd.DataFrame(derived, index=frame.index, dtype=np.float64)
    return pd.concat([frame.assign(level_liga=tier), engineered], axis=1)

def build_position_masked_features(frame):
    engineered = build_rating_features(frame, pooled_positions=True)
    missing = engineered["posisi_utama"].isna().astype(float)

    common_columns = [
        column
        for column in engineered.select_dtypes(include="number").columns
        if column not in {"posisi_utama", "kaki_dominan", "tipe_badan"}
        and not column.startswith("position_")
    ]

    missing_interactions = (
        engineered[common_columns]
        .fillna(0)
        .mul(missing, axis=0)
        .add_prefix("missing_position_x_")
    )

    return pd.concat([engineered, missing_interactions], axis=1)


def make_position_masked_training(raw_features, target):
    if not raw_features.index.equals(target.index):
        raise ValueError("Training features and targets must have identical indices.")

    known_position = raw_features["posisi_utama"].notna()
    masked_rows = raw_features.loc[known_position].assign(posisi_utama=np.nan)

    augmented_features = pd.concat([raw_features, masked_rows], ignore_index=True)
    augmented_target = pd.concat([target, target.loc[known_position]], ignore_index=True)

    return build_position_masked_features(augmented_features), augmented_target


TECHNICAL_BASIS_COLUMNS = (
    *TECHNICAL_SKILLS,
    "usia",
    "potensi",
    "reputasi_internasional",
)

TECHNICAL_SCORE_PAIRS = (
    ("passing", "control"),
    ("control", "shooting"),
    ("pace", "control"),
    ("pace", "defending"),
    ("defending", "passing"),
    ("keeping", "keeping"),
)


def add_technical_skill_interactions(engineered):
    age = engineered["usia"]
    potential = engineered["potensi"] - 70
    missing_market = engineered["nilai_pasar"].fillna(0).le(0)

    derived = {
        f"potential_x_age_hinge_{knot}": potential * (age - knot).clip(lower=0)
        for knot in ATTRIBUTE_KNOTS["usia"]
    }

    for first, second in TECHNICAL_SCORE_PAIRS:
        derived[f"technical_{first}_x_{second}"] = (
            engineered[f"{first}_score"] * engineered[f"{second}_score"]
        )

    for group in SKILL_GROUPS:
        derived[f"market_unavailable_x_{group}"] = (
            missing_market * engineered[f"{group}_score"]
        )

    interactions = pd.DataFrame(
        derived, index=engineered.index, dtype=float
    ).fillna(0.0)
    return pd.concat([engineered, interactions], axis=1)


class TechnicalSkillBasis:
    def __init__(self, *, n_anchors, bandwidth, block_weight, seed):
        self.n_anchors = n_anchors
        self.bandwidth = bandwidth
        self.block_weight = block_weight
        self.seed = seed

    def _scale_inputs(self, inputs):
        values = inputs.fillna(self.input_medians_).to_numpy(dtype=float)
        return (values - self.input_mean_) / self.input_scale_

    def _kernel(self, left, right):
        squared_distances = (
            np.sum(left ** 2, axis=1)[:, None]
            + np.sum(right ** 2, axis=1)[None, :]
            - 2.0 * (left @ right.T)
        )
        np.maximum(squared_distances, 0.0, out=squared_distances)
        return np.exp(-squared_distances / (2.0 * self.bandwidth ** 2))

    def fit(self, frame):
        inputs = frame[list(TECHNICAL_BASIS_COLUMNS)]
        self.input_medians_ = inputs.median().fillna(0.0)
        values = inputs.fillna(self.input_medians_).to_numpy(dtype=float)
        self.input_mean_ = values.mean(axis=0)
        input_std = values.std(axis=0)
        self.input_scale_ = np.where(input_std > 0.0, input_std, 1.0)
        scaled = self._scale_inputs(inputs)

        anchor_indices = np.random.default_rng(self.seed).choice(
            len(scaled), size=min(self.n_anchors, len(scaled)), replace=False
        )
        self.anchors_ = scaled[anchor_indices]
        anchor_kernel = self._kernel(self.anchors_, self.anchors_)
        eigenvalues, eigenvectors = np.linalg.eigh(anchor_kernel)
        inverse_roots = 1.0 / np.sqrt(eigenvalues.clip(min=1e-8))
        self.projection_ = (eigenvectors * inverse_roots) @ eigenvectors.T

        basis = self._kernel(scaled, self.anchors_) @ self.projection_
        self.basis_mean_ = basis.mean(axis=0)
        basis_std = basis.std(axis=0)
        self.basis_scale_ = np.where(basis_std > 1e-8, basis_std, 1.0)
        return self

    def transform(self, frame):
        scaled = self._scale_inputs(frame[list(TECHNICAL_BASIS_COLUMNS)])
        basis = self._kernel(scaled, self.anchors_) @ self.projection_
        return self.block_weight * (basis - self.basis_mean_) / self.basis_scale_