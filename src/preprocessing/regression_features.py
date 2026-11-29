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


def build_rating_features(frame):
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
        membership = frame["posisi_utama"].eq(position)
        group = position.split()[0]

        for name in ("pace", "shooting", "passing", "control", "defending"):
            derived[f"position_{position}_x_{name}"] = membership * skills[name]

        for column in POSITION_SKILLS[group]:
            value = frame[column] - 50
            if column in ("kiper_posisi", "kiper_refleks"):
                value = value.fillna(skills["keeping"])
            derived[f"position_{position}_x_{column}"] = membership * value

        for column in FINANCIAL_KNOTS:
            derived[f"position_{position}_x_{column}"] = (
                membership * derived[f"{column}_positive_log"]
            )

    engineered = pd.DataFrame(derived, index=frame.index, dtype=np.float64)
    return pd.concat([frame.assign(level_liga=tier), engineered], axis=1)