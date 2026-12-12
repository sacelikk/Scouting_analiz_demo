"""
4 Pozisyonluk Gelişmiş Moneyball Scouting Motoru
(Attacker, Midfielder, Defender, Goalkeeper)

Mimari:
1. Tarz (Style) vs. Kalite (Quality) ayrımı + türetilmiş metrikler (penaltısız gol, dönüşüm %, kurtarış %)
2. Bayesian Shrinkage (az dakikalı yedek düzeltmesi, M=600 dk)
3. Lig Zorluk Katsayısı (sadece Kalite/verimlilik katmanına uygulanır)
4. GMM (Gaussian Mixture Model) ile olasılıksal alt-rol dağılımı
5. LedoitWolf korelasyonsuz (whitened) uzayda Mahalanobis + Kosinüs Hibrit Benzerliği
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

SHRINKAGE_M = 600.0

LIG_KATSAYISI: dict[int, float] = {
    39: 1.00,   # Premier League
    140: 0.96,  # La Liga
    135: 0.94,  # Serie A
    78: 0.93,   # Bundesliga
    61: 0.88,   # Ligue 1
    94: 0.84,   # Primeira Liga
    88: 0.82,   # Eredivisie
    144: 0.80,  # Jupiler Pro League
    203: 0.80,  # Süper Lig
    40: 0.79,   # Championship
    204: 0.68,  # TFF 1. Lig
}

POZISYON_TR: dict[str, str] = {
    "Attacker": "Hücum / Forvet",
    "Midfielder": "Orta Saha",
    "Defender": "Savunma",
    "Goalkeeper": "Kaleci",
}

POSITION_CONFIGS: dict[str, dict[str, Any]] = {
    "Attacker": {
        "style_cols": [
            "shots_p90",
            "passes_p90",
            "key_passes_p90",
            "fouls_drawn_p90",
            "duels_total_p90",
            "def_actions_p90",
            "fouls_comm_p90",
        ],
        "quality_cols": [
            "np_goals_p90",
            "assists_p90",
            "conversion_pct",
            "shot_acc_pct",
            "key_passes_p90",
            "duels_win_pct",
        ],
        "league_scale_indices": [0, 1, 4],  # np_goals_p90, assists_p90, key_passes_p90
        "quality_weights": [0.30, 0.20, 0.14, 0.10, 0.08, 0.04],
        "n_roles": 4,
    },
    "Midfielder": {
        "style_cols": [
            "passes_p90",
            "key_passes_p90",
            "shots_p90",
            "fouls_drawn_p90",
            "tackles_p90",
            "interceptions_p90",
            "duels_total_p90",
        ],
        "quality_cols": [
            "assists_p90",
            "np_goals_p90",
            "key_passes_p90",
            "passes_p90",
            "duels_win_pct",
            "def_actions_p90",
        ],
        "league_scale_indices": [0, 1, 2],
        "quality_weights": [0.20, 0.15, 0.18, 0.14, 0.11, 0.08],
        "n_roles": 4,
    },
    "Defender": {
        "style_cols": [
            "tackles_p90",
            "interceptions_p90",
            "blocks_p90",
            "duels_total_p90",
            "passes_p90",
            "key_passes_p90",
            "fouls_drawn_p90",
            "fouls_comm_p90",
        ],
        "quality_cols": [
            "def_actions_p90",
            "duels_win_pct",
            "passes_p90",
            "assists_p90",
            "key_passes_p90",
        ],
        "league_scale_indices": [3, 4],
        "quality_weights": [0.28, 0.24, 0.16, 0.09, 0.09],
        "n_roles": 3,
    },
    "Goalkeeper": {
        "style_cols": [
            "saves_p90",
            "passes_p90",
            "conceded_p90",
            "duels_total_p90",
        ],
        "quality_cols": [
            "save_pct",
            "conceded_inv_p90",
            "passes_p90",
            "rating",
        ],
        "league_scale_indices": [],
        "quality_weights": [0.36, 0.26, 0.10, 0.14],
        "n_roles": 2,
    },
}

RADAR_AXES: list[tuple[str, list[str]]] = [
    ("Bitiricilik", ["np_goals_p90", "conversion_pct"]),
    ("Şut Tehdidi", ["shots_p90", "shots_on_p90"]),
    ("Yaratıcılık", ["assists_p90", "key_passes_p90"]),
    ("Pas Hacmi", ["passes_p90", "key_passes_p90"]),
    ("Savunma & Pres", ["tackles_p90", "interceptions_p90", "blocks_p90"]),
    ("Fizik & Birebir", ["duels_won_p90", "duels_win_pct", "fouls_drawn_p90"]),
]


def prepare_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Ham CSV'den türetilmiş futbol metriklerini güvenli şekilde hesaplar."""
    df = df_raw.copy()
    # API-Football bazı oyuncuları 'Forward', bazılarını 'Attacker' diye etiketliyor -> tekilleştir
    df["position"] = df["position"].replace({"Forward": "Attacker"})
    num_cols = [
        "age", "minutes", "rating", "goals_total", "goals_assists",
        "goals_conceded", "goals_saves", "shots_total", "shots_on",
        "penalty_scored", "passes_total", "passes_key", "passes_accuracy",
        "tackles_total", "tackles_blocks", "tackles_interceptions",
        "duels_total", "duels_won", "dribbles_attempts", "dribbles_success",
        "fouls_drawn", "fouls_committed", "goals_p90", "assists_p90",
        "shots_p90", "shots_on_p90", "passes_p90", "key_passes_p90",
        "tackles_p90", "blocks_p90", "interceptions_p90", "duels_won_p90",
        "duels_win_pct", "dribbles_succ_p90", "dribbles_success_pct", "fouls_drawn_p90",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    mins = df["minutes"].replace(0, np.nan)
    shots = df["shots_total"].replace(0, np.nan)

    df["np_goals_p90"] = (((df["goals_total"] - df["penalty_scored"]).clip(lower=0)) * 90.0 / mins).fillna(0.0)
    df["conversion_pct"] = (df["goals_total"] * 100.0 / shots).fillna(0.0).clip(0, 100)
    df["shot_acc_pct"] = (df["shots_on"] * 100.0 / shots).fillna(0.0).clip(0, 100)
    df["dribbles_att_p90"] = (df["dribbles_attempts"] * 90.0 / mins).fillna(0.0)
    df["duels_total_p90"] = (df["duels_total"] * 90.0 / mins).fillna(0.0)
    df["def_actions_p90"] = df["tackles_p90"] + df["interceptions_p90"] + 0.5 * df["blocks_p90"]
    df["fouls_comm_p90"] = (df["fouls_committed"] * 90.0 / mins).fillna(0.0)

    df["saves_p90"] = (df["goals_saves"] * 90.0 / mins).fillna(0.0)
    df["conceded_p90"] = (df["goals_conceded"] * 90.0 / mins).fillna(0.0)
    df["conceded_inv_p90"] = -df["conceded_p90"]
    gk_den = (df["goals_saves"] + df["goals_conceded"]).replace(0, np.nan)
    df["save_pct"] = (df["goals_saves"] * 100.0 / gk_den).fillna(0.0).clip(0, 100)

    df["passes_accuracy"] = df["passes_accuracy"].clip(0, 100)
    df["duels_win_pct"] = df["duels_win_pct"].clip(0, 100)
    df["dribbles_success_pct"] = df["dribbles_success_pct"].clip(0, 100)
    df["league_coef"] = df["league_id"].map(LIG_KATSAYISI).fillna(0.78)
    return df


def _bayesian_shrinkage(mat: np.ndarray, mins: np.ndarray, m: float = SHRINKAGE_M) -> np.ndarray:
    mean_vec = mat.mean(axis=0)
    w = mins[:, None]
    return (w * mat + m * mean_vec) / (w + m)


def _scale_robust(mat: np.ndarray) -> np.ndarray:
    return np.clip(RobustScaler().fit_transform(mat), -3.5, 3.5)


def _whiten_space(X: np.ndarray) -> np.ndarray:
    if len(X) < 5:
        return X.copy()
    lw = LedoitWolf().fit(X)
    eigvals, eigvecs = np.linalg.eigh(lw.precision_)
    eigvals = np.maximum(eigvals, 1e-8)
    return X @ (eigvecs * np.sqrt(eigvals))


def _whitened_similarity(W: np.ndarray, ref_i: int) -> np.ndarray:
    diff = W - W[ref_i]
    d = np.linalg.norm(diff, axis=1)
    mah_sim = np.exp(-d / (2.6 * math.sqrt(W.shape[1])))

    norms = np.linalg.norm(W, axis=1)
    denom = np.maximum(norms * norms[ref_i], 1e-8)
    wcos = np.clip((W @ W[ref_i]) / denom, -1.0, 1.0)
    wcos_sim = (wcos + 1.0) / 2.0

    return np.round((0.58 * mah_sim + 0.42 * wcos_sim) * 100.0, 1)


def _assign_role_names(position: str, means: np.ndarray) -> dict[int, str]:
    k = len(means)
    remaining = set(range(k))
    names: dict[int, str] = {}

    if position == "Attacker" and k == 4:
        # 0:shots, 1:passes, 2:key_passes, 3:fouls_drawn, 4:duels, 5:def_act, 6:fouls_comm
        c1 = max(remaining, key=lambda c: means[c][1] + 1.2 * means[c][2] - 0.3 * means[c][6])
        names[c1] = "Yaratıcı / Komple Hücumcu"
        remaining.remove(c1)

        c2 = max(remaining, key=lambda c: means[c][0] - 0.6 * means[c][1] + 0.4 * means[c][4])
        names[c2] = "Santrfor / Bitirici"
        remaining.remove(c2)

        c3 = max(remaining, key=lambda c: means[c][5] + 0.5 * means[c][1] + 0.4 * means[c][6])
        names[c3] = "Pres / Çalışkan Forvet"
        remaining.remove(c3)

        for c in remaining:
            names[c] = "Hedef / Gezgin Forvet"
    elif position == "Midfielder" and k == 4:
        # 0:passes, 1:key_passes, 2:shots, 3:fouls_drawn, 4:tackles, 5:interceptions, 6:duels
        c1 = max(remaining, key=lambda c: means[c][1] + means[c][2] + 0.6 * means[c][3])
        names[c1] = "10 No / Yaratıcı Oyun Kurucu"
        remaining.remove(c1)

        c2 = max(remaining, key=lambda c: means[c][4] + means[c][5] + 0.5 * means[c][6] - 0.5 * means[c][2])
        names[c2] = "6 No / Kesici & Süpürücü"
        remaining.remove(c2)

        c3 = max(remaining, key=lambda c: means[c][0] - 0.3 * means[c][4])
        names[c3] = "Tempo / Pasör Orta Saha"
        remaining.remove(c3)

        for c in remaining:
            names[c] = "8 No / Box-to-Box"
    elif position == "Defender" and k == 3:
        # 0:tackles, 1:interceptions, 2:blocks, 3:duels, 4:passes, 5:key_passes, 6:fouls_drawn, 7:fouls_comm
        c1 = max(remaining, key=lambda c: means[c][5] + means[c][6])
        names[c1] = "Hücumcu Bek"
        remaining.remove(c1)

        c2 = max(remaining, key=lambda c: means[c][4] - 0.4 * means[c][2])
        names[c2] = "Pasör Stoper"
        remaining.remove(c2)

        for c in remaining:
            names[c] = "Kesici / Fiziksel Stoper"
    elif position == "Goalkeeper" and k == 2:
        # 0:saves, 1:passes, 2:conceded, 3:duels
        c1 = max(remaining, key=lambda c: means[c][1])
        names[c1] = "Oyun Kuran Kaleci"
        remaining.remove(c1)
        for c in remaining:
            names[c] = "Çizgi / Refleks Kalecisi"
    else:
        for c in range(k):
            names[c] = f"Rol #{c + 1}"

    return names


class PositionModel:
    """Tek bir pozisyon için eğitilmiş Tarz/Kalite + GMM + Whitened Mahalanobis modeli."""

    def __init__(self, position: str, df_pos: pd.DataFrame):
        self.position = position
        self.df = df_pos.reset_index(drop=True)
        cfg = POSITION_CONFIGS[position]

        mins = self.df["minutes"].to_numpy(dtype=float)
        lig_k = self.df["league_coef"].to_numpy(dtype=float)
        ratings = self.df["rating"].to_numpy(dtype=float)

        style_raw = self.df[cfg["style_cols"]].to_numpy(dtype=float)
        qual_raw = self.df[cfg["quality_cols"]].to_numpy(dtype=float)

        style_shrunk = _bayesian_shrinkage(style_raw, mins)
        qual_shrunk = _bayesian_shrinkage(qual_raw, mins)

        lig_ceviri = 0.70 + 0.30 * lig_k
        for idx in cfg["league_scale_indices"]:
            qual_shrunk[:, idx] *= lig_ceviri

        self.style_z = _scale_robust(style_shrunk)
        self.qual_z = _scale_robust(qual_shrunk)
        rating_z = _scale_robust(_bayesian_shrinkage(ratings[:, None], mins)).ravel()

        # Korelasyonsuz (Whitened) uzaylar
        self.style_w = _whiten_space(self.style_z)
        self.qual_w = _whiten_space(self.qual_z)

        # Lig ayarlı Kalite Skoru (0..100)
        q_weights = np.array(cfg["quality_weights"], dtype=float)
        q_raw_score = (self.qual_z @ q_weights) + (0.14 * rating_z) + (lig_k - 0.90) * 1.4
        q_lo, q_hi = np.percentile(q_raw_score, 2), np.percentile(q_raw_score, 98)
        self.quality_scores = np.round(
            np.clip((q_raw_score - q_lo) / max(q_hi - q_lo, 1e-6) * 80.0 + 15.0, 10.0, 99.0), 1
        )
        self.df["kalite_skoru"] = self.quality_scores

        # GMM Olasılıksal Rol Profili
        n_roles = min(cfg["n_roles"], max(1, len(self.df) // 8))
        if n_roles >= 2:
            gmm = GaussianMixture(
                n_components=n_roles, covariance_type="full", random_state=42, n_init=5
            )
            gmm.fit(self.style_z)
            self.role_probs = gmm.predict_proba(self.style_z)
            self.role_names = _assign_role_names(position, gmm.means_)
        else:
            self.role_probs = np.ones((len(self.df), 1))
            self.role_names = {0: POZISYON_TR.get(position, position)}

        primary_roles = []
        role_breakdowns = []
        for i in range(len(self.df)):
            probs = self.role_probs[i]
            ordered = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
            primary_roles.append(self.role_names[ordered[0][0]])
            parts = [f"{self.role_names[c]} %{round(p * 100)}" for c, p in ordered[:2] if p >= 0.15]
            role_breakdowns.append(" | ".join(parts))

        self.df["ana_rol"] = primary_roles
        self.df["rol_dagilimi"] = role_breakdowns

        # 6 eksenli pozisyon içi yüzdelik dilimler (Radar Grafiği için)
        self.radar_df = pd.DataFrame(index=self.df.index)
        for axis_label, cols in RADAR_AXES:
            pct_list = [self.df[c].rank(pct=True) * 98.0 + 1.0 for c in cols]
            self.radar_df[axis_label] = np.round(np.mean(pct_list, axis=0), 1)

        self.id_to_idx = {int(pid): i for i, pid in enumerate(self.df["player_id"].tolist())}

    def query_similar(
        self,
        player_id: int,
        style_weight: float = 0.62,
        target_leagues: list[str] | None = None,
        max_age: int = 40,
        min_minutes: int = 450,
    ) -> tuple[pd.Series, pd.DataFrame]:
        ref_i = self.id_to_idx[int(player_id)]
        tarz_sim = _whitened_similarity(self.style_w, ref_i)
        kalite_sim = _whitened_similarity(self.qual_w, ref_i)
        genel_sim = np.round(style_weight * tarz_sim + (1.0 - style_weight) * kalite_sim, 1)

        res = self.df.copy()
        res["tarz_benzerlik"] = tarz_sim
        res["kalite_benzerlik"] = kalite_sim
        res["genel_benzerlik"] = genel_sim

        ref_row = res.iloc[ref_i]

        mask = (res["player_id"] != int(player_id)) & (res["minutes"] >= min_minutes)
        mask &= (res["age"].isna()) | (res["age"] <= max_age)
        if target_leagues:
            mask &= res["league_name"].isin(target_leagues)

        matches = res[mask].sort_values(
            by=["genel_benzerlik", "kalite_skoru"], ascending=[False, False]
        )
        return ref_row, matches

    def get_radar_values(self, player_id: int) -> dict[str, float]:
        idx = self.id_to_idx[int(player_id)]
        return self.radar_df.iloc[idx].to_dict()


class ScoutingEngine:
    """Tüm 4 pozisyon modelini yöneten ana motor."""

    def __init__(self, df_raw: pd.DataFrame):
        self.df = prepare_dataframe(df_raw)
        self.models: dict[str, PositionModel] = {}
        self.player_position: dict[int, str] = {}

        for pos in POSITION_CONFIGS:
            sub = self.df[self.df["position"] == pos]
            if len(sub) >= 4:
                self.models[pos] = PositionModel(pos, sub)
                for pid in sub["player_id"].tolist():
                    self.player_position[int(pid)] = pos

    def get_all_players_summary(self) -> pd.DataFrame:
        frames = [m.df for m in self.models.values()]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def find_similar(
        self,
        player_id: int,
        style_weight: float = 0.62,
        target_leagues: list[str] | None = None,
        max_age: int = 40,
        min_minutes: int = 450,
    ) -> tuple[pd.Series, pd.DataFrame, PositionModel]:
        pos = self.player_position[int(player_id)]
        model = self.models[pos]
        ref_row, matches = model.query_similar(
            player_id=player_id,
            style_weight=style_weight,
            target_leagues=target_leagues,
            max_age=max_age,
            min_minutes=min_minutes,
        )
        return ref_row, matches, model
