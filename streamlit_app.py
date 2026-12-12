"""
Oyuncu Benzerlik & Rol Analizi — Kulüp Sunum Arayüzü (Streamlit)

Yerel çalıştırma:
  1) Veritabanından CSV üret: python export_snapshot.py
  2) Uygulamayı aç:           streamlit run streamlit_app.py
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scout_engine import POZISYON_TR, RADAR_AXES, ScoutingEngine

# Kulüp sunumu için başlığı buradan kolayca değiştirebilirsin
APP_TITLE = "Oyuncu Benzerlik & Rol Analizi"
APP_SUBTITLE = "Çok Boyutlu İstatistiksel Eşleşme • GMM Rol Profili • Lig Ayarlı Performans Değerlendirmesi"

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "players_2024.csv"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2.2rem; }
      .ref-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.11), rgba(16, 26, 39, 0.96));
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 16px;
        padding: 20px 24px;
        margin: 8px 0 18px 0;
        display: flex;
        flex-direction: column;
        gap: 16px;
        box-sizing: border-box;
        width: 100%;
        overflow: hidden;
      }
      .ref-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
      }
      .ref-left { min-width: 0; }
      .ref-name {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
        margin-bottom: 6px;
      }
      .ref-meta {
        font-size: 0.95rem;
        color: #cbd5e1;
      }
      .role-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.36);
        border-radius: 999px;
        padding: 5px 14px;
        font-size: 0.84rem;
        font-weight: 600;
        white-space: nowrap;
      }
      .ref-kpis {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
        gap: 12px;
        width: 100%;
        box-sizing: border-box;
      }
      .kpi-box {
        background: rgba(7, 12, 19, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 12px 14px;
        text-align: center;
        min-width: 0;
        box-sizing: border-box;
      }
      .kpi-label {
        font-size: 0.75rem;
        color: #94a3b8;
        margin-bottom: 4px;
        white-space: nowrap;
      }
      .kpi-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f8fafc;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
      }
      .kpi-value.accent { color: #34d399; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Analiz modelleri hazırlanıyor (GMM + Mahalanobis)...")
def load_engine(cache_version: str = "v2_clean_1663") -> ScoutingEngine | None:
    _ = cache_version
    if not DATA_PATH.exists():
        return None
    df_raw = pd.read_csv(DATA_PATH)
    return ScoutingEngine(df_raw)


def build_radar_figure(ref_name: str, ref_vals: dict[str, float], cand_name: str, cand_vals: dict[str, float]) -> go.Figure:
    axes = [label for label, _ in RADAR_AXES]
    r_ref = [ref_vals.get(a, 0.0) for a in axes] + [ref_vals.get(axes[0], 0.0)]
    r_cand = [cand_vals.get(a, 0.0) for a in axes] + [cand_vals.get(axes[0], 0.0)]
    theta = axes + [axes[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=r_ref,
            theta=theta,
            fill="toself",
            name=ref_name,
            line=dict(color="#10b981", width=2.5),
            fillcolor="rgba(16, 185, 129, 0.24)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=r_cand,
            theta=theta,
            fill="toself",
            name=cand_name,
            line=dict(color="#38bdf8", width=2.5),
            fillcolor="rgba(56, 189, 248, 0.20)",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(16, 26, 39, 0.55)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.2)", tickfont=dict(size=10)),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.2)", tickfont=dict(size=12, color="#e2e8f0")),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f1f5f9"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
        margin=dict(l=45, r=45, t=25, b=45),
        height=390,
    )
    return fig


def build_compare_metrics_df(ref_row: pd.Series, cand_row: pd.Series) -> pd.DataFrame:
    pos = ref_row["position"]
    if pos == "Goalkeeper":
        metric_defs = [
            ("Kurtarış / 90 dk", "saves_p90", False),
            ("Kurtarış %", "save_pct", True),
            ("Yenilen Gol / 90 dk", "conceded_p90", False),
            ("Pas / 90 dk", "passes_p90", False),
            ("Sezon Reytingi", "rating", False),
        ]
    else:
        metric_defs = [
            ("Penaltısız Gol / 90 dk", "np_goals_p90", False),
            ("Asist / 90 dk", "assists_p90", False),
            ("Şut / 90 dk", "shots_p90", False),
            ("İsabetli Şut / 90 dk", "shots_on_p90", False),
            ("Gole Dönüşüm %", "conversion_pct", True),
            ("Kilit Pas / 90 dk", "key_passes_p90", False),
            ("Pas / 90 dk", "passes_p90", False),
            ("Kazanılan Faul / 90 dk", "fouls_drawn_p90", False),
            ("Top Kapma / 90 dk", "tackles_p90", False),
            ("Pas Arası / 90 dk", "interceptions_p90", False),
            ("Blok / 90 dk", "blocks_p90", False),
            ("İkili Mücadele %", "duels_win_pct", True),
            ("Sezon Reytingi", "rating", False),
        ]

    rows = []
    for label, col, is_pct in metric_defs:
        rv = float(ref_row.get(col, 0) or 0)
        cv = float(cand_row.get(col, 0) or 0)
        fmt = (lambda v: f"%{v:.1f}") if is_pct else (lambda v: f"{v:.2f}")
        rows.append(
            {
                "Metrik": label,
                f"Referans ({ref_row['name']})": fmt(rv),
                f"Aday ({cand_row['name']})": fmt(cv),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    engine = load_engine()
    if engine is None:
        st.error(
            "`data/players_2024.csv` dosyası bulunamadı. Önce proje klasöründe `python export_snapshot.py` "
            "komutunu çalıştırarak PostgreSQL verilerini dışa aktar."
        )
        st.stop()

    all_df = engine.get_all_players_summary()
    all_leagues = sorted(all_df["league_name"].dropna().unique().tolist())

    # ======================== SIDEBAR FİLTRELER ========================
    with st.sidebar:
        st.header("Analiz Kontrolleri")

        pos_options = ["Tümü", "Attacker", "Midfielder", "Defender", "Goalkeeper"]
        selected_pos = st.selectbox(
            "1. Pozisyon Filtresi",
            options=pos_options,
            format_func=lambda x: "Tüm Pozisyonlar" if x == "Tümü" else POZISYON_TR.get(x, x),
        )

        selectable = all_df if selected_pos == "Tümü" else all_df[all_df["position"] == selected_pos]
        selectable = selectable[selectable["minutes"] >= 450].sort_values(
            by=["kalite_skoru", "minutes"], ascending=[False, False]
        )

        if selectable.empty:
            st.warning("Bu pozisyonda yeterli dakikalı oyuncu bulunamadı.")
            st.stop()

        selectable = selectable.copy()
        selectable["label"] = selectable.apply(
            lambda r: f"{r['name']} — {r['team_name']} ({r['league_name']}, {int(r['age']) if pd.notna(r['age']) and r['age'] > 0 else '-'}y)",
            axis=1,
        )

        selected_label = st.selectbox("2. Referans Oyuncu Seç (Yazarak Ara)", options=selectable["label"].tolist())
        ref_player_id = int(selectable.loc[selectable["label"] == selected_label, "player_id"].iloc[0])

        st.divider()
        st.subheader("Aday Filtreleri")
        target_leagues = st.multiselect(
            "Hedef Ligler (boş = tüm ligler)",
            options=all_leagues,
            default=[],
            placeholder="Lig seçin...",
        )
        max_age = st.slider("Maksimum Yaş", min_value=18, max_value=38, value=38, step=1)
        min_minutes = st.slider("Minimum Dakika (Adaylar)", min_value=270, max_value=1800, value=450, step=90)
        style_pct = st.slider(
            "Tarz vs. Kalite Ağırlığı (% Tarz)",
            min_value=30,
            max_value=90,
            value=62,
            step=2,
            help="Yüksek değer oyun tarzına (rol ikizine), düşük değer verimlilik/kalite seviyesine daha fazla ağırlık verir.",
        )

        st.divider()
        st.caption(f"**Veri Havuzu (2024/25):** {len(all_df):,} oyuncu • {len(all_leagues)} lig")

    # ======================== MODEL HESABI ========================
    ref_row, matches, pos_model = engine.find_similar(
        player_id=ref_player_id,
        style_weight=style_pct / 100.0,
        target_leagues=target_leagues if target_leagues else None,
        max_age=max_age,
        min_minutes=min_minutes,
    )

    # ======================== REFERANS KARTI (FOTOSUZ, TAM METİN) ========================
    age_str = f"{int(ref_row['age'])} yaş" if pd.notna(ref_row["age"]) and ref_row["age"] > 0 else "-"
    pos_tr = POZISYON_TR.get(ref_row["position"], ref_row["position"])
    mins_fmt = f"{int(ref_row['minutes']):,}".replace(",", ".")

    st.markdown(
        f"""
        <div class="ref-card">
          <div class="ref-top">
            <div class="ref-left">
              <div class="ref-name">{html.escape(str(ref_row['name']))}</div>
              <div class="ref-meta">
                <strong>{html.escape(str(ref_row['team_name']))}</strong> •
                {html.escape(str(ref_row['league_name']))} •
                {html.escape(str(pos_tr))} • {age_str}
              </div>
            </div>
            <span class="role-pill">GMM Rolü: {html.escape(str(ref_row['rol_dagilimi']))}</span>
          </div>
          <div class="ref-kpis">
            <div class="kpi-box">
              <div class="kpi-label">Kalite Skoru</div>
              <div class="kpi-value accent">{ref_row['kalite_skoru']:.1f} / 100</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">Süre</div>
              <div class="kpi-value">{mins_fmt} dk</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">Gol / Asist</div>
              <div class="kpi-value">{int(ref_row['goals_total'])}G / {int(ref_row['goals_assists'])}A</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">Sezon Reytingi</div>
              <div class="kpi-value">{ref_row['rating']:.2f}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ======================== 3 ANA SEKME ========================
    tab_sim, tab_gems, tab_method = st.tabs(
        ["Benzer Oyuncular & Radar", "Genç Yetenek Keşfi (U24)", "Model Metodolojisi"]
    )

    with tab_sim:
        if matches.empty:
            st.warning("Seçili filtrelere uyan aday bulunamadı. Yaş, lig veya minimum dakika filtresini genişlet.")
        else:
            top_n = matches.head(20).copy()
            st.subheader(f"{ref_row['name']} Profiline En Benzer Oyuncular ({len(matches)} aday)")

            display_df = pd.DataFrame(
                {
                    "Oyuncu": top_n["name"],
                    "Takım": top_n["team_name"],
                    "Lig": top_n["league_name"],
                    "Yaş": top_n["age"].astype(int),
                    "Dakika": top_n["minutes"].astype(int),
                    "Genel Benzerlik (%)": top_n["genel_benzerlik"],
                    "Tarz (%)": top_n["tarz_benzerlik"],
                    "Kalite (%)": top_n["kalite_benzerlik"],
                    "Kalite Skoru": top_n["kalite_skoru"],
                    "GMM Ana Rol": top_n["ana_rol"],
                }
            ).reset_index(drop=True)
            display_df.index = display_df.index + 1

            st.dataframe(
                display_df,
                width="stretch",
                column_config={
                    "Genel Benzerlik (%)": st.column_config.ProgressColumn(
                        "Genel Benzerlik (%)", min_value=0, max_value=100, format="%.1f%%"
                    ),
                    "Kalite Skoru": st.column_config.NumberColumn("Kalite Skoru", format="%.1f"),
                },
            )

            csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Raporu CSV Olarak İndir",
                data=csv_bytes,
                file_name=f"benzer_{str(ref_row['name']).lower().replace(' ', '_')}.csv",
                mime="text/csv",
            )

            st.divider()
            st.subheader("Kafa Kafaya Radar & 90 Dakika Başına Karşılaştırma")

            cand_options = [
                f"{r['name']} — {r['team_name']} (%{r['genel_benzerlik']} benzer)"
                for _, r in top_n.iterrows()
            ]
            chosen_idx = st.selectbox(
                "Karşılaştırmak istediğin adayı seç:",
                options=list(range(len(cand_options))),
                format_func=lambda i: cand_options[i],
            )
            cand_row = top_n.iloc[chosen_idx]

            col_rad, col_tbl = st.columns([1.1, 1.0])
            with col_rad:
                ref_radar = pos_model.get_radar_values(int(ref_row["player_id"]))
                cand_radar = pos_model.get_radar_values(int(cand_row["player_id"]))
                fig = build_radar_figure(ref_row["name"], ref_radar, cand_row["name"], cand_radar)
                st.plotly_chart(fig, width="stretch")
                st.caption(
                    f"**Aday GMM Rolü:** {cand_row['rol_dagilimi']} • "
                    f"**Tarz:** %{cand_row['tarz_benzerlik']} • **Kalite:** %{cand_row['kalite_benzerlik']}"
                )
            with col_tbl:
                cmp_df = build_compare_metrics_df(ref_row, cand_row)
                st.dataframe(cmp_df, width="stretch", hide_index=True, height=405)

    with tab_gems:
        st.subheader(f"{ref_row['name']} Tarzında Genç Yetenek Keşfi (≤ 24 Yaş)")
        u24 = matches[(matches["age"] > 0) & (matches["age"] <= 24)].copy()
        if u24.empty:
            st.info("Bu filtrelerle 24 yaş ve altı aday bulunamadı. Sol panelden lig/dakika filtresini esnetebilirsin.")
        else:
            u24["kesif_indeksi"] = (0.68 * u24["tarz_benzerlik"] + 0.32 * u24["kalite_skoru"]).round(1)
            u24 = u24.sort_values(by="kesif_indeksi", ascending=False)

            fig_sc = px.scatter(
                u24.head(60),
                x="age",
                y="tarz_benzerlik",
                color="kalite_skoru",
                size="minutes",
                hover_name="name",
                hover_data={
                    "team_name": True,
                    "league_name": True,
                    "ana_rol": True,
                    "kalite_skoru": ":.1f",
                    "genel_benzerlik": ":.1f",
                    "minutes": True,
                },
                color_continuous_scale="Emrld",
                labels={
                    "age": "Yaş (Sola doğru daha genç)",
                    "tarz_benzerlik": "Oyun Tarzı Benzerliği (%)",
                    "kalite_skoru": "Kalite Skoru",
                },
                title="U24 Genç Yetenek Dağılımı (Üst-Sol = En Genç & En Yüksek Tarz Uyumu)",
            )
            fig_sc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(16, 26, 39, 0.55)",
                font=dict(color="#f1f5f9"),
                height=390,
            )
            st.plotly_chart(fig_sc, width="stretch")

            gems_table = pd.DataFrame(
                {
                    "Oyuncu": u24.head(15)["name"],
                    "Takım": u24.head(15)["team_name"],
                    "Lig": u24.head(15)["league_name"],
                    "Yaş": u24.head(15)["age"].astype(int),
                    "Dakika": u24.head(15)["minutes"].astype(int),
                    "Tarz Uyumu (%)": u24.head(15)["tarz_benzerlik"],
                    "Kalite Skoru": u24.head(15)["kalite_skoru"],
                    "Keşif İndeksi": u24.head(15)["kesif_indeksi"],
                    "GMM Rol": u24.head(15)["ana_rol"],
                }
            ).reset_index(drop=True)
            gems_table.index = gems_table.index + 1
            st.dataframe(gems_table, width="stretch")

    with tab_method:
        st.subheader("Analiz Motoru Metodolojisi")
        st.markdown(
            """
            Bu sistem, tek bir genel puan yerine modern futbol analitiğindeki **4 aşamalı istatistiksel hattı** uygular:

            1. **Pozisyona Özel Uzman Modeller:**
               Hücum (`Attacker`), Orta Saha (`Midfielder`), Savunma (`Defender`) ve Kaleci (`Goalkeeper`) oyuncuları yalnızca kendi pozisyonlarının ilgili metrikleriyle ayrı havuzlarda değerlendirilir.
            2. **Tarz (Style) vs. Kalite (Quality) Ayrımı:**
               - **Tarz:** Oyuncunun sahada *ne yapmaya çalıştığını* ölçer (şut hacmi, pas, kilit pas, çalım girişimi, pres, mücadele).
               - **Kalite:** Yaptığı işteki *verimliliği* ölçer (penaltısız gol/90, asist/90, gole dönüşüm %, pas %, ikili mücadele %, sezon reytingi).
            3. **Bayesian Shrinkage & Lig Zorluk Katsayısı:**
               - Az dakika oynayan yedeklerin şişmiş `per-90` değerleri $M = 600$ dakika güven katsayısıyla pozisyon ortalamasına doğru yumuşatılır.
               - Ligler arası zorluk farkı (Premier Lig / La Liga vs. Eredivisie / Süper Lig) yalnızca **Kalite** katmanına uygulanır; oyun tarzı ligden bağımsız korunur.
            4. **GMM Olasılıksal Rol + Korelasyonsuz (Whitened) Mahalanobis & Kosinüs:**
               - **Gaussian Mixture Model (GMM)** her oyuncuya sert tek etiket yerine olasılıksal rol dağılımı çıkarır *(ör. %94 Hücumcu Bek)*.
               - **LedoitWolf Kovaryans Matrisi** ile şut–isabetli şut–gol gibi ilişkili metriklerin çift sayılması önlenir; korelasyonsuz uzayda **Mahalanobis mesafesi + Kosinüs benzerliği** birleştirilir.
            """
        )


if __name__ == "__main__":
    main()
