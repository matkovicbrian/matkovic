import os
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
for _p in (BASE_DIR, BASE_DIR / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from modeling import (
    BettingModel,
    load_manual_overrides,
    load_seed_priors,
    load_team_history,
    merge_user_csv,
)
from providers import TournamentHub
from tournament import normalize_team_name

DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"


st.set_page_config(page_title="March Madness Betting System v2", page_icon="🏀", layout="wide")


def auto_refresh(milliseconds: int) -> None:
    components.html(
        f"""
        <script>
        setTimeout(function() {{
            window.parent.location.reload();
        }}, {milliseconds});
        </script>
        """,
        height=0,
    )



def get_secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.getenv(name, default)



def fmt_pct(value):
    if pd.isna(value):
        return "—"
    return f"{value:.1%}"



def fmt_num(value, digits=1):
    if pd.isna(value):
        return "—"
    return f"{value:.{digits}f}"



def to_csv_bytes(df: pd.DataFrame) -> bytes:
    if df is None or df.empty:
        return b""
    return df.to_csv(index=False).encode("utf-8")



def file_bytes(path: Path) -> bytes:
    return path.read_bytes() if path.exists() else b""



def render_top_card(row: pd.Series) -> None:
    cols = st.columns([2.7, 1.1, 1.1, 1.1, 1.1])
    with cols[0]:
        st.markdown(
            f"**{row['away_team']} vs {row['home_team']}**  \n"
            f"{row.get('round', 'Game')} • {row.get('region', '')} • {row.get('status', 'Scheduled')} • {row.get('start_display', '')}"
        )
        st.caption(
            f"Model spread: {fmt_num(row['proj_spread'])} | "
            f"Model total: {fmt_num(row['proj_total'])} | "
            f"Confidence: {fmt_num(row['confidence'], 0)} / 100"
        )
    with cols[1]:
        st.metric("ML edge", f"{fmt_num(row['ml_edge'])} pts")
    with cols[2]:
        st.metric("Spread edge", f"{fmt_num(row['spread_edge'])} pts")
    with cols[3]:
        st.metric("Total edge", f"{fmt_num(row['total_edge'])} pts")
    with cols[4]:
        st.metric("Best bet", row["best_market"])
    with st.expander("Why the model likes / dislikes this game"):
        st.write(row["rationale"])



def render_prop_card(row: pd.Series) -> None:
    cols = st.columns([2.2, 1.0, 1.0, 1.0, 1.1])
    with cols[0]:
        st.markdown(
            f"**{row['player']} — {row['market_label']}**  \n"
            f"{row['team']} vs {row['opponent']}"
        )
        st.caption(row["notes"])
    with cols[1]:
        st.metric("Line", fmt_num(row["line"]))
    with cols[2]:
        st.metric("Model", fmt_num(row["projection"]))
    with cols[3]:
        st.metric("Edge", fmt_num(row["edge"]))
    with cols[4]:
        st.metric("Play", row["recommendation"])


st.title("🏀 March Madness Betting System v2")
st.caption(
    "Rebuilt to include the full 2026 men’s tournament field, stronger fallbacks, alias-safe team matching, "
    "and a diagnostics tab so live-source issues do not silently break the board."
)
st.caption(f"Last page refresh: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")

with st.sidebar:
    st.header("Controls")
    mode = st.radio("Mode", ["Live", "Demo"], index=0)
    auto = st.toggle("Auto-refresh", value=True)
    refresh_seconds = st.slider("Refresh cadence (seconds)", 15, 180, 60, 15)
    if auto:
        auto_refresh(refresh_seconds * 1000)

    odds_key_default = get_secret("THE_ODDS_API_KEY", "")
    odds_api_key = st.text_input(
        "The Odds API key",
        value=odds_key_default,
        type="password",
        help="Optional. The app still runs without this, but live odds and props improve when it is set.",
    )

    st.subheader("Weight tuning")
    season_weight = st.slider("Current-season form", 0.30, 0.80, 0.56, 0.01)
    historical_weight = st.slider("Historical / tournament context", 0.05, 0.35, 0.14, 0.01)
    injury_weight = st.slider("Injury / suspension adjustment", 0.05, 0.30, 0.15, 0.01)
    market_weight = st.slider("Market anchoring", 0.00, 0.30, 0.12, 0.01)
    recency_boost = st.slider("Last-10 form boost", 0.00, 0.25, 0.09, 0.01)

    st.subheader("Optional uploads")
    uploaded_overrides = st.file_uploader("Manual injury / suspension overrides (CSV)", type=["csv"])
    uploaded_history = st.file_uploader("Program / coach history priors (CSV)", type=["csv"])
    uploaded_team_stats = st.file_uploader("Fallback or custom team stats (CSV)", type=["csv"])
    uploaded_props = st.file_uploader("Player props (CSV)", type=["csv"])

seed_priors = load_seed_priors(DATA_DIR / "seed_priors.csv")
team_history = load_team_history(DATA_DIR / "team_history_template.csv")
manual_overrides = load_manual_overrides(DATA_DIR / "manual_overrides_template.csv")
team_history = merge_user_csv(team_history, uploaded_history)
manual_overrides = merge_user_csv(manual_overrides, uploaded_overrides)

hub = TournamentHub(
    base_dir=BASE_DIR,
    odds_api_key=odds_api_key or None,
    uploaded_team_stats=uploaded_team_stats,
    uploaded_props=uploaded_props,
)

weights = {
    "season": season_weight,
    "historical": historical_weight,
    "injury": injury_weight,
    "market_anchor": market_weight,
    "recency": recency_boost,
}

bundle = hub.load_live_bundle() if mode == "Live" else hub.load_demo_bundle()
field = bundle.field.copy()
team_stats = bundle.team_stats.copy()
games = bundle.games.copy()
odds_df = bundle.odds.copy()
injuries_df = bundle.injuries.copy()
player_props_df = bundle.props.copy()

model = BettingModel(
    field=field,
    seed_priors=seed_priors,
    team_history=team_history,
    manual_overrides=manual_overrides,
    weights=weights,
)
board = model.build_game_board(games=games, team_stats=team_stats, odds_df=odds_df, injuries_df=injuries_df)

tabs = st.tabs([
    "Tournament Field",
    "Live Board",
    "Matchup Lab",
    "Team Explorer",
    "Props Lab",
    "Diagnostics",
    "Downloads",
    "Method",
])

with tabs[0]:
    st.subheader("Full tournament field")
    c1, c2, c3 = st.columns(3)
    region_filter = c1.multiselect("Region", sorted(field["region"].unique().tolist()), default=sorted(field["region"].unique().tolist()))
    seed_filter = c2.multiselect("Seed", sorted(field["seed"].unique().tolist()), default=sorted(field["seed"].unique().tolist()))
    conf_filter = c3.multiselect("Conference", sorted(field["conference"].unique().tolist()), default=[])
    display = field[field["region"].isin(region_filter) & field["seed"].isin(seed_filter)].copy()
    if conf_filter:
        display = display[display["conference"].isin(conf_filter)]
    st.metric("Teams in field", int(len(field)))
    st.dataframe(
        display[["region", "seed", "team", "conference", "record", "overall_seed", "berth_type", "first_four_group"]],
        use_container_width=True,
        hide_index=True,
    )

with tabs[1]:
    st.subheader("Live board")
    if board.empty:
        st.warning("No board could be built from the current data bundle.")
    else:
        left, right = st.columns([1.2, 1.0])
        with left:
            market_filter = st.multiselect(
                "Show only",
                ["Moneyline", "Spread", "Total", "Scheduled", "Live", "Final", "Placeholder games"],
                default=["Moneyline", "Spread", "Total", "Scheduled", "Live"],
            )
        with right:
            min_conf = st.slider("Minimum confidence", 0, 100, 55, 5)

        filtered = board.copy()
        if "Live" not in market_filter:
            filtered = filtered[filtered["status"] != "Live"]
        if "Scheduled" not in market_filter:
            filtered = filtered[filtered["status"] != "Scheduled"]
        if "Final" not in market_filter:
            filtered = filtered[filtered["status"] != "Final"]
        if "Placeholder games" not in market_filter:
            filtered = filtered[~filtered["is_placeholder"].fillna(False)]
        filtered = filtered[filtered["confidence"] >= min_conf]
        top_board = filtered.sort_values(["best_bet_score", "confidence", "ml_edge"], ascending=False).reset_index(drop=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Games on board", int(len(top_board)))
        c2.metric("Highest ML edge", fmt_num(top_board["ml_edge"].max() if len(top_board) else float("nan")))
        c3.metric("Highest spread edge", fmt_num(top_board["spread_edge"].max() if len(top_board) else float("nan")))
        c4.metric("Highest total edge", fmt_num(top_board["total_edge"].max() if len(top_board) else float("nan")))

        for _, row in top_board.head(25).iterrows():
            render_top_card(row)

        st.markdown("### Full board")
        export_cols = [
            "round", "region", "away_team", "home_team", "status", "start_display",
            "proj_spread", "market_spread", "spread_edge", "proj_total", "market_total", "total_edge",
            "away_win_prob", "market_ml_edge_side", "ml_edge", "best_market", "confidence", "rationale",
        ]
        export_board = top_board[export_cols].rename(columns={
            "round": "Round", "region": "Region", "away_team": "Away Team", "home_team": "Home Team",
            "status": "Status", "start_display": "Start", "proj_spread": "Proj Spread",
            "market_spread": "Market Spread", "spread_edge": "Spread Edge", "proj_total": "Proj Total",
            "market_total": "Market Total", "total_edge": "Total Edge", "away_win_prob": "Away Win Prob",
            "market_ml_edge_side": "ML Side", "ml_edge": "ML Edge", "best_market": "Best Market",
            "confidence": "Confidence", "rationale": "Rationale",
        })
        st.dataframe(export_board, use_container_width=True, hide_index=True)
        st.download_button("Download board CSV", data=to_csv_bytes(export_board), file_name="march_madness_live_board_v2.csv", mime="text/csv")

with tabs[2]:
    st.subheader("Matchup lab")
    teams = sorted(field["team"].unique().tolist())
    c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.0, 1.0])
    away_team = c1.selectbox("Away team", teams, index=0)
    home_team = c2.selectbox("Home / opponent", teams, index=min(1, len(teams)-1))
    market_spread = c3.number_input("Market spread (home negative)", value=0.0, step=0.5)
    market_total = c4.number_input("Market total", value=145.5, step=0.5)

    if away_team == home_team:
        st.info("Choose two different teams.")
    else:
        matchup = model.evaluate_custom_matchup(
            away_team=away_team,
            home_team=home_team,
            team_stats=team_stats,
            injuries_df=injuries_df,
            market_spread=market_spread,
            market_total=market_total,
        )
        if matchup:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Projected spread", fmt_num(matchup["proj_spread"]))
            m2.metric("Projected total", fmt_num(matchup["proj_total"]))
            m3.metric("Away win prob", fmt_pct(matchup["away_win_prob"]))
            m4.metric("Confidence", f"{int(matchup['confidence'])}/100")
            st.write(matchup["rationale"])
            st.markdown("### Factor breakdown")
            st.dataframe(pd.DataFrame(matchup["factor_breakdown"]), use_container_width=True, hide_index=True)

with tabs[3]:
    st.subheader("Team explorer")
    team_pick = st.selectbox("Choose a tournament team", sorted(field["team"].unique().tolist()), key="team_explorer")
    team_row = field[field["team"] == team_pick].iloc[0]
    stats_row = team_stats[team_stats["team"] == team_pick]
    stats_row = stats_row.iloc[0] if not stats_row.empty else pd.Series(dtype=float)
    team_injuries = injuries_df[injuries_df["team"].map(normalize_team_name) == team_pick].copy() if not injuries_df.empty else pd.DataFrame()

    a, b, c, d = st.columns(4)
    a.metric("Seed", int(team_row["seed"]))
    b.metric("Region", team_row["region"])
    c.metric("Record", team_row["record"])
    d.metric("Overall seed", int(team_row["overall_seed"]))
    st.caption(f"Conference: {team_row['conference']} • Berth: {team_row['berth_type']}")

    metrics = pd.DataFrame([
        ["PPG", stats_row.get("ppg")],
        ["Opp PPG", stats_row.get("opp_ppg")],
        ["FG%", stats_row.get("fg_pct")],
        ["3P%", stats_row.get("three_pct")],
        ["FT%", stats_row.get("ft_pct")],
        ["Rebounds", stats_row.get("rebounds_pg")],
        ["Assists", stats_row.get("assists_pg")],
        ["Turnovers", stats_row.get("turnovers_pg")],
        ["Last 10 win%", stats_row.get("last10_win_pct")],
        ["AP score proxy", stats_row.get("ap_rank_score")],
    ], columns=["Metric", "Value"])
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    if not team_injuries.empty:
        st.markdown("#### Injury / suspension rows")
        st.dataframe(team_injuries, use_container_width=True, hide_index=True)
    else:
        st.info("No injury or suspension rows are loaded for this team right now.")

with tabs[4]:
    st.subheader("Props lab")
    if games.empty:
        st.info("No games are loaded yet.")
    else:
        event_options = games.assign(label=games["away_team"] + " @ " + games["home_team"] + " — " + games["round"].astype(str))
        selected_event = st.selectbox("Choose matchup", event_options["label"].tolist())
        event_id = event_options.loc[event_options["label"] == selected_event, "event_id"].iloc[0]
        props_eval = model.evaluate_props(
            event_id=str(event_id),
            games=games,
            team_stats=team_stats,
            player_props_df=player_props_df,
            hub=hub,
            injuries_df=injuries_df,
        )
        if props_eval.empty:
            st.warning("No props are available for this matchup yet. Add THE_ODDS_API_KEY or upload a props CSV to populate this tab.")
        else:
            props_eval = props_eval.sort_values(["edge", "confidence"], ascending=False)
            for _, row in props_eval.head(20).iterrows():
                render_prop_card(row)
            st.markdown("### All props")
            st.dataframe(props_eval, use_container_width=True, hide_index=True)
            st.download_button("Download props CSV", data=to_csv_bytes(props_eval), file_name="march_madness_props_v2.csv", mime="text/csv")

with tabs[5]:
    st.subheader("Diagnostics")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Tournament teams", int(len(field)))
    d2.metric("Games loaded", int(len(games)))
    d3.metric("Team stat rows", int(len(team_stats)))
    d4.metric("Props rows", int(len(player_props_df)))
    st.markdown("#### Source messages")
    if bundle.diagnostics:
        for msg in bundle.diagnostics:
            st.write(f"• {msg}")
    else:
        st.write("No diagnostics were generated.")
    st.markdown("#### Current data preview")
    preview_choice = st.selectbox("Preview table", ["Games", "Odds", "Injuries", "Team Stats", "Tournament Field"], key="preview")
    preview_map = {
        "Games": games,
        "Odds": odds_df,
        "Injuries": injuries_df,
        "Team Stats": team_stats,
        "Tournament Field": field,
    }
    st.dataframe(preview_map[preview_choice], use_container_width=True, hide_index=True)

with tabs[6]:
    st.subheader("Downloads")
    st.download_button(
        "Download tournament field CSV",
        data=file_bytes(DATA_DIR / "tournament_field_2026.csv"),
        file_name="tournament_field_2026.csv",
        mime="text/csv",
    )
    for filename in ["manual_overrides_template.csv", "team_history_template.csv", "seed_priors.csv"]:
        st.download_button(
            f"Download {filename}",
            data=file_bytes(DATA_DIR / filename),
            file_name=filename,
            mime="text/csv",
            key=f"download_{filename}",
        )
    workbook = ASSETS_DIR / "march_madness_google_sheets_companion.xlsx"
    if workbook.exists():
        st.download_button(
            "Download Google Sheets companion",
            data=file_bytes(workbook),
            file_name="march_madness_google_sheets_companion.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

with tabs[7]:
    st.subheader("Method")
    st.markdown(
        """
        **What changed in v2**
        - The app now ships with the full 68-team 2026 men’s tournament field built in.
        - Team selection is no longer limited by whatever the live stats scrape happened to return.
        - Alias-safe team matching reduces silent merge failures across ESPN, odds feeds, uploads, and bracket data.
        - A diagnostics tab surfaces source failures instead of leaving you guessing why a board is thin.
        - Fallback synthetic stats and lines keep the app usable even when public feeds are patchy.

        **Model layers**
        - Current-season strength from scoring, defense, shooting, rebounding, assists, turnovers, and recency.
        - Tournament context from seed priors, overall committee seed, conference strength, and optional team history priors.
        - Availability penalties from injuries, suspensions, and manual override rows.
        - Market anchoring to keep projections from overreacting to noisy fallback inputs.
        - Props projections from rolling averages, last-5 form, minutes trend, and opponent adjustment.
        """
    )
