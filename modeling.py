from __future__ import annotations

from math import erf, sqrt
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .tournament import normalize_team_name


def normal_cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def american_to_prob(odds):
    try:
        odds = float(odds)
    except Exception:
        return np.nan
    if odds == 0:
        return np.nan
    if odds > 0:
        return 100 / (odds + 100)
    return abs(odds) / (abs(odds) + 100)


class BettingModel:
    def __init__(
        self,
        field: pd.DataFrame,
        seed_priors: pd.DataFrame,
        team_history: pd.DataFrame,
        manual_overrides: pd.DataFrame,
        weights: Dict[str, float],
    ):
        self.field = field.copy()
        self.seed_priors = seed_priors.copy() if isinstance(seed_priors, pd.DataFrame) else pd.DataFrame()
        self.team_history = team_history.copy() if isinstance(team_history, pd.DataFrame) else pd.DataFrame()
        self.manual_overrides = manual_overrides.copy() if isinstance(manual_overrides, pd.DataFrame) else pd.DataFrame()
        self.weights = weights

    def _z(self, series: pd.Series) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce").astype(float)
        std = s.std(ddof=0)
        if std == 0 or np.isnan(std):
            return pd.Series(0.0, index=s.index)
        return (s - s.mean()) / std

    def _field_table(self) -> pd.DataFrame:
        df = self.field.copy()
        df["team"] = df["team"].map(normalize_team_name)
        return df

    def _history_table(self) -> pd.DataFrame:
        if self.team_history.empty:
            return pd.DataFrame(columns=["team", "program_tourney_score", "coach_tourney_score", "continuity_score", "notes"])
        hist = self.team_history.copy()
        hist["team"] = hist["team"].map(normalize_team_name)
        for col in ["program_tourney_score", "coach_tourney_score", "continuity_score"]:
            if col not in hist.columns:
                hist[col] = 0
            hist[col] = pd.to_numeric(hist[col], errors="coerce").fillna(0)
        return hist

    def _injury_table(self, injuries_df: pd.DataFrame) -> pd.DataFrame:
        live = injuries_df.copy() if isinstance(injuries_df, pd.DataFrame) else pd.DataFrame()
        manual = self.manual_overrides.copy()
        merged = pd.concat([live, manual], ignore_index=True) if not manual.empty else live
        if merged.empty:
            return pd.DataFrame(columns=["team", "minutes_impact", "usage_impact", "defense_impact"])
        merged["team"] = merged["team"].map(normalize_team_name)
        for col in ["minutes_impact", "usage_impact", "defense_impact"]:
            if col not in merged.columns:
                merged[col] = 0
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0)
        return merged

    def _team_stats(self, team_stats: pd.DataFrame, injuries_df: pd.DataFrame) -> pd.DataFrame:
        stats = team_stats.copy()
        stats["team"] = stats["team"].map(normalize_team_name)
        field = self._field_table()
        stats = field.merge(stats, on="team", how="left")

        # Seed priors
        if not self.seed_priors.empty:
            stats = stats.merge(self.seed_priors[["seed", "seed_prior_score"]], on="seed", how="left")
        else:
            stats["seed_prior_score"] = (17 - stats["seed"]) * 6
        stats["seed_prior_score"] = stats["seed_prior_score"].fillna((17 - stats["seed"]) * 6)

        # Program / coach history
        hist = self._history_table()
        stats = stats.merge(hist[[c for c in hist.columns if c != "notes"]], on="team", how="left")
        for col in ["program_tourney_score", "coach_tourney_score", "continuity_score"]:
            if col not in stats.columns:
                stats[col] = 0
            stats[col] = stats[col].fillna(0)

        # Injury table
        injuries = self._injury_table(injuries_df)
        if not injuries.empty:
            inj = injuries.groupby("team", as_index=False)[["minutes_impact", "usage_impact", "defense_impact"]].sum()
            stats = stats.merge(inj, on="team", how="left")
        else:
            for col in ["minutes_impact", "usage_impact", "defense_impact"]:
                stats[col] = 0
        stats[["minutes_impact", "usage_impact", "defense_impact"]] = stats[["minutes_impact", "usage_impact", "defense_impact"]].fillna(0)

        # Numeric cleanup
        metric_cols = [
            "ppg",
            "opp_ppg",
            "fg_pct",
            "three_pct",
            "ft_pct",
            "rebounds_pg",
            "assists_pg",
            "turnovers_pg",
            "steals_pg",
            "blocks_pg",
            "last10_win_pct",
            "last5_win_pct",
            "ap_rank_score",
            "win_pct",
            "conference_strength",
            "seed_strength",
            "overall_strength",
        ]
        for col in metric_cols:
            stats[col] = pd.to_numeric(stats[col], errors="coerce")
        stats[metric_cols] = stats[metric_cols].fillna(stats[metric_cols].median(numeric_only=True))

        stats["offense_score"] = (
            0.25 * self._z(stats["ppg"])
            + 0.15 * self._z(stats["fg_pct"])
            + 0.10 * self._z(stats["three_pct"])
            + 0.05 * self._z(stats["ft_pct"])
            + 0.12 * self._z(stats["assists_pg"])
            - 0.12 * self._z(stats["turnovers_pg"])
            + 0.08 * self._z(stats["rebounds_pg"])
        )
        stats["defense_score"] = (
            -0.30 * self._z(stats["opp_ppg"])
            + 0.09 * self._z(stats["steals_pg"])
            + 0.09 * self._z(stats["blocks_pg"])
            + 0.06 * self._z(stats["rebounds_pg"])
        )
        stats["form_score"] = (
            0.55 * self._z(stats["last10_win_pct"])
            + 0.30 * self._z(stats["last5_win_pct"])
            + 0.15 * self._z(stats["ap_rank_score"])
        )
        stats["resume_score"] = (
            0.45 * self._z(stats["seed_prior_score"])
            + 0.25 * self._z(stats["overall_strength"])
            + 0.15 * self._z(stats["conference_strength"])
            + 0.15 * self._z(stats["win_pct"])
        )
        stats["historical_score"] = (
            0.45 * self._z(stats["program_tourney_score"])
            + 0.30 * self._z(stats["coach_tourney_score"])
            + 0.25 * self._z(stats["continuity_score"])
        )
        stats["injury_penalty"] = (
            0.045 * stats["minutes_impact"] + 0.35 * stats["usage_impact"] + 0.60 * stats["defense_impact"]
        )
        stats["team_power"] = (
            self.weights["season"] * (stats["offense_score"] + stats["defense_score"] + 0.5 * stats["resume_score"])
            + self.weights["recency"] * stats["form_score"]
            + self.weights["historical"] * stats["historical_score"]
            - self.weights["injury"] * stats["injury_penalty"] / 10.0
        )
        return stats

    def build_game_board(self, games: pd.DataFrame, team_stats: pd.DataFrame, odds_df: pd.DataFrame, injuries_df: pd.DataFrame) -> pd.DataFrame:
        if games.empty:
            return pd.DataFrame()
        board = games.copy()
        board["away_team"] = board["away_team"].map(normalize_team_name)
        board["home_team"] = board["home_team"].map(normalize_team_name)
        ratings = self._team_stats(team_stats, injuries_df)

        away = ratings.add_prefix("away_")
        home = ratings.add_prefix("home_")
        board = board.merge(away, left_on="away_team", right_on="away_team", how="left")
        board = board.merge(home, left_on="home_team", right_on="home_team", how="left")

        if odds_df is not None and not odds_df.empty:
            odds = odds_df.copy()
            odds["away_team"] = odds["away_team"].map(normalize_team_name)
            odds["home_team"] = odds["home_team"].map(normalize_team_name)
            keep = [c for c in ["away_team", "home_team", "market_spread", "market_total", "away_ml", "home_ml", "book"] if c in odds.columns]
            board = board.merge(odds[keep], on=["away_team", "home_team"], how="left", suffixes=("", "_odds"))
        for col in ["market_spread", "market_total", "away_ml", "home_ml"]:
            if col not in board.columns:
                board[col] = np.nan

        # Ratings fallback for placeholder winner slots.
        for side in ["away", "home"]:
            if f"{side}_team_power" not in board.columns:
                board[f"{side}_team_power"] = 0

        # Seed-aware tempo and strength model.
        board["power_gap"] = board["away_team_power"].fillna(0) - board["home_team_power"].fillna(0)
        board["style_edge"] = (
            0.12 * (board["away_three_pct"].fillna(0) - board["home_three_pct"].fillna(0))
            + 0.08 * (board["away_assists_pg"].fillna(0) - board["home_assists_pg"].fillna(0))
            - 0.10 * (board["away_turnovers_pg"].fillna(0) - board["home_turnovers_pg"].fillna(0))
            + 0.08 * (board["away_rebounds_pg"].fillna(0) - board["home_rebounds_pg"].fillna(0))
        )
        board["proj_spread"] = 7.4 * board["power_gap"] + board["style_edge"]
        board["proj_spread"] = np.where(
            board["market_spread"].notna(),
            (1 - self.weights["market_anchor"]) * board["proj_spread"] + self.weights["market_anchor"] * board["market_spread"],
            board["proj_spread"],
        )

        board["pace_proxy"] = (
            board["away_ppg"].fillna(70) + board["home_ppg"].fillna(70) + board["away_opp_ppg"].fillna(67) + board["home_opp_ppg"].fillna(67)
        ) / 2
        board["efficiency_total_adj"] = (
            0.35 * (board["away_three_pct"].fillna(33) + board["home_three_pct"].fillna(33) - 66)
            + 0.18 * (board["away_ft_pct"].fillna(72) + board["home_ft_pct"].fillna(72) - 144)
            - 0.28 * ((board["away_turnovers_pg"].fillna(12) + board["home_turnovers_pg"].fillna(12)) - 24)
        )
        board["proj_total"] = board["pace_proxy"] + board["efficiency_total_adj"]
        board["proj_total"] = np.where(
            board["market_total"].notna(),
            (1 - self.weights["market_anchor"]) * board["proj_total"] + self.weights["market_anchor"] * board["market_total"],
            board["proj_total"],
        )

        away_win_prob = 1 / (1 + np.exp(-board["proj_spread"] / 6.4))
        board["away_win_prob"] = away_win_prob
        board["home_win_prob"] = 1 - away_win_prob
        board["market_away_prob"] = board["away_ml"].apply(american_to_prob)
        board["market_home_prob"] = board["home_ml"].apply(american_to_prob)
        board["spread_edge"] = np.where(board["market_spread"].notna(), board["proj_spread"] - board["market_spread"], np.nan)
        board["total_edge"] = np.where(board["market_total"].notna(), board["proj_total"] - board["market_total"], np.nan)

        ml_edge_away = (board["away_win_prob"] - board["market_away_prob"]) * 100
        ml_edge_home = (board["home_win_prob"] - board["market_home_prob"]) * 100
        board["ml_edge"] = np.nanmax(np.vstack([ml_edge_away.fillna(-999), ml_edge_home.fillna(-999)]), axis=0)
        board["market_ml_edge_side"] = np.where(ml_edge_away >= ml_edge_home, board["away_team"], board["home_team"])
        board["best_market"] = np.select(
            [
                board["ml_edge"].fillna(-999) >= board["spread_edge"].abs().fillna(-999),
                board["spread_edge"].abs().fillna(-999) >= board["total_edge"].abs().fillna(-999),
            ],
            ["Moneyline", "Spread"],
            default="Total",
        )
        board["best_bet_score"] = np.nanmax(
            np.vstack([board["ml_edge"].fillna(0), board["spread_edge"].abs().fillna(0), board["total_edge"].abs().fillna(0)]),
            axis=0,
        )
        board["confidence"] = (
            53
            + 9 * board["best_bet_score"].clip(0, 12) / 12
            + 8 * np.abs(board["power_gap"]).clip(0, 2.5)
            - 5 * (board["away_minutes_impact"].fillna(0) + board["home_minutes_impact"].fillna(0)).clip(0, 32) / 32
        ).clip(40, 95)
        board["rationale"] = board.apply(self._build_rationale, axis=1)
        return board

    def _build_rationale(self, row: pd.Series) -> str:
        bits: List[str] = []
        if row.get("is_placeholder", False):
            bits.append("This matchup still includes a First Four placeholder, so treat the projection as provisional.")
        if row.get("power_gap", 0) > 0.25:
            bits.append(f"{row['away_team']} rates better on the blended season plus tournament profile.")
        elif row.get("power_gap", 0) < -0.25:
            bits.append(f"{row['home_team']} rates better on the blended season plus tournament profile.")
        if pd.notna(row.get("spread_edge")) and abs(row["spread_edge"]) >= 2:
            side = row["home_team"] if row["spread_edge"] < 0 else row["away_team"]
            bits.append(f"The model sees about {abs(row['spread_edge']):.1f} points of spread value on {side}.")
        if pd.notna(row.get("total_edge")) and abs(row["total_edge"]) >= 4:
            bits.append(f"The total projects {abs(row['total_edge']):.1f} points to the {'Over' if row['total_edge'] > 0 else 'Under'}.")
        injury_load = (row.get("away_minutes_impact", 0) or 0) + (row.get("home_minutes_impact", 0) or 0)
        if injury_load > 0:
            heavier = row["away_team"] if (row.get("away_minutes_impact", 0) or 0) > (row.get("home_minutes_impact", 0) or 0) else row["home_team"]
            bits.append(f"Availability risk is heavier on {heavier}, so confidence is trimmed a bit.")
        if not bits:
            bits.append("The numbers are close, so this is more of a wait-for-line-movement game than a clear bet.")
        return " ".join(bits)

    def evaluate_custom_matchup(self, away_team: str, home_team: str, team_stats: pd.DataFrame, injuries_df: pd.DataFrame, market_spread: float, market_total: float) -> Dict:
        games = pd.DataFrame(
            [{
                "event_id": "custom",
                "round": "Custom",
                "region": "Custom",
                "slot": "custom",
                "away_team": away_team,
                "home_team": home_team,
                "status": "Scheduled",
                "start_display": "Custom matchup",
                "is_placeholder": False,
            }]
        )
        odds = pd.DataFrame(
            [{"away_team": away_team, "home_team": home_team, "market_spread": market_spread, "market_total": market_total, "away_ml": np.nan, "home_ml": np.nan, "book": "Manual"}]
        )
        board = self.build_game_board(games, team_stats, odds, injuries_df)
        if board.empty:
            return {}
        row = board.iloc[0]
        factor_breakdown = [
            {"factor": "Away team power", "value": round(float(row["away_team_power"]), 3)},
            {"factor": "Home team power", "value": round(float(row["home_team_power"]), 3)},
            {"factor": "Power gap", "value": round(float(row["power_gap"]), 3)},
            {"factor": "Style edge", "value": round(float(row["style_edge"]), 3)},
            {"factor": "Projected spread", "value": round(float(row["proj_spread"]), 2)},
            {"factor": "Projected total", "value": round(float(row["proj_total"]), 2)},
        ]
        return {
            "proj_spread": row["proj_spread"],
            "proj_total": row["proj_total"],
            "away_win_prob": row["away_win_prob"],
            "confidence": row["confidence"],
            "rationale": row["rationale"],
            "factor_breakdown": factor_breakdown,
        }

    def evaluate_props(self, event_id: str, games: pd.DataFrame, team_stats: pd.DataFrame, player_props_df: pd.DataFrame, hub, injuries_df: pd.DataFrame) -> pd.DataFrame:
        if player_props_df is None or player_props_df.empty:
            return pd.DataFrame()
        props = player_props_df.copy()
        props["event_id"] = props["event_id"].astype(str)
        props = props[props["event_id"] == str(event_id)].copy()
        if props.empty:
            return props
        game = games[games["event_id"].astype(str) == str(event_id)]
        if game.empty:
            return pd.DataFrame()
        game = game.iloc[0]
        tstats = self._team_stats(team_stats, injuries_df)
        rows = []
        for _, prop in props.iterrows():
            player = prop.get("player") or "Unknown"
            market = prop.get("market")
            line = pd.to_numeric(prop.get("line"), errors="coerce")
            if pd.isna(line):
                continue
            log = hub.fetch_player_gamelog(player)
            season_pts = log["PTS"].mean()
            season_reb = log["REB"].mean()
            season_ast = log["AST"].mean()
            last5_pts = log["PTS"].head(5).mean()
            last5_reb = log["REB"].head(5).mean()
            last5_ast = log["AST"].head(5).mean()
            min_trend = log["MIN"].head(5).mean() - log["MIN"].mean()
            # Best-effort affiliation from prop selection text.
            team_guess = normalize_team_name(prop.get("away_team"))
            opponent = normalize_team_name(prop.get("home_team"))
            if prop.get("selection") and "under" in str(prop.get("selection")).lower():
                pass
            opp_row = tstats[tstats["team"] == opponent]
            opp_row = opp_row.iloc[0] if not opp_row.empty else pd.Series(dtype=float)
            opp_pts_adj = -0.06 * (opp_row.get("defense_score", 0))
            opp_reb_adj = -0.03 * (opp_row.get("rebounds_pg", 0) - tstats["rebounds_pg"].mean()) / 5
            opp_ast_adj = -0.03 * (opp_row.get("assists_pg", 0) - tstats["assists_pg"].mean()) / 4
            if market == "player_points":
                projection = 0.55 * last5_pts + 0.45 * season_pts + opp_pts_adj + 0.08 * min_trend
                label = "Points"
            elif market == "player_rebounds":
                projection = 0.55 * last5_reb + 0.45 * season_reb + opp_reb_adj + 0.04 * min_trend
                label = "Rebounds"
            elif market == "player_assists":
                projection = 0.55 * last5_ast + 0.45 * season_ast + opp_ast_adj + 0.04 * min_trend
                label = "Assists"
            else:
                continue
            edge = projection - line
            selection = str(prop.get("selection", ""))
            if "Over" in selection:
                signed_edge = edge
                rec = "Over" if edge >= 1.0 else "Pass"
            elif "Under" in selection:
                signed_edge = -edge
                rec = "Under" if edge <= -1.0 else "Pass"
            else:
                signed_edge = abs(edge)
                rec = "Lean Over" if edge > 0.8 else ("Lean Under" if edge < -0.8 else "Pass")
            rows.append(
                {
                    "event_id": str(event_id),
                    "player": player,
                    "team": team_guess,
                    "opponent": opponent,
                    "market": market,
                    "market_label": label,
                    "line": line,
                    "projection": round(float(projection), 2),
                    "edge": round(float(signed_edge), 2),
                    "confidence": min(88, 55 + abs(float(signed_edge)) * 8),
                    "recommendation": rec,
                    "notes": "Projection blends season average, last-5 form, minutes trend, and opponent adjustment.",
                }
            )
        return pd.DataFrame(rows)


def load_seed_priors(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()


def load_team_history(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame(columns=["team", "program_tourney_score", "coach_tourney_score", "continuity_score", "notes"])


def load_manual_overrides(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame(columns=["team", "player", "status", "minutes_impact", "usage_impact", "defense_impact", "notes"])


def merge_user_csv(base_df: pd.DataFrame, uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return base_df
    try:
        user_df = pd.read_csv(uploaded_file)
        if base_df.empty:
            return user_df
        merged = pd.concat([base_df, user_df], ignore_index=True)
        dedupe_cols = [c for c in ["team", "player", "status"] if c in merged.columns]
        if dedupe_cols:
            merged = merged.drop_duplicates(subset=dedupe_cols, keep="last")
        return merged
    except Exception:
        return base_df
