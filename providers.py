from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests

from .tournament import (
    build_bracket_schedule,
    load_tournament_field,
    merge_with_fallback_stats,
    normalize_team_name,
    synthetic_market_from_seeds,
)


@dataclass
class Bundle:
    field: pd.DataFrame
    schedule: pd.DataFrame
    games: pd.DataFrame
    team_stats: pd.DataFrame
    odds: pd.DataFrame
    injuries: pd.DataFrame
    props: pd.DataFrame
    diagnostics: List[str] = field(default_factory=list)


class TournamentHub:
    def __init__(
        self,
        base_dir: Path,
        odds_api_key: Optional[str] = None,
        uploaded_team_stats=None,
        uploaded_props=None,
    ):
        self.base_dir = Path(base_dir)
        self.data_dir = self.base_dir / "data"
        self.odds_api_key = odds_api_key
        self.uploaded_team_stats = uploaded_team_stats
        self.uploaded_props = uploaded_props
        self.timeout = 15

    def _diag(self, diagnostics: List[str], msg: str) -> None:
        diagnostics.append(msg)

    def _safe_get_json(self, url: str, diagnostics: List[str], params=None):
        try:
            r = requests.get(url, params=params, timeout=self.timeout, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            self._diag(diagnostics, f"Request failed for {url}: {exc}")
            return None

    def _safe_get_text(self, url: str, diagnostics: List[str], params=None) -> str:
        try:
            r = requests.get(url, params=params, timeout=self.timeout, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            return r.text
        except Exception as exc:
            self._diag(diagnostics, f"Text request failed for {url}: {exc}")
            return ""

    def load_field(self) -> pd.DataFrame:
        return load_tournament_field(self.data_dir / "tournament_field_2026.csv")

    def load_uploaded_team_stats(self) -> pd.DataFrame:
        if self.uploaded_team_stats is None:
            return pd.DataFrame()
        try:
            df = pd.read_csv(self.uploaded_team_stats)
            if "team" in df.columns:
                df["team"] = df["team"].map(normalize_team_name)
            return df
        except Exception:
            return pd.DataFrame()

    def load_uploaded_props(self) -> pd.DataFrame:
        if self.uploaded_props is None:
            return pd.DataFrame()
        try:
            return pd.read_csv(self.uploaded_props)
        except Exception:
            return pd.DataFrame()

    def load_demo_bundle(self) -> Bundle:
        diagnostics: List[str] = []
        field = self.load_field()
        schedule = build_bracket_schedule(field)
        team_stats = merge_with_fallback_stats(field, self.load_uploaded_team_stats())
        odds = synthetic_market_from_seeds(field, schedule)
        injuries = pd.read_csv(self.data_dir / "manual_overrides_template.csv")
        props = self.load_uploaded_props()
        if props.empty and (self.data_dir / "demo_player_props.csv").exists():
            props = pd.read_csv(self.data_dir / "demo_player_props.csv")
        self._diag(diagnostics, f"Demo bundle loaded with {len(field)} tournament teams and {len(schedule)} scheduled games.")
        return Bundle(field, schedule, schedule.copy(), team_stats, odds, injuries, props, diagnostics)

    def load_live_bundle(self) -> Bundle:
        diagnostics: List[str] = []
        field = self.load_field()
        schedule = build_bracket_schedule(field)

        live_games = self.fetch_espn_scoreboard(diagnostics)
        if live_games.empty:
            self._diag(diagnostics, "No live ESPN tournament games were returned, so the app is falling back to the built-in bracket schedule.")
            games = schedule.copy()
        else:
            games = live_games.copy()

        live_stats = self.fetch_espn_team_stats_table(diagnostics)
        uploaded_stats = self.load_uploaded_team_stats()
        live_stats = pd.concat([live_stats, uploaded_stats], ignore_index=True) if not uploaded_stats.empty else live_stats
        team_stats = merge_with_fallback_stats(field, live_stats)
        if len(team_stats) < len(field):
            self._diag(diagnostics, "Some teams were missing from live stats, so fallback tournament baselines were used.")

        odds = self.fetch_odds_api_markets(diagnostics)
        espn_odds = self.fetch_espn_odds_from_games(games)
        if odds.empty:
            odds = espn_odds
            if odds.empty:
                odds = synthetic_market_from_seeds(field, schedule)
                self._diag(diagnostics, "Live odds were unavailable, so synthetic seed-based lines were generated as a fallback.")
        else:
            if not espn_odds.empty:
                odds = pd.concat([odds, espn_odds], ignore_index=True)
                odds = odds.sort_values("book").drop_duplicates(subset=["away_team", "home_team"], keep="first")

        injuries = self.fetch_injuries_for_games(games, diagnostics)
        if (self.data_dir / "manual_overrides_template.csv").exists():
            manual = pd.read_csv(self.data_dir / "manual_overrides_template.csv")
            injuries = pd.concat([injuries, manual], ignore_index=True) if not manual.empty else injuries
        props = self.fetch_player_props(games, diagnostics)
        uploaded_props = self.load_uploaded_props()
        if not uploaded_props.empty:
            props = pd.concat([props, uploaded_props], ignore_index=True)
        return Bundle(field, schedule, games, team_stats, odds, injuries, props, diagnostics)

    def fetch_espn_scoreboard(self, diagnostics: List[str]) -> pd.DataFrame:
        url = (
            "https://site.api.espn.com/apis/site/v2/sports/basketball/"
            "mens-college-basketball/scoreboard?dates=20260317-20260406&groups=100&limit=500"
        )
        data = self._safe_get_json(url, diagnostics)
        if not isinstance(data, dict):
            return pd.DataFrame()
        rows = []
        for event in data.get("events", []) or []:
            competitions = event.get("competitions") or []
            if not competitions:
                continue
            comp = competitions[0]
            comps = comp.get("competitors") or []
            if len(comps) != 2:
                continue
            away = next((c for c in comps if c.get("homeAway") == "away"), comps[0])
            home = next((c for c in comps if c.get("homeAway") == "home"), comps[-1])
            odds = (comp.get("odds") or [{}])[0]
            rows.append(
                {
                    "event_id": event.get("id"),
                    "round": ((event.get("season") or {}).get("type", {})).get("name", "Tournament"),
                    "region": "Live",
                    "slot": "live",
                    "away_team": normalize_team_name(((away.get("team") or {}).get("displayName"))),
                    "home_team": normalize_team_name(((home.get("team") or {}).get("displayName"))),
                    "away_team_id": (away.get("team") or {}).get("id"),
                    "home_team_id": (home.get("team") or {}).get("id"),
                    "away_score": pd.to_numeric(away.get("score"), errors="coerce"),
                    "home_score": pd.to_numeric(home.get("score"), errors="coerce"),
                    "status": ((comp.get("status") or {}).get("type") or {}).get("description", "Scheduled"),
                    "start_display": ((comp.get("status") or {}).get("type") or {}).get("shortDetail", "TBD"),
                    "market_spread": pd.to_numeric(odds.get("spread"), errors="coerce"),
                    "market_total": pd.to_numeric(odds.get("overUnder"), errors="coerce"),
                    "away_ml": pd.to_numeric((odds.get("awayTeamOdds") or {}).get("moneyLine"), errors="coerce"),
                    "home_ml": pd.to_numeric((odds.get("homeTeamOdds") or {}).get("moneyLine"), errors="coerce"),
                    "is_placeholder": False,
                }
            )
        return pd.DataFrame(rows)

    def fetch_espn_odds_from_games(self, games: pd.DataFrame) -> pd.DataFrame:
        if games.empty:
            return pd.DataFrame()
        cols = [c for c in ["event_id", "away_team", "home_team", "market_spread", "market_total", "away_ml", "home_ml"] if c in games.columns]
        if len(cols) < 6:
            return pd.DataFrame()
        odds = games[cols].copy()
        odds["book"] = "ESPN"
        return odds

    def fetch_odds_api_markets(self, diagnostics: List[str]) -> pd.DataFrame:
        if not self.odds_api_key:
            self._diag(diagnostics, "THE_ODDS_API_KEY is not set, so premium live odds and props are unavailable.")
            return pd.DataFrame()
        url = "https://api.the-odds-api.com/v4/sports/basketball_ncaab/odds"
        data = self._safe_get_json(
            url,
            diagnostics,
            params={
                "apiKey": self.odds_api_key,
                "regions": "us",
                "markets": "h2h,spreads,totals",
                "oddsFormat": "american",
            },
        )
        if not isinstance(data, list):
            return pd.DataFrame()
        rows = []
        for event in data:
            away_team = normalize_team_name(event.get("away_team"))
            home_team = normalize_team_name(event.get("home_team"))
            for bookmaker in event.get("bookmakers", []) or []:
                row = {
                    "event_id": event.get("id"),
                    "away_team": away_team,
                    "home_team": home_team,
                    "book": bookmaker.get("title", "OddsAPI"),
                    "market_spread": None,
                    "market_total": None,
                    "away_ml": None,
                    "home_ml": None,
                }
                for market in bookmaker.get("markets", []) or []:
                    if market.get("key") == "h2h":
                        for out in market.get("outcomes", []) or []:
                            nm = normalize_team_name(out.get("name"))
                            if nm == away_team:
                                row["away_ml"] = out.get("price")
                            elif nm == home_team:
                                row["home_ml"] = out.get("price")
                    elif market.get("key") == "spreads":
                        for out in market.get("outcomes", []) or []:
                            nm = normalize_team_name(out.get("name"))
                            if nm == home_team:
                                row["market_spread"] = out.get("point")
                    elif market.get("key") == "totals":
                        for out in market.get("outcomes", []) or []:
                            if out.get("name") == "Over":
                                row["market_total"] = out.get("point")
                rows.append(row)
        odds = pd.DataFrame(rows)
        if odds.empty:
            return odds
        return odds.sort_values("book").drop_duplicates(subset=["away_team", "home_team"], keep="first")

    def fetch_injuries_for_games(self, games: pd.DataFrame, diagnostics: List[str]) -> pd.DataFrame:
        if games.empty or "away_team_id" not in games.columns:
            return pd.DataFrame(columns=["team", "player", "status", "minutes_impact", "usage_impact", "defense_impact", "notes"])
        team_ids = sorted({str(x) for x in pd.concat([games.get("away_team_id"), games.get("home_team_id")]).dropna().unique()})
        rows = []
        for team_id in team_ids:
            url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/teams/{team_id}/injuries"
            data = self._safe_get_json(url, diagnostics)
            if not isinstance(data, dict):
                continue
            team_name = normalize_team_name(((data.get("team") or {}).get("displayName")))
            for item in data.get("injuries", []) or []:
                athlete = item.get("athlete") or {}
                status = (item.get("status") or "").strip()
                rows.append(
                    {
                        "team": team_name,
                        "player": athlete.get("displayName"),
                        "status": status,
                        "minutes_impact": self.default_minutes_impact(status),
                        "usage_impact": self.default_usage_impact(status),
                        "defense_impact": self.default_defense_impact(status),
                        "notes": item.get("shortComment") or item.get("longComment") or "",
                    }
                )
        return pd.DataFrame(rows)

    def fetch_player_props(self, games: pd.DataFrame, diagnostics: List[str]) -> pd.DataFrame:
        if games.empty or not self.odds_api_key:
            return pd.DataFrame()
        rows = []
        for _, game in games.iterrows():
            event_id = game.get("event_id")
            if pd.isna(event_id):
                continue
            url = f"https://api.the-odds-api.com/v4/sports/basketball_ncaab/events/{event_id}/odds"
            data = self._safe_get_json(
                url,
                diagnostics,
                params={
                    "apiKey": self.odds_api_key,
                    "regions": "us",
                    "markets": "player_points,player_rebounds,player_assists",
                    "oddsFormat": "american",
                },
            )
            if not isinstance(data, dict):
                continue
            for bookmaker in data.get("bookmakers", []) or []:
                for market in bookmaker.get("markets", []) or []:
                    for out in market.get("outcomes", []) or []:
                        rows.append(
                            {
                                "event_id": str(event_id),
                                "book": bookmaker.get("title", "OddsAPI"),
                                "player": out.get("description") or out.get("name"),
                                "market": market.get("key"),
                                "selection": out.get("name"),
                                "line": out.get("point"),
                                "price": out.get("price"),
                                "away_team": game.get("away_team"),
                                "home_team": game.get("home_team"),
                            }
                        )
        return pd.DataFrame(rows)

    def fetch_espn_team_stats_table(self, diagnostics: List[str]) -> pd.DataFrame:
        urls = [
            "https://www.espn.com/mens-college-basketball/stats/team",
            "https://www.espn.com/mens-college-basketball/stats/_/view/team",
        ]
        tables = []
        for url in urls:
            html = self._safe_get_text(url, diagnostics)
            if not html:
                continue
            try:
                for tbl in pd.read_html(io.StringIO(html)):
                    if any("Team" in str(c) for c in tbl.columns):
                        tables.append(tbl)
            except Exception as exc:
                self._diag(diagnostics, f"pandas.read_html failed for ESPN team stats: {exc}")

        if not tables:
            return pd.DataFrame()

        base = None
        team_col = None
        for tbl in tables:
            cols = [str(c) for c in tbl.columns]
            matches = [c for c in cols if "Team" in c]
            if matches:
                base = tbl.copy()
                team_col = matches[0]
                break
        if base is None:
            return pd.DataFrame()

        rename_map = {
            team_col: "team",
            "PTS": "ppg",
            "OPTS": "opp_ppg",
            "FG%": "fg_pct",
            "3P%": "three_pct",
            "FT%": "ft_pct",
            "REB": "rebounds_pg",
            "AST": "assists_pg",
            "TO": "turnovers_pg",
            "STL": "steals_pg",
            "BLK": "blocks_pg",
        }
        df = base.rename(columns=rename_map)
        keep = [c for c in rename_map.values() if c in df.columns]
        if "team" not in keep:
            return pd.DataFrame()
        df = df[keep].copy()
        for col in [c for c in keep if c != "team"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["team"] = (
            df["team"].astype(str)
            .str.replace(r"^\d+\s+", "", regex=True)
            .str.replace(r"\(.*?\)", "", regex=True)
            .str.strip()
            .map(normalize_team_name)
        )
        return df.drop_duplicates(subset=["team"])

    def fetch_player_gamelog(self, player_name: str) -> pd.DataFrame:
        # Offline-safe lightweight fallback. The app treats uploaded/live props as the primary signal.
        return pd.DataFrame(
            {
                "PTS": [14, 16, 18, 12, 15],
                "REB": [5, 4, 6, 7, 5],
                "AST": [3, 4, 2, 5, 4],
                "MIN": [29, 31, 30, 27, 32],
            }
        )

    @staticmethod
    def default_minutes_impact(status: str) -> float:
        s = (status or "").lower()
        if "out" in s:
            return 28.0
        if "doubt" in s:
            return 20.0
        if "question" in s:
            return 11.0
        if "probable" in s:
            return 4.0
        return 0.0

    @staticmethod
    def default_usage_impact(status: str) -> float:
        s = (status or "").lower()
        if "out" in s:
            return 2.4
        if "doubt" in s:
            return 1.5
        if "question" in s:
            return 0.8
        if "probable" in s:
            return 0.3
        return 0.0

    @staticmethod
    def default_defense_impact(status: str) -> float:
        s = (status or "").lower()
        if "out" in s:
            return 1.5
        if "doubt" in s:
            return 1.0
        if "question" in s:
            return 0.5
        if "probable" in s:
            return 0.2
        return 0.0
