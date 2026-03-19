from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


TEAM_ALIASES: Dict[str, str] = {
    "st john's": "St. John's",
    "st. johns": "St. John's",
    "st johns": "St. John's",
    "saint john's": "St. John's",
    "saint mary's": "Saint Mary's",
    "saint marys": "Saint Mary's",
    "st mary's": "Saint Mary's",
    "st. mary's": "Saint Mary's",
    "st marys": "Saint Mary's",
    "saint louis": "Saint Louis",
    "st louis": "Saint Louis",
    "st. louis": "Saint Louis",
    "miami": "Miami (FL)",
    "miami fl": "Miami (FL)",
    "miami fla": "Miami (FL)",
    "miami oh": "Miami (OH)",
    "north carolina state": "NC State",
    "cal baptist": "California Baptist",
    "california baptist": "California Baptist",
    "hawai'i": "Hawaii",
    "hawaii": "Hawaii",
    "queens (nc)": "Queens",
    "smu mustangs": "SMU",
    "uconn huskies": "UConn",
    "connecticut": "UConn",
    "uscf": "South Florida",
    "south florida bulls": "South Florida",
    "north carolina tar heels": "North Carolina",
    "brigham young": "BYU",
    "prairie view": "Prairie View A&M",
}


def normalize_team_name(name: str | None) -> str:
    if name is None:
        return ""
    raw = str(name).strip()
    if not raw:
        return ""
    compact = (
        raw.lower()
        .replace("&", "and")
        .replace(".", "")
        .replace("’", "'")
        .replace("`", "'")
    )
    compact = " ".join(compact.split())
    if compact in TEAM_ALIASES:
        return TEAM_ALIASES[compact]
    title = raw.strip()
    return title


CONFERENCE_STRENGTH = {
    "SEC": 1.00,
    "Big 12": 0.98,
    "Big Ten": 0.96,
    "ACC": 0.93,
    "Big East": 0.88,
    "WCC": 0.72,
    "Mountain West": 0.68,
    "Atlantic 10": 0.62,
    "American": 0.55,
    "Missouri Valley": 0.52,
    "MAC": 0.44,
    "CAA": 0.42,
    "Ivy": 0.40,
    "WAC": 0.38,
    "Big West": 0.38,
    "C-USA": 0.37,
    "Patriot": 0.34,
    "Southland": 0.33,
    "ASUN": 0.31,
    "Big Sky": 0.30,
    "Summit": 0.30,
    "Southern": 0.29,
    "Sun Belt": 0.29,
    "Ohio Valley": 0.27,
    "MAAC": 0.26,
    "MEAC": 0.22,
    "SWAC": 0.22,
    "NEC": 0.20,
    "Big South": 0.20,
    "Horizon": 0.33,
    "America East": 0.26,
}


def load_tournament_field(path: Path) -> pd.DataFrame:
    field = pd.read_csv(path)
    field["team"] = field["team"].map(normalize_team_name)
    field["team_key"] = field["team"].str.lower()
    field["conference_strength"] = field["conference"].map(CONFERENCE_STRENGTH).fillna(0.35)
    field["seed_strength"] = (17 - field["seed"]) / 16.0
    field["overall_strength"] = (69 - field["overall_seed"]) / 68.0
    return field


SEED_ORDER = [(1, 16), (8, 9), (5, 12), (4, 13), (6, 11), (3, 14), (7, 10), (2, 15)]


def _slot_label(region: str, seed: int, field: pd.DataFrame) -> str:
    rows = field[(field["region"] == region) & (field["seed"] == seed)].copy()
    if rows.empty:
        return f"{region} {seed}"
    if len(rows) == 1:
        return rows.iloc[0]["team"]
    return "Winner of " + "/".join(rows.sort_values("overall_seed")["team"].tolist())



def build_bracket_schedule(field: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []

    # First Four
    for group_name in [g for g in field["first_four_group"].dropna().unique().tolist() if g]:
        group_rows = field[field["first_four_group"] == group_name].sort_values("overall_seed")
        if len(group_rows) != 2:
            continue
        a, b = group_rows.iloc[0], group_rows.iloc[1]
        rows.append(
            {
                "event_id": f"FF_{group_name}",
                "round": "First Four",
                "region": a["region"],
                "slot": group_name,
                "away_team": a["team"],
                "home_team": b["team"],
                "status": "Scheduled",
                "start_display": "Dayton • TBD",
                "is_placeholder": False,
            }
        )

    # Round of 64 bracket structure
    for region in ["East", "West", "South", "Midwest"]:
        for high_seed, low_seed in SEED_ORDER:
            away_team = _slot_label(region, low_seed, field)
            home_team = _slot_label(region, high_seed, field)
            rows.append(
                {
                    "event_id": f"R64_{region}_{high_seed}_{low_seed}",
                    "round": "Round of 64",
                    "region": region,
                    "slot": f"{high_seed}v{low_seed}",
                    "away_team": away_team,
                    "home_team": home_team,
                    "status": "Scheduled",
                    "start_display": f"{region} • TBD",
                    "is_placeholder": "Winner of" in away_team or "Winner of" in home_team,
                }
            )
    return pd.DataFrame(rows)



def build_fallback_team_stats(field: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []
    for _, row in field.iterrows():
        quality = float(row["overall_strength"])
        win_pct = float(row["win_pct"])
        conf = float(row["conference_strength"])
        seed = int(row["seed"])
        # Synthetic baseline so every tournament team has a usable row even if the live scrape is thin.
        ppg = 65 + 17 * quality + 4.5 * (win_pct - 0.5) + 3 * conf
        opp_ppg = 76 - 13 * quality - 2.0 * (win_pct - 0.5) - 2.2 * conf
        fg_pct = 40.5 + 6.2 * quality + 1.3 * conf
        three_pct = 30.0 + 6.0 * quality + 1.0 * conf
        ft_pct = 67.5 + 8.5 * quality
        rebounds_pg = 31.0 + 4.8 * quality + 0.8 * conf
        assists_pg = 11.0 + 6.0 * quality + 0.6 * conf
        turnovers_pg = 14.5 - 2.8 * quality - 0.4 * conf
        steals_pg = 4.8 + 3.1 * quality
        blocks_pg = 2.1 + 2.3 * quality
        last10 = min(0.98, max(0.15, win_pct + 0.08 * (quality - 0.5)))
        last5 = min(0.98, max(0.10, win_pct + 0.11 * (quality - 0.5)))
        ap_rank = max(0, round(100 - 1.35 * row["overall_seed"], 1))
        rows.append(
            {
                "team": row["team"],
                "ppg": round(ppg, 1),
                "opp_ppg": round(opp_ppg, 1),
                "fg_pct": round(fg_pct, 1),
                "three_pct": round(three_pct, 1),
                "ft_pct": round(ft_pct, 1),
                "rebounds_pg": round(rebounds_pg, 1),
                "assists_pg": round(assists_pg, 1),
                "turnovers_pg": round(turnovers_pg, 1),
                "steals_pg": round(steals_pg, 1),
                "blocks_pg": round(blocks_pg, 1),
                "last10_win_pct": round(last10, 3),
                "last5_win_pct": round(last5, 3),
                "ap_rank_score": ap_rank,
            }
        )
    return pd.DataFrame(rows)



def merge_with_fallback_stats(field: pd.DataFrame, live_team_stats: pd.DataFrame | None) -> pd.DataFrame:
    base = build_fallback_team_stats(field)
    if live_team_stats is None or live_team_stats.empty:
        return base
    live = live_team_stats.copy()
    live["team"] = live["team"].map(normalize_team_name)
    merged = base.merge(live, on="team", how="left", suffixes=("", "_live"))
    stat_cols = [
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
    ]
    for col in stat_cols:
        live_col = f"{col}_live"
        if live_col in merged.columns:
            merged[col] = pd.to_numeric(merged[live_col], errors="coerce").fillna(merged[col])
            merged.drop(columns=[live_col], inplace=True)
    return merged[base.columns.tolist()]



def synthetic_market_from_seeds(field: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    seed_map = field.set_index("team")["seed"].to_dict()
    strength_map = field.set_index("team")["overall_strength"].to_dict()
    rows = []
    for _, row in schedule.iterrows():
        away = row["away_team"]
        home = row["home_team"]
        if "Winner of" in away or "Winner of" in home:
            continue
        away_seed = seed_map.get(away, 8)
        home_seed = seed_map.get(home, 8)
        away_strength = strength_map.get(away, 0.5)
        home_strength = strength_map.get(home, 0.5)
        home_spread = round((home_seed - away_seed) * 1.65 + (away_strength - home_strength) * 5.8, 1)
        total = round(137.5 + (away_strength + home_strength) * 18.5, 1)
        price_delta = max(-1600, min(1600, int(home_spread * 42)))
        if home_spread < 0:
            home_ml = -110 - abs(price_delta)
            away_ml = 100 + abs(price_delta)
        else:
            away_ml = -110 - abs(price_delta)
            home_ml = 100 + abs(price_delta)
        rows.append(
            {
                "event_id": row["event_id"],
                "away_team": away,
                "home_team": home,
                "market_spread": home_spread,
                "market_total": total,
                "away_ml": away_ml,
                "home_ml": home_ml,
                "book": "Synthetic",
            }
        )
    return pd.DataFrame(rows)
