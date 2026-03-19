# March Madness Betting System v2

This is a rebuilt Streamlit app for the 2026 men's NCAA tournament.

## What changed from v1
- includes the full built-in 68-team 2026 tournament field
- matchup dropdowns work for every tournament team
- better alias matching across live feeds, uploads, and bracket data
- fallback team ratings keep the app usable even when public live feeds are incomplete
- diagnostics tab shows what failed instead of silently returning thin or broken boards
- live odds are optional and use `THE_ODDS_API_KEY`

## App sections
- Tournament Field
- Live Board
- Matchup Lab
- Team Explorer
- Props Lab
- Diagnostics
- Downloads
- Method

## Secrets
Optional:

```toml
THE_ODDS_API_KEY = "your_key_here"
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Use Streamlit Community Cloud or Render. See `deploy/DEPLOYMENT_GUIDE.md`.
