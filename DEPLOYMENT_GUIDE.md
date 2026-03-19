# Deployment Guide

## Streamlit Community Cloud
1. Push the contents of this folder to your GitHub repo root.
2. In Streamlit Community Cloud, create a new app.
3. Choose the repo, branch `main`, and entrypoint `app.py`.
4. Add the optional secret `THE_ODDS_API_KEY` if you want better live odds and props.
5. Deploy.

## Render
1. Push this folder to your repo.
2. Create a new Web Service from the repo.
3. Render will detect `render.yaml`, or you can manually use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `./start.sh`
4. Add the environment variable `THE_ODDS_API_KEY` if desired.
5. Deploy.

## Notes
- The app runs without the odds key, but live odds and props are stronger when it is set.
- Public live sources can be inconsistent. This build intentionally falls back to built-in tournament data so the app remains usable.
