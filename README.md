# Passing under pressure in the 2025 NWSL

When a player receives the ball under pressure and completes a pass, how often does her teammate have room to play?

This EDAV final project examines **84,428 pass receptions across 160 matches** in the 2025 National Women’s Soccer League. It uses SkillCorner event data from the CSAS Data Challenge.

Read the [full analysis](pressure/README.md) for the pitch maps, passing outcomes and methods.

## Key finding

The analysis measures pressure at each player’s first touch. When the passer received the ball under high or very high pressure, **28.4%** of eligible completed passes reached a teammate under low or no pressure. This **Pressure Relief Rate** represents 2,131 of the 7,495 passes that could be matched to the intended teammate with a recorded pressure rating.

![Pressure relief rates by pass direction were 51.0% backward, 25.4% sideways and 3.0% forward.](pressure/figures/pressure-relief.png)

Backward passes relieved pressure most often. Field position and available passing options vary by direction, so these rates alone cannot tell a player which pass to choose.

## Reproduce the figures

The [aggregate tables](pressure/tables/) are included. You can draw all five figures without a SkillCorner account or raw match files.

Use Python 3.10 or newer. Run these commands from the repository root on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pressure/plot.py
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Then run the same install and plotting commands.

The script writes five PNGs to [pressure/figures/](pressure/figures/) and prints counts and percentages. With the included tables, the last line should read `Pressure relief: 2,131 of 7,495 (28.4%)`.

## Rebuild the tables from match files

This optional step requires access to SkillCorner’s 2025 NWSL data (edition `1093`). If you already have the match files under `data/nwsl/1093/<match_id>/`, skip the download.

1. Copy [.env.example](.env.example) to `.env` in the repository root if you do not already have one.
2. Set `SKILLCORNER_API_TOKEN` or both `SKILLCORNER_USERNAME` and `SKILLCORNER_PASSWORD`. Keep `NWSL_EDITION_ID=1093`. Environment variables take precedence over the file.
3. Run `python scripts/download_data.py`. The downloader skips existing files. Run `python scripts/download_data.py --help` for options, including `--list-editions`, `--limit` and `--all-files`.

With the files in place, run the following from the repository root.

```sh
python pressure/summarize.py
python pressure/plot.py
```

The summary reads one `player_possessions.csv` or `player_possessions.csv.gz` per match and **overwrites the three aggregate tables**. A partial download or a different set of accessible matches can change the results. Keep credentials and raw match files private. Git ignores `.env` and `data/`.

## Project layout

| Path | Contents |
| --- | --- |
| [scripts/](scripts/) | SkillCorner downloader and API client |
| [pressure/](pressure/) | Analysis report, [summarization](pressure/summarize.py) and [plotting](pressure/plot.py) scripts |
| [pressure/tables/](pressure/tables/) | Aggregate counts without player or match identifiers |
| [pressure/figures/](pressure/figures/) | Pitch maps and charts used in the report |
