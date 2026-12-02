# lol-draft

A League of Legends draft tool built on real ranked match data: champion
synergies, lane counters and exact team compositions, always with an
uncertainty attached.

**Milestone 1 (this version): the data pipeline**

```
Riot API ──crawl.py──▶ data/raw/*.json.gz ──flatten.py──▶ data/parquet/*.parquet ──explore.py──▶ answers
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then paste your key into .env
```

Get a key at <https://developer.riotgames.com> (sign in with your Riot
account; the development key is on the dashboard). **Development keys expire
every 24 hours**: when the crawler stops with "key expired", regenerate it,
update `.env` and rerun the same command.

## 1. Crawl matches

```bash
python crawl.py --platform euw1 --max-matches 10000
```

- Seeds players from the Challenger, Grandmaster and Master ladders, lists
  their recent ranked solo/duo games (last 14 days by default), and saves
  each new match to `data/raw/euw1/`.
- Development keys allow 100 requests per 2 minutes per region, so expect
  roughly **3–4 hours for 10,000 matches**. Run it in the evening.
- Stop it any time (Ctrl+C) and rerun the same command: it resumes.
- Useful options:
  - `--tiers CHALLENGER GRANDMASTER MASTER DIAMOND --pages 2`: more players,
    including lower tiers
  - `--since 2026-11-19`: only matches after a date (e.g. the start of a patch)
  - `--platform kr`: another region. Each region has its own rate limit, so
    you can run several terminals in parallel. euw1 and eun1 share the
    `europe` match routing, though.

## 2. Build the tables

```bash
python flatten.py
```

Creates `data/parquet/`:

| file | one row per | main columns |
|---|---|---|
| `matches.parquet` | match | patch, game_start, duration_s, roles_complete, seed_tier |
| `participants.parquet` | player in a match | match_id, team_id, side, role, champion, win, puuid |
| `bans.parquet` | ban | match_id, team_id, pick_turn, champion |

Remakes (under 5 minutes) and early surrenders are dropped. `seed_tier` is the
ladder tier of the player whose history the match came from. It's a rough
rank bracket, since the other 9 players can be a bit higher or lower.

## 3. Explore

```bash
python explore.py summary                       # what's in the data
python explore.py sparsity                      # how fast data runs out for 1, 2, 3-champion combos
python explore.py champions --role MID          # win rates by champion and role
python explore.py duos                          # best same-team synergies
python explore.py duos --champion Orianna --sort worst
python explore.py counters --champion Ahri      # lane matchups
python explore.py counters --champion Ahri --any-role
python explore.py comp --allies Orianna "Jarvan IV" --enemies Yasuo   # exact situation
```

Filters go **before** the command:

```bash
python explore.py --patch 26.23 --min-tier MASTER duos
```

Champion names are forgiving (`jarvan`, `Jarvan IV`, `wukong`/`MonkeyKing` style API names).

### Reading the results

- **ci_low / ci_high**: 95% confidence interval of the win rate. A champion
  at 53% with an interval of 47–59% has **not** been shown to be good.
- **synergy_pts** (duos): observed win rate minus what the two champions'
  individual win rates predict. Positive means they do better together
  than apart.
- **clear_signal**: the prediction falls outside the confidence interval.
  Beware: with hundreds of pairs tested, about 5% will be flagged by pure
  chance. Trust signals that are large, backed by many games, and stable
  across patches.
- **comp** with fewer than 100 games is a hint, not a fact. The
  `sparsity` command shows why this happens so fast with 3+ champions.

## 4. Guess enemy lanes

In champion select you see enemy champions, not their roles. `lanes.py`
combines where each champion is usually played with the rule that the 5
enemies all play different roles.

```bash
python lanes.py roles --champion Yasuo                         # where Yasuo is played
python lanes.py guess --enemies Yasuo Malphite                 # likely roles of each enemy
python lanes.py guess --enemies Yasuo Malphite Leona --my-role MID   # who is my lane opponent?
python lanes.py guess --enemies Yasuo Malphite --fix Malphite=SUPPORT  # a role you already know
python lanes.py evaluate                                       # accuracy on your own data
```

`evaluate` hides 20% of matches, learns role frequencies on the rest, then
hides the roles of 1 to 5 champions per held-out team and tries to recover
them. It compares against the naive guess (each champion's most common role)
and checks calibration: when the tool says 80%, is it right about 80% of the
time?

## 5. Get pick suggestions

```bash
python draft.py suggest --role MID
python draft.py suggest --role MID --allies JarvanIV:JUNGLE Leona:SUPPORT --enemies Yasuo Malphite
python draft.py suggest --role MID --enemies Yasuo --fix Yasuo=MID --bans Zed --pool Orianna Ahri Syndra Viktor
python draft.py weights      # which role pairings matter, measured on your data
python draft.py evaluate     # does the draft predict the winner? (held-out matches)
```

For each champion you could play in your role, the score adds up:

| part | what it measures |
|---|---|
| strength | its win rate in your role |
| synergy | with each ally, in the ally's role (roles optional: `JarvanIV` alone is guessed) |
| matchups | against each enemy, weighted by where that enemy probably plays (`lanes.py`) |
| lane opponent not picked yet | expected effect of the likely picks still to come |
| counter risk | what a clear counter-pick could cost you if your lane opponent picks after you |

The same formula covers first pick and last pick. With few enemies visible, the
counter risk matters and safe picks rise. With your lane opponent known, the
matchup takes over. `--risk-aversion` (default 0.5) sets how much the risk lowers
the ranking.

**Shrinkage.** Every effect is estimated from games, then pulled toward zero
according to how many games back it. The prior assumes that most champion
pairings have no real effect and a share of them do, and it fits that share
and the typical effect size on your data, separately for each role pairing
(that's what `weights` shows). Small, noisy effects get pulled to about 0, while
large effects backed by many games survive.

**Known limitation of v1.** Effects are estimated one table at a time
(strength, then pairs). A strong synergy inflates a champion's overall
strength, which can leak small fake effects into other pairs. That's what the
v2 model fixes.

### v2: the joint model

```bash
python draft.py tune
```

`joint.py` fits **one regularized logistic regression on whole matches**:
side + champion strength + ally pairs + matchups, all at once, so each win is
credited once. Each block has its own penalty (L1 or L2). `tune` chooses them:

1. It splits the matches into **fit** (60%), **validation** (20%) and **test** (20%).
2. On fit/validation it picks the penalty type and strength, then how much
   room synergies and matchups get. A scale of 0 means the block didn't help
   and is switched off.
3. It refits on fit + validation and compares **v1 and v2 on the test
   matches**, which no step has seen.
4. It saves the decision in `data/models/v2.json`. `suggest`, `weights` and
   the draft page use v2 **only if it beat v1**.

Rerun `tune` after a big new batch of matches. The page reloads by itself
when the data or the tuning result changes.

## 6. The draft page

```bash
pip install -r requirements.txt     # adds streamlit and numpy (with uv: uv pip install -r requirements.txt)
streamlit run app.py
```

Open <http://localhost:8501> in your browser. From WSL it also works in your
Windows browser. Fill in your role, your teammates' picks (their roles are
known in champion select), the enemy picks (roles are guessed, or set them if
you know them) and the bans. The table updates on every change.

- **Sidebar:** which patches and minimum rank to use, risk aversion, and your
  champion pool.
- **"Your lane opponent not picked yet"**: how likely it is that your real
  opponent hasn't been picked yet.
- **"Why?"**: what each suggestion is based on.
- A blue note appears when the top 2 picks are closer than their uncertainty.

The model is fitted once per patch and rank selection, then reused, so the
first load takes a few seconds (longer with v2) and later changes are instant.
The page reloads by itself after `flatten.py` or `draft.py tune`.

### Your champion pool

In the sidebar, under **You**, enter your Riot ID (`Name#TAG`) and click
**Load my games**, or from the terminal:

```bash
python mypool.py --riot-id "Name#TAG" --games 50
```

This reads your recent ranked solo/duo games (reusing matches the crawler
already saved, so fewer requests) and your champion mastery, and saves
`data/me/profile_euw1.json`. Then:

- **"Only champions I play in this role"** restricts suggestions to champions
  you've played in your current role. **"Also consider these"** adds others.
- **You** = your recent games on that champion in that role, **Mastery** =
  your mastery points.
- A note shows the best pick outside your pool and how many points you give
  up by sticking to your champions.

Your personal win rates aren't used to re-rank: over 10–20 games they're
mostly noise. If the crawler is running, both share your key's rate limit, so
loading takes a bit longer.

## Tests

Offline tests with a fake Riot API and synthetic matches that contain
planted effects (the tests check that the pipeline finds them):

```bash
python -m pytest -q
```

## Roadmap

1. ~~Data pipeline: crawl, flatten, explore~~
2. ~~Enemy lane guesser~~
3. ~~Draft scorer (strength, synergy, matchups, counter risk, shrinkage)~~
4. ~~Joint model (v2)~~ (next: smarter guess of what the enemy will pick next)
5. ~~Your champion pool from your Riot ID~~
6. ~~Streamlit draft page~~ (next: live sync with the League client)
7. Team mode: your 5 players' pools, plus scouting the opposing team

## Notes

- Data comes from the official Riot Games API. This project isn't endorsed
  by Riot Games.
- `puuid` values are Riot's anonymized player IDs. Keep `data/` out of git
  (already in `.gitignore`).
