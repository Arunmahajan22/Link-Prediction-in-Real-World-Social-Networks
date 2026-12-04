# Witness–Judge · Panel Demo

A presentation-style front end for `witness_judge_lp.py` (Capstone CPG-139, TIET Patiala).
It runs the real model: training, explanations and tests all happen live.

## Start it

```bash
pip install -r requirements.txt
python server.py
```

The browser opens at **http://localhost:8765**. On Windows you can double-click `run_demo.bat`.
Stop with Ctrl+C in the terminal.

Keep these together in one folder: `server.py`, `witness_judge_lp.py`, `mentor_table.csv`, the `web/` folder.

**No internet at the venue?** Karate and Synthetic work offline. For the others, put `football.gml`,
`dolphins.gml`, `polbooks.gml`, `jazz.net` in a `data/` folder next to `server.py` (run once with internet
and they are saved there automatically).

## Before the panel (important)

Training Football or Polbooks takes a few minutes on a laptop CPU. Do the slow parts first:

```bash
python server.py --warm karate,football
```

That trains both in the background while you set up. Then, in step 6, press **Train ours on the missing cells**
to fill the mentor's benchmark (12 runs). Runs stay in memory while the server is running, so refreshing the
page loses nothing. Restarting the server clears them.

Keep one Karate run for live training in front of the panel: it finishes in about a minute.

## The six steps (← → arrow keys move between them)

| Step | What you say | What you click |
|---|---|---|
| 1 · The problem | Classifiers give a score but no faithful reason. Our model splits into a Witness and a Judge. | Next |
| 2 · Architecture | Walk the pipeline: subgraph → Witness → hard gate → **barrier** → Judge → answer. Then the comparison table and the loss. | **Play** |
| 3 · Train live | "We hide 20% of the links; the model never sees them." Show the live curve, then the metrics and the isolation banner. | Karate · 20% · **Train** |
| 4 · Ask the model | Ask a panel member to name two nodes. Click them (or type), press **Ask**. Read out the six numbered reasons. Turn off **Show discarded edges** to show exactly what the Judge saw. | **Ask the model**, quick picks |
| 5 · Proof | **Scramble** the discarded edges: the answer does not move. Without the barrier it would. Then run the audit over 100 hidden links. | **Scramble**, **Run audit** |
| 6 · Compare | Same split vs classic heuristics; the mentor's six baselines; what each approach can tell you about its own answer. The takeaways box is written from the numbers on screen. | metric and negative switches |

### Good things to let the panel try
- **A hidden real link** and **A tricky non-link** buttons in step 4 (a non-link that shares a neighbour, so it looks like a link).
- **Upload a network** in step 3: any edge list (`u v` per line), `.gml` or `.net`.
- **Ablation: no Witness** under Advanced settings: train it and show there is no evidence and no isolation test.

## Honesty notes
- Every number on screen comes from the run you trained. Nothing is precomputed or hard-coded.
- If the necessity margin is negative or the reliability is LOW, the app says so; that is a prompt to retrain
  with a larger λ necessity, not something to hide.
- "Hidden" (the ratio) is read as the test fraction: train = 1 − hidden − validation. Check this matches how the
  mentor's paper split the data before you quote the comparison.
