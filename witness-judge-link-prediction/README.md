<h1 align="center">Witness–Judge</h1>

<p align="center">
  <b>Link prediction where the explanation is the evidence, not a guess about it.</b>
</p>

<p align="center">
  <a href="<UI-LINK>"><b>Live demo</b></a> ·
  <a href="docs/Capstone_Report_CPG139.pdf">Report</a> ·
  <a href="docs/Poster_CPG139.pdf">Poster</a> ·
  <a href="notebooks/XAI_Witness_Judge_Link_Prediction.ipynb">Notebook</a> ·
  <a href="app">Demo app</a>
</p>

<p align="center"><sub>Capstone Project CPG 139 · CSED, Thapar Institute of Engineering & Technology, Patiala · 2026</sub></p>

---

```text
  ┌──────────────────────────────────────────────────────────────┐
  │  THE CASE        Will node u and node v form a link?          │
  │                                                               │
  │  WITNESS         "Here are the edges that matter."            │
  │  BARRIER         Everything else is removed. Not hidden,      │
  │                  not down-weighted. Removed.                  │
  │  JUDGE           Rules using that evidence and nothing else.  │
  │                                                               │
  │  VERDICT         p(u, v), plus the exact evidence behind it.  │
  └──────────────────────────────────────────────────────────────┘
```

## Why we built this

Ask a normal GNN *why* it predicted a link and you usually get a heat map from a tool like GNNExplainer. That map is produced **after** the prediction, by a second model trying to guess what the first one looked at. It can be wrong, and nothing forces it to be right.

We wanted a model that can't lie about its reasons. So we split the work in two, like a courtroom. The **Witness** picks a few edges as evidence. The **Judge** makes the prediction and is only allowed to see that evidence. If the explanation shows five edges, those five edges are literally all the Judge had.

## What's in this repo

There are two parts, and they do different jobs:

| | Notebook (`notebooks/`) | Demo app (`app/`) |
|---|---|---|
| Purpose | The full experiment behind the report | A live, clickable demo for the panel |
| Runs on | PyTorch Geometric, Colab or local | Plain PyTorch, no PyG, works on a laptop |
| Data | 5 networks, 70 / 15 / 15 split | Same networks; you pick how many links to hide |
| Output | Every table and figure in the report | Trains live, explains any pair, proves isolation |

The numbers in **Results** below come from the notebook. The demo trains a fresh model every time, so its numbers come from that run.

## How it works

1. **Subgraph.** For a pair (u, v), take the k-hop neighbourhood, with the target edge itself removed.
2. **Witness.** A GNN scores every edge in that neighbourhood.
3. **Hard gate.** A Gumbel gate keeps or drops each edge. The mask is truly 0 or 1, with an optional cap of K edges. A straight-through estimator lets gradients pass back during training.
4. **Barrier.** Only the kept edges are passed on. Nothing else crosses over.
5. **Judge.** A second, independent GNN recomputes its own node features (distance labels, degree) on that small graph and outputs p(u, v).

**Loss:** prediction loss + λ<sub>s</sub>·sparsity + λ<sub>n</sub>·necessity + λ<sub>st</sub>·stability

### System architecture

The system has three stages. The **Selector stage** loads the graph, cuts out the subgraph and picks the evidence. The **isolation barrier** lets only the evidence subgraph G<sub>s</sub> through. The **Predictor stage** turns that evidence into p(u, v). The **Evaluation** block then checks the output and runs the faithfulness tests.

## How the pipeline runs

```text
Load graph  →  Split edges  →  Sample random + hard negatives  →  Build training graph
                                                                        │
     ┌───────────────────────── 25 epochs ──────────────────────────────┘
     │   extract subgraph → Witness selects edges → Judge predicts
     │   → update weights → validate → keep best epoch
     └──────────────────────────────────────────────────────────────────┐
                                                                        ▼
Restore best model  →  Tune threshold on validation  →  Test once  →  Isolation + XAI checks
```

A few rules we were strict about, because link prediction leaks very easily:

- Edges are split **before** anything else touches the data.
- Validation and test edges never appear in the graph the model passes messages over.
- The target edge is removed from its own subgraph.
- Negatives are checked against the full graph, so a real edge is never used as a negative.
- The model and threshold are chosen on **validation** only. The test set is used once.

## Does the barrier actually hold?

This was the test we cared about most. After a prediction, we deleted, rewired or injected the edges the Witness had **thrown away**, then asked again.

| Model | Predictions that changed | Biggest change |
|---|:-:|:-:|
| **Witness–Judge** | **0 / 3,630** | **0.000** |
| Same model, soft mask instead of hard gate | 3,621 / 3,630 | 0.99 |
| Same model, node labels from the full graph | 3,621 / 3,630 | 0.99 |

The two "small" shortcuts look harmless but break the guarantee almost every time. The demo app shows this live with its **Scramble** button.

Compared with GNNExplainer run on SEAL (mean of 5 networks):

| | Witness–Judge | GNNExplainer on SEAL |
|---|:-:|:-:|
| Fidelity | **1.00** | 0.70 |
| Outputs changed by discarded edges | **0 %** | 97.5 % |
| Sufficiency | **0.76** | 0.74 |
| Sparsity | 0.81 | 0.81 |
| Stability across seeds | 0.43 | **0.53** |

## Results

These are from the notebook. Every method uses the same 70/15/15 split.

### Our model on each network (test set)

| Network | ROC-AUC | AP | Accuracy | F1 |
|---|:-:|:-:|:-:|:-:|
| Karate | 0.729 | 0.768 | 0.583 | 0.500 |
| Dolphins | 0.578 | 0.535 | 0.625 | 0.640 |
| Football | 0.841 | 0.845 | 0.799 | 0.786 |
| Polbooks | 0.740 | 0.719 | 0.667 | 0.703 |
| Jazz | **0.918** | **0.912** | **0.848** | **0.853** |

### How it compares

We compared against eight other methods: five classic heuristics (CN, JC, AA, RA, PA) and three GNNs (GCN, GraphSAGE, SEAL). The best score in each column is in bold.

**AUC**

| Method | Karate | Dolphins | Football | Polbooks | Jazz | Mean | Avg. rank |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CN | 0.476 | 0.742 | 0.783 | 0.731 | 0.926 | 0.732 | 5.8 |
| JC | 0.299 | 0.764 | 0.811 | 0.708 | 0.945 | 0.705 | 4.6 |
| AA | 0.528 | **0.770** | 0.790 | 0.760 | 0.937 | 0.757 | 3.8 |
| RA | 0.535 | 0.761 | 0.789 | **0.776** | **0.954** | 0.763 | **3.4** |
| PA | 0.542 | 0.571 | 0.261 | 0.608 | 0.669 | 0.530 | 7.6 |
| GCN | 0.764 | 0.707 | 0.834 | 0.740 | 0.896 | **0.788** | 4.6 |
| GraphSAGE | **0.819** | 0.439 | 0.636 | 0.554 | 0.917 | 0.673 | 6.8 |
| SEAL | 0.792 | 0.495 | **0.913** | 0.706 | 0.941 | 0.769 | 4.2 |
| **Witness–Judge** | 0.729 | 0.578 | 0.841 | 0.740 | 0.918 | 0.761 | 4.2 |

**Average precision**

| Method | Karate | Dolphins | Football | Polbooks | Jazz | Mean |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CN | 0.529 | 0.729 | 0.803 | 0.707 | 0.919 | 0.737 |
| JC | 0.406 | **0.803** | 0.852 | 0.706 | 0.948 | 0.743 |
| AA | 0.584 | 0.791 | 0.821 | 0.754 | 0.936 | 0.777 |
| RA | 0.591 | 0.776 | 0.820 | **0.764** | **0.955** | 0.781 |
| PA | 0.600 | 0.547 | 0.380 | 0.632 | 0.653 | 0.562 |
| GCN | 0.762 | 0.754 | 0.865 | 0.742 | 0.888 | **0.802** |
| GraphSAGE | **0.840** | 0.445 | 0.595 | 0.576 | 0.908 | 0.673 |
| SEAL | 0.833 | 0.496 | **0.919** | 0.701 | 0.944 | 0.779 |
| **Witness–Judge** | 0.768 | 0.535 | 0.845 | 0.719 | 0.912 | 0.756 |

**F1 score**

| Method | Karate | Dolphins | Football | Polbooks | Jazz | Mean | Avg. rank |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| CN | 0.581 | 0.691 | 0.673 | **0.718** | 0.718 | 0.676 | 4.8 |
| JC | 0.000 | **0.711** | 0.785 | 0.582 | 0.864 | 0.588 | 4.6 |
| AA | 0.444 | 0.615 | 0.722 | 0.699 | 0.838 | 0.664 | 5.4 |
| RA | 0.444 | 0.556 | 0.722 | 0.708 | **0.883** | 0.662 | 4.4 |
| PA | 0.667 | 0.648 | 0.667 | 0.667 | 0.667 | 0.663 | 6.0 |
| GCN | 0.700 | 0.387 | 0.732 | 0.623 | 0.804 | 0.649 | 5.8 |
| GraphSAGE | **0.710** | 0.409 | 0.676 | 0.522 | 0.848 | 0.633 | 5.8 |
| SEAL | **0.710** | 0.593 | **0.800** | 0.442 | 0.870 | 0.683 | **3.8** |
| **Witness–Judge** | 0.500 | 0.640 | 0.786 | 0.703 | 0.853 | **0.696** | **3.8** |

**Balanced accuracy**

| Method | Karate | Dolphins | Football | Polbooks | Jazz | Mean |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CN | 0.458 | 0.646 | 0.598 | 0.636 | 0.611 | 0.590 |
| JC | 0.500 | **0.729** | 0.810 | 0.652 | 0.853 | 0.709 |
| AA | 0.583 | 0.688 | 0.745 | 0.674 | 0.814 | 0.701 |
| RA | 0.583 | 0.667 | 0.745 | **0.712** | **0.875** | 0.716 |
| PA | 0.500 | 0.479 | 0.500 | 0.500 | 0.502 | 0.496 |
| GCN | **0.750** | 0.604 | 0.761 | 0.697 | 0.813 | **0.725** |
| GraphSAGE | 0.625 | 0.458 | 0.614 | 0.515 | 0.847 | 0.612 |
| SEAL | 0.625 | 0.542 | **0.821** | 0.598 | 0.865 | 0.690 |
| **Witness–Judge** | 0.583 | 0.625 | 0.799 | 0.667 | 0.848 | 0.704 |

**What the comparison says**

- No method wins everywhere. RA is best on Polbooks and Jazz, SEAL on Football, and GraphSAGE on Karate.
- GCN has the highest mean AUC (0.788). Ours is 0.761, about 0.03 lower.
- Ours has the **best mean F1** (0.696) and ties SEAL for the **best average F1 rank** (3.8).
- It's never far behind on any single network, and it's the only method whose explanation is guaranteed to be the real evidence.

<details>
<summary><b>Ablations</b></summary>
<br>

| Variant | Mean AUC | Isolation holds? |
|---|:-:|:-:|
| Full model | 0.722 | yes |
| Soft mask | 0.700 | no |
| Labels from full graph | 0.739 | no |
| No sparsity loss | 0.683 | yes |
| No necessity loss | 0.669 | yes |

These AUCs come from a separate ablation run.
</details>

## The demo app

A presentation-style web app that runs the real model in front of you. Nothing is precomputed: it trains, explains and tests live.

**Live:** [<UI-LINK>](<UI-LINK>)

It walks through six steps (use the ← → arrow keys):

| Step | What happens |
|---|---|
| 1 · The problem | Why a score without a faithful reason isn't enough |
| 2 · Architecture | Animated pipeline: subgraph → Witness → hard gate → **barrier** → Judge |
| 3 · Train live | Hide a share of the links, train for 25 epochs, watch the curve and metrics |
| 4 · Ask the model | Pick any two nodes and get the prediction, the evidence edges and plain-language reasons |
| 5 · Proof | **Scramble** the discarded edges: the answer doesn't move. Then audit 100 hidden links |
| 6 · Compare | Against classic heuristics on the same split, and against our mentor's benchmark (XGB, LR, RF, LDA, NN, VQC) on balanced accuracy at 10 / 20 / 30 % hidden links |

Things worth trying:

- **A hidden real link** and **A tricky non-link**: a non-link that shares a neighbour, so it looks like a link.
- **Upload a network:** any edge list (`u v` per line), `.gml` or `.net`.
- **Ablation: no Witness:** train without the Witness and see that there's no evidence left to show.

### Run the demo

```bash
cd app
pip install -r requirements.txt
python server.py
```

It opens at **http://localhost:8765**. On Windows you can double-click `run_demo.bat` instead.

Football and Polbooks take a few minutes to train on a laptop, so start them before you present:

```bash
python server.py --warm karate,football
```

To use the app without internet, put `football.gml`, `dolphins.gml`, `polbooks.gml` and `jazz.net` in `app/data/`. Karate and the synthetic graph are built in. Full presenter notes are in [`app/README.md`](app/README.md).

## Run the notebook

**In Colab:** [open the notebook](https://colab.research.google.com/github/<USERNAME>/witness-judge-link-prediction/blob/main/notebooks/XAI_Witness_Judge_Link_Prediction.ipynb), then *Runtime → Run all*.

**Locally:**

```bash
git clone https://github.com/<USERNAME>/witness-judge-link-prediction.git
cd witness-judge-link-prediction
pip install -r requirements.txt
jupyter notebook notebooks/XAI_Witness_Judge_Link_Prediction.ipynb
```

The full run takes about 1.5 hours on a CPU. You don't have to run it to see the results: the notebook is saved with all its outputs, and the raw tables are in [`results/`](results).

## The networks

| Network | What a link means | Nodes | Edges |
|---|---|:-:|:-:|
| Karate | two club members met outside the club | 34 | 78 |
| Dolphins | two dolphins were often seen together | 62 | 159 |
| Football | two college teams played each other | 115 | 613 |
| Polbooks | two political books were bought together | 105 | 441 |
| Jazz | two musicians played in the same band | 198 | 2,742 |

Sources are listed in [`data/README.md`](data/README.md).

## Repo structure

```text
witness-judge-link-prediction/
├── app/
├── notebooks/
├── data/
├── results/
├── docs/
├── assets/
├── README.md
├── requirements.txt
└── LICENSE
```

## Things that didn't go perfectly

- **Small graphs are noisy.** Karate has only 24 test pairs, so one wrong answer moves accuracy by four points.
- **The Witness isn't always consistent.** Retrained with a new seed, it picks partly different edges (Jaccard 0.43, though well above chance).
- **Necessity is weak.** Removing the chosen evidence hurts the prediction only a little more than removing random edges. When the demo sees this, it says so instead of hiding it. We think path-aware selection would help, and it's the first thing we'd try next.

## Team

| | Roll no. |
|---|---|
| Arpit Agarwal | 102303347 |
| Aditya Paliwal | 102303841 |
| Adamya Goyal | 102483091 |
| Arun Mahajan | 102303346 |
| Aahana Gul Raparia | 102495003 |

Mentored by **Dr. Sumit Kumar**, CSED, TIET Patiala. Thank you for the guidance throughout.

## Citing

```bibtex
@misc{witnessjudge2026,
  title  = {Link Prediction in Real-World Social Networks:
            A Witness--Judge GNN with Faithful Explanations},
  author = {Agarwal, Arpit and Paliwal, Aditya and Goyal, Adamya and
            Mahajan, Arun and Raparia, Aahana Gul},
  year   = {2026},
  note   = {Capstone Project CPG 139, Thapar Institute of Engineering and Technology}
}
```

Built on ideas from GNNExplainer (Ying et al., 2019), SEAL (Zhang & Chen, 2018) and Gumbel-Softmax (Jang et al., 2017).

MIT licensed. See [LICENSE](LICENSE).
