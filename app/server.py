#!/usr/bin/env python3
"""
Witness–Judge demo server  (Capstone CPG-139, TIET Patiala)
===========================================================
Serves the presentation front end in ./web and runs the real model from
witness_judge_lp.py. Uses only the Python standard library on top of the
model's own dependencies (torch, numpy, networkx, scikit-learn).

    python server.py                      # open http://localhost:8765
    python server.py --warm karate        # train Karate before the demo starts
    python server.py --port 9000

Runs stay in memory while the server is running, so refreshing the page loses nothing.
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from contextlib import redirect_stdout
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import networkx as nx
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

import witness_judge_lp as wj

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
DATA_DIR = os.path.join(HERE, "data")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Polbooks is in the mentor's table; register it with the loader without editing the model file.
wj.URLS.setdefault("polbooks", ["https://websites.umich.edu/~mejn/netdata/polbooks.zip",
                                "http://www-personal.umich.edu/~mejn/netdata/polbooks.zip"])
wj.LOCAL_NAMES.setdefault("polbooks", ["polbooks.gml", "polbooks.edges", "polbooks.txt"])

DATASETS = {
    "karate":    dict(label="Karate club", table="KARATE",
                      about="Friendships between 34 members of a university karate club."),
    "football":  dict(label="College football", table="FOOTBALL",
                      about="Games between US college football teams in one season."),
    "dolphins":  dict(label="Dolphins", table="DOLPHIN",
                      about="Frequent associations among 62 bottlenose dolphins."),
    "polbooks":  dict(label="Political books", table="POLBOOKS",
                      about="Books on US politics often bought together."),
    "jazz":      dict(label="Jazz musicians", table="JAZZ",
                      about="Jazz bands that shared musicians."),
    "synthetic": dict(label="Synthetic communities", table="SYNTHETIC",
                      about="Planted-community graph, generated locally."),
}

STATE = dict(graphs={}, layouts={}, runs={}, jobs={}, custom=None)
TRAIN_LOCK = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    return o


def get_graph(name):
    if name == "custom":
        if STATE["custom"] is None:
            raise FileNotFoundError("No custom graph uploaded yet.")
        return STATE["custom"]
    if name not in STATE["graphs"]:
        STATE["graphs"][name] = wj.load_graph(name, DATA_DIR)
    return STATE["graphs"][name]


def node_groups(G):
    for attr in ("club", "value", "community", "group"):
        vals = nx.get_node_attributes(G, attr)
        if len(vals) == G.number_of_nodes():
            return attr, {n: str(v) for n, v in vals.items()}
    return None, {}


def normalise(pos):
    xy = np.array(list(pos.values()), float)
    lo, hi = xy.min(0), xy.max(0)
    span = np.where(hi - lo < 1e-9, 1, hi - lo)
    return {n: [float((p[0] - lo[0]) / span[0]), float((p[1] - lo[1]) / span[1])] for n, p in pos.items()}


def graph_payload(name):
    G = get_graph(name)
    if name not in STATE["layouts"]:
        k = 1.6 / np.sqrt(max(G.number_of_nodes(), 1))
        STATE["layouts"][name] = normalise(nx.spring_layout(G, seed=7, k=k, iterations=120))
    pos = STATE["layouts"][name]
    attr, groups = node_groups(G)
    cats = sorted(set(groups.values()))
    return dict(name=name, label=DATASETS.get(name, {}).get("label", "Uploaded graph"),
                n=G.number_of_nodes(), m=G.number_of_edges(),
                density=nx.density(G), avg_degree=2 * G.number_of_edges() / max(G.number_of_nodes(), 1),
                group_attr=attr, groups=cats,
                nodes=[dict(id=int(n), x=pos[n][0], y=pos[n][1], deg=G.degree(n),
                            g=cats.index(groups[n]) if groups else -1) for n in G.nodes()],
                edges=[[int(a), int(b)] for a, b in G.edges()])


def neg_sets(split, strat, which):
    pos = split.val_pos if which == "val" else split.test_pos
    negs = split.val_neg if which == "val" else split.test_neg
    if strat != "mixed":
        return pos, negs[strat]
    h = len(pos) // 2
    return pos, np.concatenate([negs["random"][:h], negs["hard"][h:len(pos)]])


def score_metrics(yv, pv, yt, pt):
    """Threshold tuned on VALIDATION only, applied once to TEST."""
    thr = wj.best_threshold(yv, pv)
    pred = (pt >= thr).astype(int)
    fpr, tpr, _ = roc_curve(yt, pt)
    if len(fpr) > 120:
        idx = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
        fpr, tpr = fpr[idx], tpr[idx]
    return dict(thr=thr, acc=accuracy_score(yt, pred), bal_acc=balanced_accuracy_score(yt, pred),
                precision=precision_score(yt, pred, zero_division=0), recall=recall_score(yt, pred, zero_division=0),
                f1=f1_score(yt, pred, zero_division=0), auc=roc_auc_score(yt, pt), ap=average_precision_score(yt, pt),
                tp=int(((yt == 1) & (pred == 1)).sum()), fn=int(((yt == 1) & (pred == 0)).sum()),
                fp=int(((yt == 0) & (pred == 1)).sum()), tn=int(((yt == 0) & (pred == 0)).sum()),
                roc=dict(fpr=fpr, tpr=tpr))


def model_metrics(model, sb, split, strat):
    vp, vn = neg_sets(split, strat, "val")
    yv, pv = wj.eval_set(model, sb, vp, vn, DEVICE)
    tp, tn = neg_sets(split, strat, "test")
    yt, pt = wj.eval_set(model, sb, tp, tn, DEVICE)
    return score_metrics(yv, pv, yt, pt)


def heuristic_metrics(split):
    """Classic link-prediction scores under the identical split, negatives and threshold rule."""
    A = split.A_train.astype(np.float64)
    deg = A.sum(1)
    w_aa = np.where(deg > 1, 1 / np.log(np.maximum(deg, 2)), 0)
    w_ra = np.where(deg > 0, 1 / np.maximum(deg, 1), 0)
    CN = A @ A
    S = {"Common Neighbours": CN, "Adamic–Adar": (A * w_aa) @ A, "Resource Allocation": (A * w_ra) @ A,
         "Jaccard": CN / np.maximum(deg[:, None] + deg[None, :] - CN, 1), "Preferential Attachment": np.outer(deg, deg)}
    out = {}
    for name, M in S.items():
        out[name] = {}
        for strat in ("random", "hard", "mixed"):
            vp, vn = neg_sets(split, strat, "val")
            tp, tn = neg_sets(split, strat, "test")
            f = lambda P: M[P[:, 0], P[:, 1]]
            yv = np.r_[np.ones(len(vp)), np.zeros(len(vn))].astype(int)
            yt = np.r_[np.ones(len(tp)), np.zeros(len(tn))].astype(int)
            m = score_metrics(yv, np.r_[f(vp), f(vn)], yt, np.r_[f(tp), f(tn)])
            m.pop("roc")
            out[name][strat] = m
    return out


def run_summary(r):
    a = r["args"]
    return dict(id=r["id"], dataset=r["dataset"], label=DATASETS.get(r["dataset"], {}).get("label", "Uploaded graph"),
                table=DATASETS.get(r["dataset"], {}).get("table", "CUSTOM"),
                ratio=r["ratio"], val=r["val"], seed=r["seed"], epochs=a.epochs, budget=a.budget,
                no_selector=bool(a.no_selector), best_ep=r["best_ep"], seconds=r["seconds"], iso=r["iso"],
                n_nodes=r["G"].number_of_nodes(), n_edges=r["G"].number_of_edges(),
                n_train=len(r["split"].train_pos), n_test=len(r["split"].test_pos), n_valpos=len(r["split"].val_pos),
                metrics=r["metrics"], hist=r["hist"], created=r["created"],
                samples=dict(test_link=r["split"].test_pos[:150], hard=r["split"].test_neg["hard"][:150],
                             random=r["split"].test_neg["random"][:150]))


# ─────────────────────────────────────────────────────────────────────────────
# Training (background job with live epochs)
# ─────────────────────────────────────────────────────────────────────────────
EP_RE = re.compile(r"ep (\d+)/(\d+)\s+loss ([\d.na]+)\s+tau ([\d.]+)\s+keep ([\d.]+)\s+"
                   r"val AUC rand ([\d.na]+) hard ([\d.na]+)")


class LiveLog(io.TextIOBase):
    def __init__(self, on_line):
        self.on_line, self.buf = on_line, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.on_line(line)
        return len(s)


def build_args(cfg):
    a = wj.get_args([])
    ratio, val = float(cfg.get("ratio", 0.2)), float(cfg.get("val", 0.1))
    a.split = [round(1 - ratio - val, 4), ratio, val]
    a.epochs = int(cfg.get("epochs", 25))
    a.budget = int(cfg.get("budget", 10))
    a.hops = int(cfg.get("hops", 2))
    a.max_nodes = int(cfg.get("max_nodes", 64))
    a.hidden = int(cfg.get("hidden", 64))
    a.layers = int(cfg.get("layers", 3))
    a.lam_sparsity = float(cfg.get("lam_sparsity", 0.05))
    a.lam_necessity = float(cfg.get("lam_necessity", 0.5))
    a.lam_stability = float(cfg.get("lam_stability", 0.0))
    a.hard_neg_frac = float(cfg.get("hard_neg", 0.25))
    a.node_emb = bool(cfg.get("node_emb", False))
    a.no_selector = bool(cfg.get("no_selector", False))
    a.device, a.quiet = DEVICE, False
    return a


def train(cfg, job):
    ds = cfg["dataset"]
    G = get_graph(ds)
    a = build_args(cfg)
    seed = int(cfg.get("seed", 42))
    split = wj.LinkSplit(G, tuple(a.split), seed)
    job["rows"] = []

    def on_line(line):
        m = EP_RE.search(line)
        if m:
            f = lambda x: None if x == "nan" else float(x)
            job["rows"].append(dict(epoch=int(m.group(1)), loss=f(m.group(3)), tau=f(m.group(4)),
                                    keep=f(m.group(5)), auc_rand=f(m.group(6)), auc_hard=f(m.group(7))))
            job["epoch"], job["epochs"] = int(m.group(1)), int(m.group(2))

    t0 = time.time()
    with redirect_stdout(LiveLog(on_line)):
        model, sb, hist, best_ep = wj.train_one(split, a, seed, verbose=True)
    job["phase"] = "evaluating"
    metrics = {s: model_metrics(model, sb, split, s) for s in ("random", "hard", "mixed")}
    iso = wj.isolation_test(model, sb, split.test_pos[:32], DEVICE) if not a.no_selector else None
    rid = uuid.uuid4().hex[:8]
    run = dict(id=rid, dataset=ds, ratio=float(cfg.get("ratio", 0.2)), val=float(cfg.get("val", 0.1)), seed=seed,
               args=a, G=G, split=split, model=model, sb=sb, best_ep=best_ep, seconds=time.time() - t0, iso=iso,
               metrics=metrics, hist=[dict(epoch=h["ep"], loss=h["loss"], tau=h["tau"], keep=h["keep"],
                                           auc_rand=h["val_auc_rand"], auc_hard=h["val_auc_hard"]) for h in hist],
               created=time.time(), faith=None, baselines=None)
    run["pairsets"] = dict(train={tuple(sorted(map(int, e))) for e in split.train_pos},
                           test={tuple(sorted(map(int, e))) for e in split.test_pos},
                           val={tuple(sorted(map(int, e))) for e in split.val_pos})
    STATE["runs"][rid] = run
    return rid


def start_job(kind, cfgs):
    jid = uuid.uuid4().hex[:8]
    job = dict(id=jid, kind=kind, status="queued", rows=[], epoch=0, epochs=int(cfgs[0].get("epochs", 25)),
               cell=0, cells=len(cfgs), run_ids=[], error=None, phase="training", started=time.time(),
               current=cfgs[0].get("dataset"))
    STATE["jobs"][jid] = job

    def work():
        with TRAIN_LOCK:
            job["status"] = "running"
            try:
                for i, cfg in enumerate(cfgs):
                    job.update(cell=i, current=cfg["dataset"], phase="training", rows=[], epoch=0)
                    try:
                        job["run_ids"].append(train(cfg, job))
                    except Exception as e:                       # one bad cell must not kill a batch
                        if len(cfgs) == 1:
                            raise
                        job.setdefault("warnings", []).append(f"{cfg['dataset']} @ {cfg.get('ratio')}: {e}")
                job["status"] = "done"
            except Exception as e:
                traceback.print_exc()
                job["status"], job["error"] = "error", str(e)
    threading.Thread(target=work, daemon=True).start()
    return jid


# ─────────────────────────────────────────────────────────────────────────────
# Explanation of one pair (the live demo)
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def explain(run, u, v, draws=20):
    model, sb = run["model"], run["sb"]
    if run["args"].no_selector:
        raise ValueError("This run is the no-Witness ablation; it has no evidence to show.")
    model.eval()
    adj, mask, ids = sb.batch([(u, v)], DEVICE)
    nodes, _ = sb.one(u, v)
    nodes = [int(x) for x in nodes]
    adj_s, _, _, logit = model.select(adj, mask, 0.1, False, ids)
    sig = lambda a_: torch.sigmoid(model.predictor(a_, mask, ids)).item()
    tri = torch.triu(torch.ones_like(adj[0]), 1).bool()
    all_e, kept = (adj[0] > 0) & tri, (adj_s[0] > 0) & tri
    p_s, p_full = sig(adj_s), sig(adj)
    comp = adj.clone(); comp[0][kept | kept.T] = 0
    p_del = sig(comp)
    rng = np.random.RandomState(0)
    idx = torch.nonzero(all_e)
    n_k = int(kept.sum())
    rand = []
    for _ in range(draws):
        r = adj.clone()
        if n_k and len(idx):
            sel = idx[torch.from_numpy(rng.choice(len(idx), min(n_k, len(idx)), replace=False)).to(adj.device)]
            r[0, sel[:, 0], sel[:, 1]] = 0; r[0, sel[:, 1], sel[:, 0]] = 0
        rand.append(sig(r))

    edges = []
    for a_, b_ in torch.nonzero(all_e).tolist():
        edges.append(dict(a=nodes[a_], b=nodes[b_], kept=bool(kept[a_, b_]),
                          score=float(logit[0, a_, b_]) if logit is not None else None))

    # layout: u on the left, v on the right
    H = nx.Graph(); H.add_nodes_from(nodes); H.add_edges_from((e["a"], e["b"]) for e in edges)
    init = {n: (np.random.RandomState(n).rand() * 1.4 - 0.7, np.random.RandomState(n + 7).rand() * 2 - 1) for n in nodes}
    init[u], init[v] = (-1.0, 0.0), (1.0, 0.0)
    pos = nx.spring_layout(H, pos=init, fixed=[u, v], seed=3, k=1.2 / np.sqrt(max(len(nodes), 1)), iterations=200)
    pos = normalise(pos)

    # facts used for the plain-language explanation
    Ge = nx.Graph(); Ge.add_nodes_from([u, v]); Ge.add_edges_from((e["a"], e["b"]) for e in edges if e["kept"])
    cn_ev = sorted(set(Ge[u]) & set(Ge[v]))
    cn_all = sorted(set(H[u]) & set(H[v]))
    path = nx.shortest_path(Ge, u, v) if nx.has_path(Ge, u, v) else None
    deg_u_ev, deg_v_ev = Ge.degree(u), Ge.degree(v)
    top = sorted([e for e in edges if e["kept"]], key=lambda e: -(e["score"] or 0))[:5]

    key = tuple(sorted((u, v)))
    ps = run["pairsets"]
    category = ("hidden test link" if key in ps["test"] else "training link" if key in ps["train"]
                else "validation link" if key in ps["val"] else "not a link")
    thr = run["metrics"]["random"]["thr"]
    return dict(u=u, v=v, truth=bool(run["G"].has_edge(u, v)), category=category, threshold=thr,
                decision=bool(p_s >= thr), p_evidence=p_s, p_full=p_full, p_deleted=p_del,
                p_random=float(np.mean(rand)), p_random_all=rand, n_kept=n_k, n_local=int(all_e.sum()),
                n_nodes=len(nodes), hops=run["args"].hops, budget=run["args"].budget,
                nodes=[dict(id=n, x=pos[n][0], y=pos[n][1]) for n in nodes], edges=edges,
                facts=dict(cn_evidence=cn_ev, cn_local=cn_all, path=path, deg_u_ev=deg_u_ev, deg_v_ev=deg_v_ev,
                           deg_u_local=H.degree(u), deg_v_local=H.degree(v), top=top))


@torch.no_grad()
def isolation_trials(run, u, v, trials=6):
    """Scramble every edge the Witness DISCARDED and re-ask the Judge."""
    model, sb = run["model"], run["sb"]
    model.eval()
    adj, mask, ids = sb.batch([(u, v)], DEVICE)
    nodes, _ = sb.one(u, v)
    nodes = [int(x) for x in nodes]
    adj_s, _, _, _ = model.select(adj, mask, 0.1, False, ids)
    sig = lambda a_: torch.sigmoid(model.predictor(a_, mask, ids)).item()
    p0 = sig(adj_s)
    dropped = (adj > 0) & ~(adj_s > 0)
    n_dropped = int(torch.triu(dropped[0].float(), 1).sum())
    out = []
    gen = torch.Generator(device="cpu").manual_seed(int(time.time()) % 100000)
    for _ in range(trials):
        junk = (torch.rand(adj.shape, generator=gen) < 0.5).float().to(adj.device)
        junk = torch.triu(junk, 1); junk = junk + junk.transpose(1, 2)
        pert = torch.where(dropped, junk, adj)
        changed = int(torch.triu(((pert != adj) & dropped)[0].float(), 1).sum())
        p1 = sig(pert * (adj_s > 0).float())                      # the Judge only receives raw * frozen mask
        # what a model WITHOUT the barrier would see: the scrambled graph itself
        p_open = sig(pert)
        out.append(dict(p_before=p0, p_after=p1, change=abs(p1 - p0), flipped=changed, p_no_barrier=p_open))
    return dict(p=p0, n_dropped=n_dropped, trials=out, max_change=max(t["change"] for t in out))


# ─────────────────────────────────────────────────────────────────────────────
# HTTP
# ─────────────────────────────────────────────────────────────────────────────
def read_mentor():
    path = os.path.join(HERE, "mentor_table.csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return [dict(Dataset=r["Dataset"], Ratio=round(float(r["Ratio"]), 2), Metric=r["Metric"],
                     Algorithm=r["Algorithm"], Value=float(r["Value"])) for r in csv.DictReader(f)]


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=WEB, **kw)

    def log_message(self, fmt, *args):
        if args and "/api/job" in str(args[0]):
            return
        sys.stderr.write("  " + (fmt % args) + "\n")

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, obj, code=200):
        body = json.dumps(to_py(obj)).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def query(self):
        from urllib.parse import parse_qs, urlparse
        return {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}

    def route(self):
        from urllib.parse import urlparse
        return urlparse(self.path).path

    def do_GET(self):
        p = self.route()
        if not p.startswith("/api/"):
            return super().do_GET()
        try:
            q = self.query()
            if p == "/api/info":
                return self.send_json(dict(device=DEVICE, torch=torch.__version__,
                                           datasets=[dict(key=k, **v) for k, v in DATASETS.items()],
                                           custom=STATE["custom"] is not None))
            if p == "/api/graph":
                return self.send_json(graph_payload(q.get("name", "karate")))
            if p == "/api/runs":
                runs = sorted(STATE["runs"].values(), key=lambda r: r["created"])
                return self.send_json([run_summary(r) for r in runs])
            if p == "/api/job":
                j = STATE["jobs"].get(q.get("id"))
                if not j:
                    return self.send_json(dict(error="unknown job"), 404)
                return self.send_json(dict(j, elapsed=time.time() - j["started"]))
            if p == "/api/mentor":
                return self.send_json(read_mentor())
            return self.send_json(dict(error="not found"), 404)
        except Exception as e:
            traceback.print_exc()
            return self.send_json(dict(error=str(e)), 500)

    def do_POST(self):
        p = self.route()
        try:
            b = self.body()
            if p == "/api/train":
                return self.send_json(dict(job=start_job("train", [b])))
            if p == "/api/batch":
                base, cells = b.get("config", {}), b.get("cells", [])
                cfgs = [dict(base, dataset=c["dataset"], ratio=c["ratio"]) for c in cells]
                if not cfgs:
                    return self.send_json(dict(error="nothing to run"), 400)
                return self.send_json(dict(job=start_job("batch", cfgs)))
            if p == "/api/upload":
                G = wj._parse_bytes(b.get("name", "graph.edges"), b.get("text", "").encode())
                G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
                G = nx.convert_node_labels_to_integers(G, ordering="sorted") if all(
                    isinstance(x, int) for x in G.nodes) else nx.convert_node_labels_to_integers(G)
                if G.number_of_edges() < 10:
                    return self.send_json(dict(error="The graph needs at least 10 edges."), 400)
                STATE["custom"] = G
                STATE["layouts"].pop("custom", None)
                return self.send_json(dict(ok=True, n=G.number_of_nodes(), m=G.number_of_edges()))
            run = STATE["runs"].get(b.get("run"))
            if run is None:
                return self.send_json(dict(error="Train a model first."), 400)
            if p == "/api/explain":
                u, v = int(b["u"]), int(b["v"])
                n = run["G"].number_of_nodes()
                if not (0 <= u < n and 0 <= v < n) or u == v:
                    return self.send_json(dict(error=f"Pick two different nodes between 0 and {n - 1}."), 400)
                return self.send_json(explain(run, u, v))
            if p == "/api/isolation":
                return self.send_json(isolation_trials(run, int(b["u"]), int(b["v"])))
            if p == "/api/faithfulness":
                if run["args"].no_selector:
                    return self.send_json(dict(error="No Witness in this run."), 400)
                t0 = time.time()
                f = wj.faithfulness(run["model"], run["sb"], run["split"], DEVICE,
                                    n_pairs=int(b.get("n_pairs", 100)), draws=int(b.get("draws", 5)), seed=run["seed"])
                f["seconds"] = time.time() - t0
                f["n_pairs"] = min(int(b.get("n_pairs", 100)), len(run["split"].test_pos))
                run["faith"] = f
                return self.send_json(f)
            if p == "/api/baselines":
                if run.get("baselines") is None:
                    run["baselines"] = heuristic_metrics(run["split"])
                ours = {s: {k: v for k, v in m.items() if k != "roc"} for s, m in run["metrics"].items()}
                return self.send_json(dict(ours=ours, heuristics=run["baselines"]))
            return self.send_json(dict(error="not found"), 404)
        except Exception as e:
            traceback.print_exc()
            return self.send_json(dict(error=str(e)), 500)


def main():
    ap = argparse.ArgumentParser(description="Witness–Judge demo server")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--warm", default="", help="comma-separated datasets to train before the demo, e.g. karate,football")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"\n  Witness–Judge demo running on {url}   (device: {DEVICE})\n  Press Ctrl+C to stop.\n")
    for ds in [d.strip() for d in args.warm.split(",") if d.strip()]:
        print(f"  warming up: training on {ds} …")
        start_job("train", [dict(dataset=ds)])
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped")


if __name__ == "__main__":
    main()
