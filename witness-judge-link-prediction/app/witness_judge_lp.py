#!/usr/bin/env python3
"""
Witness-Judge (Selector-Predictor) link prediction with a hard Gumbel gate
==========================================================================
Capstone CPG-139  |  "Link Prediction in Real-World Social Networks"

Implements the architecture from the mid-semester report (Sec. 3.2 / 4.1):

    Input graph G + pair (u,v)
        -> k-hop enclosing subgraph G(u,v) with distance labels      (Step 1)
        -> SELECTOR / "Witness": GNN edge scorer s(e)                (Step 2)
        -> HARD Gumbel gate, straight-through, tau annealed, budget K (Step 3)
        ============  ISOLATION BARRIER  (only the masked subgraph Gs crosses) ===
        -> PREDICTOR / "Judge": recomputes labels + node representations
           on Gs ONLY and outputs p(u,v)                              (Step 4)

    Loss  L = L_pred + l_s L_sparsity + l_n L_necessity + l_st L_stability
    Metrics: Accuracy / AUC / AP / F1 (+ sufficiency, necessity, random
             same-size control, sparsity, stability, reliability label).

Protocol (leakage resistant)
----------------------------
* Edge split  TRAIN 50% / TEST 30% / VAL 20%  (change with --split)
* Message-passing graph = TRAIN edges only (val/test edges never seen)
* The target link itself is removed from its own enclosing subgraph
* Negatives: uniform random AND hard two-hop (shared-neighbour) non-edges,
  disjoint across splits and never a true edge of the full graph
* Decision threshold is tuned on VALIDATION only; model selection is done on
  validation only; TEST is touched once at the end.
* 25 epochs by default.

Only needs: torch, numpy, networkx, scikit-learn.   (PyTorch Geometric NOT needed)

Usage
-----
    python witness_judge_lp.py --dataset karate                        # built in, no download
    python witness_judge_lp.py --dataset dolphins football jazz --seeds 5 --baselines --faithfulness
    python witness_judge_lp.py --dataset all --seeds 5 --val_at_test   # OGB-style: val edges visible at test time
    # offline? put the files in ./data :  dolphins.gml  football.gml  jazz.net | jazz.edges

Useful switches
    --hard_neg_frac 0      train on random negatives only (highest random-negative accuracy)
    --budget K             hard cap of K retained edges per candidate pair
    --lam_necessity 0      faster; drops the necessity term
    --no_selector          ablation: Predictor sees the whole subgraph
    --node_emb             learned node-ID embeddings (transductive; helps small community graphs)
    --max_nodes 100        larger enclosing subgraphs (use for dense graphs such as jazz)
"""
import argparse, io, json, os, random, sys, time, zipfile, urllib.request
from collections import defaultdict

import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


# ════════════════════════════════════════════════════════════════════════════
# 0.  Config
# ════════════════════════════════════════════════════════════════════════════
def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", nargs="+", default=["karate"],
                   help="karate dolphins football jazz synthetic all")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--split", nargs=3, type=float, default=[0.5, 0.3, 0.2],
                   metavar=("TRAIN", "TEST", "VAL"), help="train / test / validation fractions")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--seeds", type=int, default=1, help="number of random seeds / splits")
    p.add_argument("--seed0", type=int, default=0)
    # subgraph
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--max_nodes", type=int, default=64, help="cap on enclosing-subgraph size")
    # model
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    # optimisation
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--select_on", default="random", choices=["random", "hard", "both"],
                   help="validation criterion used to pick the best epoch")
    p.add_argument("--select_from", type=float, default=0.6,
                   help="only epochs after this fraction of training are eligible for best-epoch selection")
    p.add_argument("--hard_neg_frac", type=float, default=0.25,
                   help="fraction of TRAIN negatives that are hard two-hop negatives")
    # gate
    p.add_argument("--tau0", type=float, default=1.0)
    p.add_argument("--tau_min", type=float, default=0.1)
    p.add_argument("--budget", type=int, default=0, help="max retained edges K (0 = no cap)")
    p.add_argument("--lam_sparsity", type=float, default=0.05)
    p.add_argument("--lam_necessity", type=float, default=0.5,
                   help="added only after warm-up epochs; 0 = off")
    p.add_argument("--lam_stability", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=5, help="epochs with L_pred only (soft keep-all start)")
    p.add_argument("--min_keep", type=float, default=0.3,
                   help="floor on the expected retained-edge fraction (anti-collapse, risk R1)")
    p.add_argument("--node_emb", action="store_true",
                   help="learned node-ID embeddings (transductive; typically helps small community graphs)")
    p.add_argument("--val_at_test", action="store_true",
                   help="OGB-style: known VALIDATION edges join the message-passing graph at TEST time "
                        "(test edges are never visible)")
    p.add_argument("--no_selector", action="store_true",
                   help="ablation: Predictor sees the whole subgraph (no Selector)")
    # extras
    p.add_argument("--baselines", action="store_true", help="CN/AA/RA/Jaccard/PA under the same protocol")
    p.add_argument("--faithfulness", action="store_true", help="sufficiency/necessity/sparsity/stability")
    p.add_argument("--out", default="results.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ════════════════════════════════════════════════════════════════════════════
# 1.  Datasets  (karate is built in; others are downloaded or read from ./data)
# ════════════════════════════════════════════════════════════════════════════
URLS = {
    "dolphins": ["https://websites.umich.edu/~mejn/netdata/dolphins.zip",
                 "http://www-personal.umich.edu/~mejn/netdata/dolphins.zip",
                 "https://nrvis.com/download/data/soc/soc-dolphins.zip"],
    "football": ["https://websites.umich.edu/~mejn/netdata/football.zip",
                 "http://www-personal.umich.edu/~mejn/netdata/football.zip"],
    "jazz":     ["https://nrvis.com/download/data/misc/jazz.zip",
                 "http://konect.cc/files/download.tsv.arenas-jazz.tar.bz2"],
}
LOCAL_NAMES = {"dolphins": ["dolphins.gml", "dolphins.edges", "soc-dolphins.mtx", "dolphins.txt"],
               "football": ["football.gml", "football.edges", "football.txt"],
               "jazz": ["jazz.net", "jazz.edges", "jazz.mtx", "jazz.txt", "out.arenas-jazz"]}


def _parse_bytes(name, raw):
    """Parse .gml / .net (Pajek) / edge-list / .mtx bytes into an nx.Graph."""
    low = name.lower()
    text = raw.decode("utf-8", errors="ignore")
    if low.endswith(".gml"):
        try:
            return nx.parse_gml(text)
        except Exception:
            return nx.parse_gml(text, label="id")
    if low.endswith(".net") or low.endswith(".paj"):
        return nx.Graph(nx.parse_pajek(text))
    G = nx.Graph()
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] in "%#" or line.lower().startswith("*"):
            continue
        parts = line.replace(",", " ").split()
        try:
            a, b = int(parts[0]), int(parts[1])
        except Exception:
            continue
        G.add_edge(a, b)
    return G


def _from_archive(raw, url):
    if url.endswith(".zip"):
        z = zipfile.ZipFile(io.BytesIO(raw))
        for n in z.namelist():
            if n.lower().endswith((".gml", ".net", ".edges", ".mtx", ".txt")) and "readme" not in n.lower():
                return _parse_bytes(n, z.read(n))
    if url.endswith(".tar.bz2"):
        import tarfile
        t = tarfile.open(fileobj=io.BytesIO(raw), mode="r:bz2")
        for m in t.getmembers():
            if m.name.split("/")[-1].startswith("out."):
                return _parse_bytes("x.edges", t.extractfile(m).read())
    return _parse_bytes(url, raw)


def synthetic_graph(n=115, k=12, p_in=0.7, p_out=0.02, seed=0):
    """Planted-community graph (the 'synthetic graphs' of the project plan)."""
    rng = np.random.RandomState(seed)
    comm = rng.randint(0, k, n)
    G = nx.Graph(); G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.rand() < (p_in if comm[i] == comm[j] else p_out):
                G.add_edge(i, j)
    return G


def load_graph(name, data_dir="data"):
    name = name.lower()
    if name == "karate":
        G = nx.karate_club_graph()
    elif name == "synthetic":
        G = synthetic_graph()
    else:
        G = None
        for fn in LOCAL_NAMES.get(name, []):
            path = os.path.join(data_dir, fn)
            if os.path.exists(path):
                G = _parse_bytes(fn, open(path, "rb").read()); break
        if G is None:
            os.makedirs(data_dir, exist_ok=True)
            for url in URLS.get(name, []):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    raw = urllib.request.urlopen(req, timeout=30).read()
                    G = _from_archive(raw, url)
                    nx.write_edgelist(G, os.path.join(data_dir, f"{name}.edges"), data=False)
                    break
                except Exception as e:
                    print(f"  [download failed] {url}: {e}")
        if G is None:
            raise FileNotFoundError(
                f"Could not obtain '{name}'. Download it manually and put it in '{data_dir}/' "
                f"as one of {LOCAL_NAMES.get(name)}.")
    G = nx.Graph(G)                                  # undirected, simple
    G.remove_edges_from(nx.selfloop_edges(G))
    G = nx.convert_node_labels_to_integers(G, ordering="sorted") if all(
        isinstance(x, int) for x in G.nodes) else nx.convert_node_labels_to_integers(G)
    return G


# ════════════════════════════════════════════════════════════════════════════
# 2.  Leakage-resistant split + negative sampling
# ════════════════════════════════════════════════════════════════════════════
class LinkSplit:
    """
    train/test/val positive edges; message-passing graph contains TRAIN edges only.
    A spanning forest is forced into TRAIN so no node is left isolated by the split
    (standard practice; the 50/30/20 proportions are preserved).
    """

    def __init__(self, G, ratios=(0.5, 0.3, 0.2), seed=0, keep_connected=True):
        rng = np.random.RandomState(seed)
        self.n = G.number_of_nodes()
        edges = [tuple(sorted(e)) for e in G.edges()]
        m = len(edges)
        n_tr, n_te = int(round(ratios[0] * m)), int(round(ratios[1] * m))
        n_va = m - n_tr - n_te
        forced = set()
        if keep_connected:
            for comp in nx.connected_components(G):
                T = nx.minimum_spanning_tree(G.subgraph(comp), weight=None)
                forced |= {tuple(sorted(e)) for e in T.edges()}
            if len(forced) > n_tr:                       # tiny graph: cannot force everything
                forced = set(list(forced)[:n_tr])
        rest = [e for e in edges if e not in forced]
        rng.shuffle(rest)
        need = n_tr - len(forced)
        tr = list(forced) + rest[:need]
        rest = rest[need:]
        te, va = rest[:n_te], rest[n_te:n_te + n_va]
        self.train_pos, self.test_pos, self.val_pos = map(np.array, (tr, te, va))

        # message-passing adjacency: TRAIN edges only
        A = np.zeros((self.n, self.n), dtype=np.uint8)
        A[self.train_pos[:, 0], self.train_pos[:, 1]] = 1
        A[self.train_pos[:, 1], self.train_pos[:, 0]] = 1
        self.A_train = A
        self.nbrs = [np.nonzero(A[i])[0] for i in range(self.n)]

        # all true edges of the full graph (negatives must never hit these)
        Afull = np.zeros((self.n, self.n), dtype=bool)
        for a, b in edges:
            Afull[a, b] = Afull[b, a] = True
        self.Afull = Afull
        iu = np.triu_indices(self.n, 1)
        nonedge = ~Afull[iu]
        self.non_edges = np.stack([iu[0][nonedge], iu[1][nonedge]], 1)
        cn = (A.astype(np.int32) @ A.astype(np.int32))[self.non_edges[:, 0], self.non_edges[:, 1]]
        self.is_hard = cn > 0                            # two-hop pair sharing a TRAIN neighbour

        # disjoint fixed negative sets for VAL / TEST (random + hard strategy each)
        used = np.zeros(len(self.non_edges), bool)
        self.val_neg = {}
        self.test_neg = {}
        for split, store, npos in (("test", self.test_neg, len(self.test_pos)),
                                   ("val", self.val_neg, len(self.val_pos))):
            for strat in ("hard", "random"):
                pool = np.nonzero(~used & (self.is_hard if strat == "hard" else np.ones_like(used)))[0]
                take = rng.choice(pool, size=min(npos, len(pool)), replace=False)
                if len(take) < npos:                      # not enough hard negatives -> top up randomly
                    extra = np.nonzero(~used)[0]
                    extra = np.setdiff1d(extra, take)
                    take = np.concatenate([take, rng.choice(extra, npos - len(take), replace=False)])
                used[take] = True
                store[strat] = self.non_edges[take]
        self.used_eval_neg = used
        self.rng = rng

    def with_extra_edges(self, extra):
        """Shallow copy whose message-passing graph additionally contains `extra` (known) edges."""
        import copy
        c = copy.copy(self)
        A = self.A_train.copy()
        A[extra[:, 0], extra[:, 1]] = 1
        A[extra[:, 1], extra[:, 0]] = 1
        c.A_train = A
        c.nbrs = [np.nonzero(A[i])[0] for i in range(self.n)]
        return c

    def train_negatives(self, k, hard_frac, rng):
        """Fresh TRAIN negatives each epoch (never touching val/test negatives)."""
        free = ~self.used_eval_neg
        hard_idx = np.nonzero(free & self.is_hard)[0]
        any_idx = np.nonzero(free)[0]
        k_hard = min(int(round(k * hard_frac)), len(hard_idx))
        pick_h = rng.choice(hard_idx, k_hard, replace=False) if k_hard else np.array([], int)
        pool = np.setdiff1d(any_idx, pick_h)
        pick_r = rng.choice(pool, min(k - k_hard, len(pool)), replace=False)
        return self.non_edges[np.concatenate([pick_h, pick_r]).astype(int)]


# ════════════════════════════════════════════════════════════════════════════
# 3.  Step 1 : k-hop enclosing subgraph extraction (batched, padded, dense)
# ════════════════════════════════════════════════════════════════════════════
class SubgraphBuilder:
    def __init__(self, split: LinkSplit, hops=2, max_nodes=64, seed=0):
        self.s, self.hops, self.max_nodes = split, hops, max_nodes
        self.rng = np.random.RandomState(seed)
        self.cache = {}

    def one(self, u, v):
        key = (u, v)
        if key in self.cache:
            return self.cache[key]
        dmin = {u: 0, v: 0}
        frontier = {u, v}
        for h in range(1, self.hops + 1):
            nxt = set()
            for x in frontier:
                nxt.update(self.s.nbrs[x].tolist())
            nxt -= dmin.keys()
            for x in nxt:
                dmin[x] = h
            frontier = nxt
        others = [x for x in dmin if x not in (u, v)]
        if len(others) > self.max_nodes - 2:             # cap: closest first, random tie-break
            noise = self.rng.rand(len(others))
            order = sorted(range(len(others)), key=lambda i: (dmin[others[i]], noise[i]))
            others = [others[i] for i in order[: self.max_nodes - 2]]
        nodes = np.array([u, v] + others)
        adj = self.s.A_train[np.ix_(nodes, nodes)].copy()
        adj[0, 1] = adj[1, 0] = 0                        # remove the target link itself
        out = (nodes, adj)
        if len(self.cache) < 200000:
            self.cache[key] = out
        return out

    def batch(self, pairs, device):
        subs = [self.one(int(a), int(b)) for a, b in pairs]
        N = max(len(s[0]) for s in subs)
        B = len(subs)
        adj = np.zeros((B, N, N), np.float32)
        mask = np.zeros((B, N), bool)
        ids = np.zeros((B, N), np.int64)
        for i, (nodes, a) in enumerate(subs):
            k = len(nodes)
            adj[i, :k, :k] = a
            mask[i, :k] = True
            ids[i, :k] = nodes
        return (torch.from_numpy(adj).to(device), torch.from_numpy(mask).to(device),
                torch.from_numpy(ids).to(device))


# ════════════════════════════════════════════════════════════════════════════
# 4.  Dense graph utilities (all differentiable-free, operate on a batch)
# ════════════════════════════════════════════════════════════════════════════
MAXD = 4                                                 # distance labels 0..4, 5 = unreachable


def bfs_dist(adj, src, block):
    """Shortest-path distance from node `src` with node `block` removed (SEAL labelling)."""
    B, N, _ = adj.shape
    a = adj.clone()
    a[:, block, :] = 0
    a[:, :, block] = 0
    dist = torch.full((B, N), MAXD + 1, dtype=torch.long, device=adj.device)
    visited = torch.zeros(B, N, dtype=torch.bool, device=adj.device)
    visited[:, src] = True
    dist[:, src] = 0
    frontier = visited.float()
    for d in range(1, MAXD + 1):
        nxt = (torch.bmm(a, frontier.unsqueeze(-1)).squeeze(-1) > 0) & ~visited
        dist[nxt] = d
        visited |= nxt
        frontier = nxt.float()
    return dist


def structural_scalars(adj):
    """CN / AA / RA / degrees / sizes of the (masked) subgraph. Pure function of `adj`."""
    deg = adj.sum(-1)                                    # [B,N]
    au, av = adj[:, 0, :], adj[:, 1, :]
    common = au * av
    cn = common.sum(-1)
    aa = (common / torch.log(deg.clamp(min=2.0))).sum(-1)
    ra = (common / deg.clamp(min=1.0)).sum(-1)
    jac = cn / (au.sum(-1) + av.sum(-1) - cn).clamp(min=1.0)
    du, dv = deg[:, 0], deg[:, 1]
    ne = adj.sum((1, 2)) / 2
    a2 = torch.bmm(adj, adj)
    a3 = torch.bmm(a2, adj)
    a4 = torch.bmm(a2, a2)
    p2, p3, p4 = a2[:, 0, 1], a3[:, 0, 1], a4[:, 0, 1]          # walks of length 2,3,4 inside Gs
    katz = 0.05 * p2 + 0.0025 * p3 + 0.000125 * p4
    lhn = cn / (du * dv).clamp(min=1.0)
    feats = torch.stack([torch.log1p(cn), aa, ra, jac, torch.log1p(du), torch.log1p(dv),
                         torch.log1p(du * dv), torch.log1p(ne), torch.log1p(p3), torch.log1p(p4),
                         torch.log1p(katz * 100), lhn], -1)
    return feats


class DenseSAGE(nn.Module):
    def __init__(self, din, dh, p):
        super().__init__()
        self.ws, self.wn = nn.Linear(din, dh), nn.Linear(din, dh)
        self.norm, self.drop = nn.LayerNorm(dh), nn.Dropout(p)

    def forward(self, h, adj, mask):
        deg = adj.sum(-1, keepdim=True).clamp(min=1.0)
        agg = torch.bmm(adj, h) / deg
        out = F.relu(self.norm(self.ws(h) + self.wn(agg)))
        return self.drop(out) * mask.unsqueeze(-1)


class NodeEncoder(nn.Module):
    """Labels (d_u, d_v, role) + degree -> node representation; used by BOTH modules."""

    def __init__(self, hidden, layers, p, n_nodes=0):
        super().__init__()
        self.eu, self.ev = nn.Embedding(MAXD + 2, hidden), nn.Embedding(MAXD + 2, hidden)
        self.er = nn.Embedding(3, hidden)
        self.deg = nn.Linear(1, hidden)
        self.nid = nn.Embedding(n_nodes, hidden) if n_nodes else None
        self.convs = nn.ModuleList([DenseSAGE(hidden, hidden, p) for _ in range(layers)])

    def forward(self, adj, mask, ids=None):
        du, dv = bfs_dist(adj, 0, 1), bfs_dist(adj, 1, 0)
        role = torch.zeros_like(du); role[:, 0] = 1; role[:, 1] = 2
        deg = torch.log1p(adj.sum(-1, keepdim=True))
        h = self.eu(du) + self.ev(dv) + self.er(role) + self.deg(deg)
        if self.nid is not None:
            h = h + self.nid(ids)
        h = h * mask.unsqueeze(-1)
        hs = [h]
        for c in self.convs:
            h = c(h, adj, mask)
            hs.append(h)
        return torch.cat(hs, -1)                          # jumping-knowledge


# ════════════════════════════════════════════════════════════════════════════
# 5.  Step 2 + 3 : Selector ("Witness") and hard Gumbel gate
# ════════════════════════════════════════════════════════════════════════════
class Selector(nn.Module):
    """Scores every local edge. Emits logits only -- NEVER a prediction."""

    def __init__(self, hidden, layers, p, n_nodes=0):
        super().__init__()
        self.enc = NodeEncoder(hidden, layers, p, n_nodes)
        d = hidden * (layers + 1)
        self.proj = nn.Linear(d, hidden)
        self.edge_mlp = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.constant_(self.edge_mlp[-1].bias, 1.0)    # start by keeping (almost) everything
        nn.init.normal_(self.edge_mlp[-1].weight, std=0.01)

    def forward(self, adj, mask, ids=None):
        h = F.relu(self.proj(self.enc(adj, mask, ids)))        # [B,N,H]
        ctx = h[:, 0] * h[:, 1]                           # target-pair context
        ctx2 = h[:, 0] + h[:, 1]
        B, N, H = h.shape
        hi, hj = h.unsqueeze(2), h.unsqueeze(1)           # symmetric in (a,b) by construction
        c1 = ctx[:, None, None, :].expand(B, N, N, H)
        c2 = ctx2[:, None, None, :].expand(B, N, N, H)
        raw = self.edge_mlp(torch.cat([hi + hj, hi * hj, c1, c2], -1)).squeeze(-1)
        return 6.0 * torch.tanh(raw / 6.0)                                           # bounded logits  [B,N,N]


class HardGumbelGate(nn.Module):
    """
    Forward : m(e) in {0,1} exactly (sigmoid((s+g)/tau) thresholded at 0.5, g ~ Logistic)
    Backward: straight-through gradient of the relaxed value.
    Eval    : deterministic  m = 1[s > 0].
    Budget  : at most K retained edges (largest logits win).
    """

    def forward(self, logit, adj, tau, budget=0, stochastic=True):
        B, N, _ = adj.shape
        triu = torch.triu(torch.ones(N, N, device=adj.device), 1).bool()
        elig = adj.bool() & triu                          # decide once per undirected edge
        z = logit / tau
        if stochastic:
            u = torch.rand_like(logit).clamp(1e-6, 1 - 1e-6)
            z = z + (torch.log(u) - torch.log1p(-u))     # Logistic(0,1) noise: P(keep) = sigmoid(logit/tau)
        soft = torch.sigmoid(z)
        hard = (soft > 0.5).float()
        m = hard + soft - soft.detach()                   # straight-through
        m = m * elig.float()
        if budget and budget > 0:
            flat = logit.masked_fill(~elig, -1e9).reshape(B, -1)
            k = min(budget, flat.shape[1])
            kth = flat.topk(k, dim=1).values[:, -1:].reshape(B, 1, 1)
            m = m * (logit >= kth).float()
        m = m + m.transpose(1, 2)                         # symmetrise
        p_keep = torch.sigmoid(logit / tau) * elig.float()  # expected retention (matches the tau-annealed gate)
        return m, p_keep, elig


# ════════════════════════════════════════════════════════════════════════════
# 6.  Step 4 : Predictor ("Judge")  --  accepts ONLY a masked subgraph
# ════════════════════════════════════════════════════════════════════════════
class Predictor(nn.Module):
    """
    forward(adj_s) -> logit.   Its signature has no reference to the unmasked
    neighbourhood. Distance labels, degrees and every representation are
    RECOMPUTED here from the masked adjacency (no information from dropped
    edges can reach the output).
    """

    def __init__(self, hidden, layers, p, n_nodes=0):
        super().__init__()
        self.enc = NodeEncoder(hidden, layers, p, n_nodes)
        d = hidden * (layers + 1)
        self.head = nn.Sequential(
            nn.Linear(3 * d + 12, 2 * hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, adj_s, node_mask, ids=None):
        # drop nodes left isolated by the gate (keep the two targets)
        keep = (adj_s.sum(-1) > 0) & node_mask
        keep[:, 0] = True; keep[:, 1] = True
        keep &= node_mask
        h = self.enc(adj_s, keep, ids)
        hu, hv = h[:, 0], h[:, 1]
        kf = keep.unsqueeze(-1).float()
        mean = (h * kf).sum(1) / kf.sum(1).clamp(min=1)
        z = torch.cat([hu * hv, hu + hv, mean, structural_scalars(adj_s)], -1)
        return self.head(z).squeeze(-1)


class WitnessJudge(nn.Module):
    def __init__(self, hidden=64, layers=3, p=0.1, budget=0, use_selector=True, n_nodes=0):
        super().__init__()
        self.selector = Selector(hidden, layers, p, n_nodes) if use_selector else None
        self.gate = HardGumbelGate()
        self.predictor = Predictor(hidden, layers, p, n_nodes)
        self.budget, self.use_selector = budget, use_selector
        self.gate_active = True                           # False only during the warm-up epochs

    def select(self, adj, mask, tau, stochastic, ids=None):
        if not self.use_selector or not self.gate_active:
            N = adj.shape[1]
            triu = torch.triu(torch.ones(N, N, device=adj.device), 1).bool()
            elig = adj.bool() & triu
            return adj, torch.zeros_like(adj), elig, None
        logit = self.selector(adj, mask, ids)
        m, p_keep, elig = self.gate(logit, adj, tau, self.budget, stochastic)
        return adj * m, p_keep, elig, logit

    def forward(self, adj, mask, ids=None, tau=0.1, stochastic=False):
        adj_s, p_keep, elig, logit = self.select(adj, mask, tau, stochastic, ids)
        # ──────────────  ISOLATION BARRIER: only adj_s (+ node ids) crosses  ──────────────
        out = self.predictor(adj_s, mask, ids)
        return out, dict(adj_s=adj_s, p_keep=p_keep, elig=elig, logit=logit)


# ════════════════════════════════════════════════════════════════════════════
# 7.  Metrics, threshold tuning
# ════════════════════════════════════════════════════════════════════════════
def best_threshold(y, p):
    ths = np.unique(np.concatenate([p, [0.5]]))
    if len(ths) > 400:
        ths = np.quantile(p, np.linspace(0, 1, 400))
    best, bt = -1, 0.5
    for t in ths:
        a = ((p >= t) == y).mean()
        if a > best + 1e-12 or (abs(a - best) < 1e-12 and abs(t - 0.5) < abs(bt - 0.5)):
            best, bt = a, t
    return float(bt)


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return dict(acc=float((pred == y).mean()), auc=float(roc_auc_score(y, p)),
                ap=float(average_precision_score(y, p)), f1=float(f1_score(y, pred)))


@torch.no_grad()
def predict(model, sb, pairs, device, bs=128):
    model.eval()
    out = []
    for i in range(0, len(pairs), bs):
        adj, mask, ids = sb.batch(pairs[i:i + bs], device)
        logit, _ = model(adj, mask, ids, stochastic=False)
        out.append(torch.sigmoid(logit).cpu().numpy())
    return np.concatenate(out)


def eval_set(model, sb, pos, neg, device):
    pairs = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(int)
    return y, predict(model, sb, pairs, device)


# ════════════════════════════════════════════════════════════════════════════
# 8.  Training  (25 epochs, tau annealing, sparsity / necessity / stability)
# ════════════════════════════════════════════════════════════════════════════
def tau_at(ep, E, t0, t1):
    return float(t0 * (t1 / t0) ** (ep / max(E - 1, 1)))          # exponential anneal


def train_one(split, args, seed, verbose=True):
    dev = args.device
    set_seed(seed)
    sb = SubgraphBuilder(split, args.hops, args.max_nodes, seed)
    model = WitnessJudge(args.hidden, args.layers, args.dropout, args.budget,
                         use_selector=not args.no_selector,
                         n_nodes=split.n if args.node_emb else 0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.1)
    rng = np.random.RandomState(seed + 17)
    n_pos = len(split.train_pos)
    best = dict(score=-1, state=None, ep=-1)
    hist = []

    for ep in range(args.epochs):
        model.train()
        tau = tau_at(ep, args.epochs, args.tau0, args.tau_min)
        model.gate_active = (ep >= args.warmup) or args.no_selector      # warm start: Predictor learns on the open graph first
        lam_ramp = 0.0 if ep < args.warmup else min(1.0, (ep - args.warmup + 1) / max(1, args.epochs // 3))
        neg = split.train_negatives(n_pos, args.hard_neg_frac, rng)
        pairs = np.concatenate([split.train_pos, neg])
        # random orientation so the model does not learn (u<v) artefacts
        flip = rng.rand(len(pairs)) < 0.5
        pairs[flip] = pairs[flip][:, ::-1]
        y = np.concatenate([np.ones(n_pos), np.zeros(len(neg))]).astype(np.float32)
        perm = rng.permutation(len(pairs))
        pairs, y = pairs[perm], y[perm]
        tot, nb, keep_frac = 0.0, 0, []
        for i in range(0, len(pairs), args.batch):
            adj, mask, ids = sb.batch(pairs[i:i + args.batch], dev)
            yb = torch.from_numpy(y[i:i + args.batch]).to(dev)
            logit, aux = model(adj, mask, ids, tau=tau, stochastic=True)
            loss = F.binary_cross_entropy_with_logits(logit, yb)
            if model.use_selector and model.gate_active:
                elig = aux["elig"].float()
                ne = elig.sum((1, 2)).clamp(min=1)
                keep_frac.append(((aux["adj_s"] * elig).sum((1, 2)) / ne).mean().item())
                kp = ((aux["p_keep"]).sum((1, 2)) / ne).mean()                # expected retained fraction (tau-matched)
                # L_sparsity: smooth, NON-saturating surrogate of the expected number of retained edges
                l_sp = ((F.softplus(aux["logit"]) * elig).sum((1, 2)) / ne).mean()
                loss = loss + lam_ramp * args.lam_sparsity * l_sp
                loss = loss + 5.0 * F.relu(args.min_keep - kp) ** 2           # anti-collapse floor (risk R1)
                if lam_ramp > 0 and args.lam_necessity > 0:         # deletion of evidence should hurt positives
                    comp = adj * (1 - (aux["adj_s"] > 0).float())
                    p_s = torch.sigmoid(logit)
                    p_c = torch.sigmoid(model.predictor(comp, mask, ids))
                    l_nec = (yb * F.relu(0.25 - (p_s - p_c))).sum() / yb.sum().clamp(min=1)
                    loss = loss + lam_ramp * args.lam_necessity * l_nec
                if lam_ramp > 0 and args.lam_stability > 0:         # two stochastic draws should agree
                    _, aux2 = model(adj, mask, ids, tau=tau, stochastic=True)
                    l_st = F.mse_loss(aux["p_keep"] * aux["elig"], aux2["p_keep"] * aux2["elig"]) \
                        + (aux["adj_s"] - aux2["adj_s"]).abs().mean()
                    loss = loss + lam_ramp * args.lam_stability * l_st
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()

        # ── validation (random + hard negatives) -> model selection on VAL ONLY
        y_r, p_r = eval_set(model, sb, split.val_pos, split.val_neg["random"], dev)
        y_h, p_h = eval_set(model, sb, split.val_pos, split.val_neg["hard"], dev)
        auc_r, auc_h = roc_auc_score(y_r, p_r), roc_auc_score(y_h, p_h)
        acc_r = ((p_r >= best_threshold(y_r, p_r)) == y_r).mean()
        score = {"random": auc_r, "hard": auc_h, "both": 0.5 * (auc_r + auc_h)}[args.select_on]
        hist.append(dict(ep=ep + 1, loss=tot / nb, tau=tau, val_auc_rand=auc_r, val_auc_hard=auc_h,
                         val_acc_rand=float(acc_r), keep=float(np.mean(keep_frac)) if keep_frac else 1.0))
        settled = ep >= int(args.select_from * args.epochs)      # gate settled: tau annealed, mask ~deterministic
        if (model.gate_active or args.no_selector) and settled and score > best["score"]:
            best = dict(score=score, ep=ep + 1, state={k: v.detach().clone() for k, v in model.state_dict().items()})
        if verbose:
            print(f"  ep {ep+1:02d}/{args.epochs}  loss {tot/nb:.4f}  tau {tau:.2f}  "
                  f"keep {hist[-1]['keep']:.2f}  val AUC rand {auc_r:.3f} hard {auc_h:.3f}  val acc(rand) {acc_r:.3f}")
    model.load_state_dict(best["state"])
    return model, sb, hist, best["ep"]


# ════════════════════════════════════════════════════════════════════════════
# 9.  Evaluation: prediction metrics + faithfulness (sufficiency, necessity, ...)
# ════════════════════════════════════════════════════════════════════════════
def evaluate(model, sb, split, dev, sb_test=None):
    sb_test = sb_test or sb                                         # graph visible at TEST time
    res = {}
    for strat in ("random", "hard"):
        yv, pv = eval_set(model, sb, split.val_pos, split.val_neg[strat], dev)
        thr = best_threshold(yv, pv)                                # threshold from VALIDATION only
        yt, pt = eval_set(model, sb_test, split.test_pos, split.test_neg[strat], dev)
        res[strat] = dict(thr=thr, **metrics(yt, pt, thr))
        res[strat]["val_acc"] = float(((pv >= thr) == yv).mean()); res[strat]["val_auc"] = float(roc_auc_score(yv, pv))
    # mixed test set = both negative types, half each (single headline number)
    half = len(split.test_pos) // 2
    neg_mix = np.concatenate([split.test_neg["random"][:half], split.test_neg["hard"][half:len(split.test_pos)]])
    pos_mix = split.test_pos
    yv_mix, pv_mix = eval_set(model, sb, split.val_pos,
                              np.concatenate([split.val_neg["random"][:len(split.val_pos)//2],
                                              split.val_neg["hard"][len(split.val_pos)//2:len(split.val_pos)]]), dev)
    thr = best_threshold(yv_mix, pv_mix)
    yt, pt = eval_set(model, sb_test, pos_mix, neg_mix, dev)
    res["mixed"] = dict(thr=thr, **metrics(yt, pt, thr))
    return res


@torch.no_grad()
def isolation_test(model, sb, pairs, dev, trials=3):
    """
    Perturb every edge the gate DROPPED (flip it on/off at random) and assert the
    Predictor's probability is unchanged. Passes by construction; run as a unit test.
    """
    model.eval()
    adj, mask, ids = sb.batch(pairs, dev)
    adj_s, _, elig, _ = model.select(adj, mask, 0.1, False, ids)
    p0 = torch.sigmoid(model.predictor(adj_s, mask, ids))
    worst = 0.0
    for _ in range(trials):
        dropped = (adj > 0) & ~(adj_s > 0)
        junk = (torch.rand_like(adj) < 0.5).float()
        junk = torch.triu(junk, 1); junk = junk + junk.transpose(1, 2)
        adj_pert = torch.where(dropped, junk, adj)                    # arbitrary values on dropped edges
        # the Predictor is only ever given  (perturbed raw graph) * (frozen mask)
        mask_frozen = (adj_s > 0).float()
        p1 = torch.sigmoid(model.predictor(adj_pert * mask_frozen, mask, ids))
        worst = max(worst, (p0 - p1).abs().max().item())
    return worst


@torch.no_grad()
def faithfulness(model, sb, split, dev, n_pairs=100, draws=5, seed=0):
    """
    Sufficiency  : |p(Gs) - p(full local neighbourhood)|           (small = evidence alone reproduces the prediction)
    Necessity    : p(Gs) - p(G \\ Gs)        evidence DELETED       (large = evidence was needed)
    Random ctrl  : p(Gs) - p(G \\ R), R = random edge set of the same size as Gs
    Margin       : necessity - random control (>0 means the drop is due to THIS evidence, not just to removing edges)
    Sparsity     : |Gs| / |local edges|;  Stability: mean Jaccard of edge sets over stochastic gate draws.
    """
    if not model.use_selector:
        return {}
    model.eval()
    rng = np.random.RandomState(seed)
    pairs = split.test_pos[rng.choice(len(split.test_pos), min(n_pairs, len(split.test_pos)), replace=False)]
    rows = defaultdict(list)
    for (u, v) in pairs:
        adj, mask, ids = sb.batch([(u, v)], dev)
        tau = 0.1
        p_full = torch.sigmoid(model.predictor(adj, mask, ids)).item()          # full local neighbourhood (eval only)
        adj_s, _, elig, logit = model.select(adj, mask, tau, False, ids)
        p_s = torch.sigmoid(model.predictor(adj_s, mask, ids)).item()           # evidence alone
        kept_u = (adj_s[0] > 0) & torch.triu(torch.ones_like(adj_s[0]), 1).bool()
        all_u = (adj[0] > 0) & torch.triu(torch.ones_like(adj[0]), 1).bool()
        n_k, n_all = int(kept_u.sum()), int(all_u.sum())
        # necessity: delete the evidence
        comp = adj.clone(); comp[0][kept_u | kept_u.T] = 0
        p_del = torch.sigmoid(model.predictor(comp, mask, ids)).item()
        # random same-size control
        idx = torch.nonzero(all_u)
        rdrops = []
        for _ in range(draws):
            sel = idx[torch.from_numpy(rng.choice(len(idx), min(n_k, len(idx)), replace=False)).to(dev)] if n_k else idx[:0]
            r = adj.clone()
            if len(sel):
                r[0, sel[:, 0], sel[:, 1]] = 0; r[0, sel[:, 1], sel[:, 0]] = 0
            rdrops.append(p_s - torch.sigmoid(model.predictor(r, mask, ids)).item())
        # stability: Jaccard of edge sets over stochastic draws at the final temperature
        sets = []
        for _ in range(draws):
            a_s, *_ = model.select(adj, mask, tau, True, ids)
            sets.append(set(map(tuple, torch.nonzero((a_s[0] > 0) & torch.triu(torch.ones_like(a_s[0]), 1).bool()).tolist())))
        jac = []
        for i in range(draws):
            for j in range(i + 1, draws):
                un = len(sets[i] | sets[j]); jac.append(len(sets[i] & sets[j]) / un if un else 1.0)
        rows["sufficiency_gap"].append(abs(p_s - p_full))
        rows["necessity_drop"].append(p_s - p_del)
        rows["random_drop"].append(float(np.mean(rdrops)))
        rows["sparsity"].append(n_k / max(n_all, 1))
        rows["stability"].append(float(np.mean(jac)))
    r = {k: float(np.mean(v)) for k, v in rows.items()}
    r["necessity_margin"] = r["necessity_drop"] - r["random_drop"]
    r["reliability"] = ("HIGH" if r["stability"] > 0.8 and r["necessity_margin"] > 0.05 else
                        "MEDIUM" if r["stability"] > 0.5 else "LOW")
    return r


def explain_pair(model, sb, u, v, dev):
    """Return the evidence edges the Witness retained for one candidate pair + probabilities."""
    model.eval()
    with torch.no_grad():
        adj, mask, ids = sb.batch([(u, v)], dev)
        nodes, _ = sb.one(u, v)
        adj_s, _, _, _ = model.select(adj, mask, 0.1, False, ids)
        p = torch.sigmoid(model.predictor(adj_s, mask, ids)).item()
        e = torch.nonzero(torch.triu(adj_s[0], 1) > 0).tolist()
    return dict(pair=(u, v), prob=p, evidence=[(int(nodes[a]), int(nodes[b])) for a, b in e],
                local_edges=int(torch.triu(adj[0], 1).sum().item()))


# ════════════════════════════════════════════════════════════════════════════
# 10.  Heuristic baselines under the identical split / negatives
# ════════════════════════════════════════════════════════════════════════════
def heuristic_baselines(split):
    A = split.A_train.astype(np.float64)
    deg = A.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_aa = np.where(deg > 1, 1 / np.log(np.maximum(deg, 2)), 0)
        w_ra = np.where(deg > 0, 1 / np.maximum(deg, 1), 0)
    CN = A @ A
    S = {"CN": CN, "AA": (A * w_aa) @ A, "RA": (A * w_ra) @ A,
         "Jaccard": CN / np.maximum(deg[:, None] + deg[None, :] - CN, 1),
         "PA": np.outer(deg, deg)}
    out = {}
    for name, M in S.items():
        out[name] = {}
        for strat in ("random", "hard"):
            f = lambda pairs: M[pairs[:, 0], pairs[:, 1]]
            yv = np.r_[np.ones(len(split.val_pos)), np.zeros(len(split.val_neg[strat]))].astype(int)
            pv = np.r_[f(split.val_pos), f(split.val_neg[strat])]
            thr = best_threshold(yv, pv)
            yt = np.r_[np.ones(len(split.test_pos)), np.zeros(len(split.test_neg[strat]))].astype(int)
            pt = np.r_[f(split.test_pos), f(split.test_neg[strat])]
            out[name][strat] = metrics(yt, pt, thr)
    return out


# ════════════════════════════════════════════════════════════════════════════
# 11.  Main
# ════════════════════════════════════════════════════════════════════════════
def agg(rows, key_path):
    vals = []
    for r in rows:
        x = r
        for k in key_path:
            x = x[k]
        vals.append(x)
    return float(np.mean(vals)), float(np.std(vals))


def run_dataset(name, args):
    G = load_graph(name, args.data_dir)
    print(f"\n{'='*78}\n{name.upper()}  nodes={G.number_of_nodes()}  edges={G.number_of_edges()}  "
          f"split(train/test/val)={args.split}  epochs={args.epochs}\n{'='*78}")
    runs, bases, faith = [], [], []
    for s in range(args.seeds):
        seed = args.seed0 + s
        split = LinkSplit(G, tuple(args.split), seed)
        if not args.quiet:
            print(f"[seed {seed}] train/test/val positives = "
                  f"{len(split.train_pos)}/{len(split.test_pos)}/{len(split.val_pos)}")
        model, sb, hist, best_ep = train_one(split, args, seed, verbose=not args.quiet)
        sb_test = None
        if args.val_at_test:
            split_t = split.with_extra_edges(split.val_pos)
            sb_test = SubgraphBuilder(split_t, args.hops, args.max_nodes, seed)
        res = evaluate(model, sb, split, args.device, sb_test)
        res["best_epoch"] = best_ep
        res["isolation_max_dev"] = isolation_test(model, sb, split.test_pos[:32], args.device)
        assert res["isolation_max_dev"] < 1e-5, "ISOLATION TEST FAILED"
        res["final_keep_frac"] = hist[-1]["keep"]
        runs.append(res)
        if args.baselines:
            bases.append(heuristic_baselines(split))
        if args.faithfulness:
            faith.append(faithfulness(model, sb, split, args.device, seed=seed))
        print(f"[seed {seed}] VAL   random-neg acc {res['random']['val_acc']:.3f} auc {res['random']['val_auc']:.3f} | "
              f"hard-neg acc {res['hard']['val_acc']:.3f} auc {res['hard']['val_auc']:.3f}")
        print(f"[seed {seed}] TEST  random-neg acc {res['random']['acc']:.3f} auc {res['random']['auc']:.3f} | "
              f"hard-neg acc {res['hard']['acc']:.3f} auc {res['hard']['auc']:.3f} | "
              f"mixed acc {res['mixed']['acc']:.3f} | best epoch {best_ep} | isolation dev {res['isolation_max_dev']:.1e}")
    summ = {}
    for strat in ("random", "hard", "mixed"):
        summ[strat] = {m: agg(runs, [strat, m]) for m in ("acc", "auc", "ap", "f1")}
    summ["keep_frac"] = agg(runs, ["final_keep_frac"])
    print(f"\n--- {name}: TEST mean ± std over {args.seeds} seed(s) ---")
    for strat in ("random", "hard", "mixed"):
        t = summ[strat]
        print(f"  {strat:7s} neg:  Acc {t['acc'][0]*100:5.1f}±{t['acc'][1]*100:.1f}   AUC {t['auc'][0]:.3f}   "
              f"AP {t['ap'][0]:.3f}   F1 {t['f1'][0]:.3f}")
    print(f"  retained-edge fraction of the Selector: {summ['keep_frac'][0]:.2f}")
    if bases:
        print("  baselines (test acc, random-neg / hard-neg):")
        for b in bases[0]:
            ra, _ = agg(bases, [b, "random", "acc"]); ha, _ = agg(bases, [b, "hard", "acc"])
            print(f"    {b:8s} {ra*100:5.1f} / {ha*100:5.1f}")
    if faith and faith[0]:
        keys = ["sufficiency_gap", "necessity_drop", "random_drop", "necessity_margin", "sparsity", "stability"]
        f = {k: float(np.mean([x[k] for x in faith])) for k in keys}
        print("  faithfulness: " + "  ".join(f"{k}={v:.3f}" for k, v in f.items()))
        summ["faithfulness"] = f
    summ["baselines"] = {b: {st: agg(bases, [b, st, "acc"])[0] for st in ("random", "hard")}
                         for b in bases[0]} if bases else {}
    return summ, (model, sb, split)


if __name__ == "__main__":
    args = get_args()
    names = ["karate", "dolphins", "football", "jazz"] if "all" in args.dataset else args.dataset
    t0 = time.time()
    all_res = {}
    for n in names:
        try:
            all_res[n], (model, sb, split) = run_dataset(n, args)
            if model.use_selector:
                u, v = map(int, split.test_pos[0])
                ex = explain_pair(model, sb, u, v, args.device)
                print(f"  example explanation  p({u},{v}) = {ex['prob']:.3f}; "
                      f"evidence = {len(ex['evidence'])}/{ex['local_edges']} local edges: {ex['evidence'][:8]}")
        except FileNotFoundError as e:
            print(f"\n[skip {n}] {e}")
    json.dump(all_res, open(args.out, "w"), indent=2)
    print(f"\nSaved {args.out}   ({time.time()-t0:.0f}s)")
