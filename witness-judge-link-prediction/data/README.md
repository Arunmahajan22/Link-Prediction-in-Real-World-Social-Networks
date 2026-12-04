# Datasets

Five public, real-world networks. Each one is undirected and unweighted, and has no node features. Self-loops and duplicate edges are removed when the data is loaded.

| File | Network | Nodes | Edges | What an edge means | Original source |
|---|---|:-:|:-:|---|---|
| `karate.gml` | Zachary's Karate Club | 34 | 78 | Two members met outside the club | W. W. Zachary, *J. Anthropological Research* 33, 452–473 (1977) |
| `dolphins.gml` | Doubtful Sound dolphins | 62 | 159 | Two dolphins were seen together often | D. Lusseau *et al.*, *Behav. Ecol. Sociobiol.* 54, 396–405 (2003) |
| `football.gml` | US college football, 2000 | 115 | 613 | Two teams played a game | M. Girvan and M. E. J. Newman, *PNAS* 99, 7821–7826 (2002) |
| `polbooks.gml` | Books about US politics | 105 | 441 | Two books were often bought together on Amazon | V. Krebs, unpublished; via M. E. J. Newman |
| `jazz.graph` | Jazz musicians | 198 | 2,742 | Two musicians played in the same band | P. Gleiser and L. Danon, *Adv. Complex Syst.* 6, 565–573 (2003) |

## Where the files came from

- The four `.gml` files come from Mark Newman's network data collection, through the GitHub mirror [`vlivashkin/community-graphs`](https://github.com/vlivashkin/community-graphs).
- `jazz.graph` is in METIS/DIMACS-10 format, from [`networkit/networkit`](https://github.com/networkit/networkit/tree/master/input). Line 1 gives `nodes edges`; each later line *i* lists the neighbours of node *i* (1-indexed).

## How they are split

The notebook splits each network **70 / 15 / 15** (train / validation / test) over its edges, with seed 42. The exact splits used for the reported results are saved in `results/checkpoints/<Dataset>_splits.npz`.

> If the files are missing, the notebook downloads them again automatically.
