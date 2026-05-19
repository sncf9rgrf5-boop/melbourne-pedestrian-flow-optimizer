"""
optimizer.py
------------
Step 4: Simulated Annealing Optimizer — Melbourne Pedestrian Flow Redistribution

APPROACH
--------
Simulated Annealing (SA) is a probabilistic optimisation metaheuristic that
explores the solution space by accepting worse solutions with a probability
that decreases as a "temperature" parameter cools. This lets the search escape
local optima early in the run, then converge to a good solution as it cools.

OBJECTIVE FUNCTION
------------------
  score = Var(all edge weights)
          + PENALTY_LAMBDA * sum(max(0, w - w0) for w on bottleneck-adjacent edges)

  - Primary term: variance of pedestrian flow across all edges.
    Lower variance means flow is distributed more evenly — less congestion
    concentration at individual corridors.
  - Penalty term: any move that pushes extra load onto edges adjacent to
    structural bottleneck nodes (betweenness_centrality > 0.15) is penalised
    proportionally to the load increase. This steers the annealer away from
    solutions that overload critical junctions.

PERTURBATION
------------
Each step selects a congested node, takes its heaviest incident edge as the
"donor" corridor, and picks an underutilised corridor as the "receiver".
10 % of the donor's current flow is shifted to the receiver conservatively
(total network flow stays constant).

CONSTRAINTS (hard, enforced before any perturbation is applied)
---------------------------------------------------------------
  1. Receiver edge must not be adjacent to a bottleneck node.
  2. Donor weight after shift must not drop below 10 % of its original value.
  3. Total network flow is conserved: donor loses exactly what receiver gains.

Usage:
    python3 optimizer.py
    python3 optimizer.py --steps-per-temp 100 --penalty-lambda 2000

Dependencies: networkx, numpy, matplotlib
"""

import argparse
import logging
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_INPUT         = "melbourne_graph_annotated.graphml"
DEFAULT_OUT_GRAPH     = "melbourne_graph_optimized.graphml"
DEFAULT_OUT_REPORT    = "rerouting_recommendations.txt"
DEFAULT_OUT_PLOT      = "flow_distribution_comparison.png"

T_START               = 1000.0
COOLING_RATE          = 0.95
T_STOP                = 0.1
SHIFT_PCT             = 0.10   # fraction of donor weight shifted per perturbation
FLOOR_PCT             = 0.10   # minimum edge weight as fraction of original
BOTTLENECK_THRESHOLD  = 0.15   # betweenness centrality cutoff for protected nodes
PENALTY_LAMBDA        = 1000.0 # penalty weight for loading bottleneck-adjacent edges
STEPS_PER_TEMP        = 50     # SA inner-loop iterations per temperature step
LOG_EVERY             = 100    # print progress every N iterations


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _ekey(u, v):
    """Canonical undirected edge key: always (smaller_str, larger_str)."""
    a, b = str(u), str(v)
    return (a, b) if a <= b else (b, a)


def _as_bool(val) -> bool:
    """Convert GraphML string booleans ('True'/'False') to Python bool."""
    return str(val).strip().lower() == "true"


# ---------------------------------------------------------------------------
# Load & Index
# ---------------------------------------------------------------------------

def load_graph(path: str) -> nx.Graph:
    p = Path(path)
    if not p.exists():
        log.error("Graph file not found: %s — run flow_analyzer.py first.", path)
        sys.exit(1)
    log.info("Loading graph: %s", path)
    G = nx.read_graphml(path)
    # Cast numeric attributes that GraphML may have stored as strings
    for _, d in G.nodes(data=True):
        for k in ("lat", "lon", "avg_count", "betweenness_centrality"):
            if k in d:
                d[k] = float(d[k])
    for _, _, d in G.edges(data=True):
        for k in ("weight", "distance_m"):
            if k in d:
                d[k] = float(d[k])
    log.info("Loaded: %d nodes, %d edges.", G.number_of_nodes(), G.number_of_edges())
    return G


def build_index(G: nx.Graph) -> dict:
    """
    Pre-compute all SA lookup structures from the graph so the hot loop
    never touches G's attribute dicts directly.

    Returns a dict with keys:
        initial_weights     {edge_key: float}
        congested_nodes     [node_id, ...]
        protected_nodes     {node_id, ...}
        underutil_edges     [edge_key, ...]
        bottleneck_adj      {edge_key, ...}  — edges touching protected nodes
        node_attrs          {node_id: {name, betweenness_centrality, ...}}
    """
    # Node attribute index
    node_attrs = {n: dict(d) for n, d in G.nodes(data=True)}

    protected_nodes = {
        n for n, d in node_attrs.items()
        if d.get("betweenness_centrality", 0.0) > BOTTLENECK_THRESHOLD
    }
    congested_nodes = [
        n for n, d in node_attrs.items()
        if _as_bool(d.get("congested", "False"))
    ]

    # Edge weight index (canonical keys)
    initial_weights = {}
    underutil_edges = []
    for u, v, d in G.edges(data=True):
        ek = _ekey(u, v)
        initial_weights[ek] = d.get("weight", 0.0)
        if _as_bool(d.get("underutilised", "False")):
            underutil_edges.append(ek)

    # Edges adjacent to any protected node — forbidden as receivers
    bottleneck_adj = set()
    for pn in protected_nodes:
        for nbr in G.neighbors(pn):
            bottleneck_adj.add(_ekey(pn, nbr))

    log.info(
        "Index: %d congested nodes | %d protected nodes | "
        "%d underutil edges | %d bottleneck-adj edges",
        len(congested_nodes), len(protected_nodes),
        len(underutil_edges), len(bottleneck_adj),
    )
    return {
        "initial_weights": initial_weights,
        "congested_nodes": congested_nodes,
        "protected_nodes": protected_nodes,
        "underutil_edges": underutil_edges,
        "bottleneck_adj":  bottleneck_adj,
        "node_attrs":      node_attrs,
    }


# ---------------------------------------------------------------------------
# Objective Function
# ---------------------------------------------------------------------------

def objective(weights: dict, initial_weights: dict, bottleneck_adj: set) -> float:
    """
    score = Var(edge weights)
            + PENALTY_LAMBDA * Σ max(0, w_current - w_original)
              for all bottleneck-adjacent edges.
    """
    vals = np.array(list(weights.values()), dtype=float)
    variance = float(np.var(vals))

    penalty = 0.0
    for ek in bottleneck_adj:
        delta = weights.get(ek, 0.0) - initial_weights.get(ek, 0.0)
        if delta > 0:
            penalty += delta

    return variance + PENALTY_LAMBDA * penalty


# ---------------------------------------------------------------------------
# Perturbation
# ---------------------------------------------------------------------------

def perturb(weights: dict, G: nx.Graph, idx: dict):
    """
    Attempt one SA perturbation.

    Strategy:
      1. Pick a random congested node.
      2. Use its heaviest incident edge as the donor corridor.
      3. Find a receiver from underutilised edges:
            a) adjacent to the congested node (closest parallel path)
            b) within 1-hop neighbourhood (if none found at a)
            c) any non-bottleneck underutil edge (global fallback)
      4. Shift SHIFT_PCT of donor's current weight to receiver,
         subject to the 10%-floor hard constraint.

    Returns:
        (new_weights, donor_key, receiver_key, shift_amount)
        or None if no valid move is found within MAX_TRIES attempts.
    """
    congested_nodes = idx["congested_nodes"]
    underutil_edges = idx["underutil_edges"]
    bottleneck_adj  = idx["bottleneck_adj"]
    initial_weights = idx["initial_weights"]

    MAX_TRIES = 30
    for _ in range(MAX_TRIES):
        node = random.choice(congested_nodes)
        node_s = str(node)

        # Collect incident edges, heaviest first
        incident = sorted(
            [(_ekey(node, nbr), weights[_ekey(node, nbr)])
             for nbr in G.neighbors(node)
             if _ekey(node, nbr) in weights],
            key=lambda x: x[1], reverse=True,
        )
        if not incident:
            continue
        # Donor = heaviest corridor out of this congested node
        donor_key, donor_w = incident[0]

        # --- Receiver candidate search ---
        # a) Underutil edges sharing the congested node (direct parallel path)
        candidates = [
            ek for ek in underutil_edges
            if ek != donor_key
            and ek not in bottleneck_adj
            and node_s in ek
        ]
        # b) 1-hop neighbourhood
        if not candidates:
            nbrs_1hop = {str(n) for n in G.neighbors(node)}
            candidates = [
                ek for ek in underutil_edges
                if ek != donor_key
                and ek not in bottleneck_adj
                and (ek[0] in nbrs_1hop or ek[1] in nbrs_1hop)
            ]
        # c) Global fallback — any valid underutil edge
        if not candidates:
            candidates = [
                ek for ek in underutil_edges
                if ek != donor_key and ek not in bottleneck_adj
            ]
        if not candidates:
            continue

        receiver_key = random.choice(candidates)

        # Compute shift, respecting the floor constraint
        shift = SHIFT_PCT * donor_w
        orig_donor = initial_weights.get(donor_key, donor_w)
        floor_val = FLOOR_PCT * orig_donor
        if donor_w - shift < floor_val:
            shift = donor_w - floor_val
            if shift <= 0.0:
                continue

        # Apply conservative flow redistribution
        new_weights = dict(weights)
        new_weights[donor_key]    = donor_w - shift
        new_weights[receiver_key] = weights.get(receiver_key, 0.0) + shift
        return new_weights, donor_key, receiver_key, shift

    return None  # exhausted attempts without finding a valid move


# ---------------------------------------------------------------------------
# Simulated Annealing Loop
# ---------------------------------------------------------------------------

def run_sa(G: nx.Graph, idx: dict, steps_per_temp: int):
    """
    Run the SA optimisation.

    Temperature is cooled geometrically (T *= COOLING_RATE) after each block
    of `steps_per_temp` inner iterations.

    Returns:
        best_weights  {edge_key: float}   — weights at lowest score seen
        history       [(iter, T, score, best_score), ...]  — logged snapshots
    """
    initial_weights = idx["initial_weights"]
    bottleneck_adj  = idx["bottleneck_adj"]

    current_weights = dict(initial_weights)
    best_weights    = dict(initial_weights)
    current_score   = objective(current_weights, initial_weights, bottleneck_adj)
    best_score      = current_score

    T         = T_START
    iteration = 0
    history   = []

    log.info("Starting SA | T0=%.1f | T_stop=%.2f | cooling=%.2f | steps/temp=%d",
             T_START, T_STOP, COOLING_RATE, steps_per_temp)
    log.info("Initial score (variance): %.2f", best_score)

    while T > T_STOP:
        for _ in range(steps_per_temp):
            iteration += 1

            result = perturb(current_weights, G, idx)
            if result is None:
                continue

            new_weights, donor_key, receiver_key, shift = result
            new_score = objective(new_weights, initial_weights, bottleneck_adj)
            delta = new_score - current_score

            # Boltzmann acceptance criterion
            if delta < 0.0 or random.random() < math.exp(-delta / T):
                current_weights = new_weights
                current_score   = new_score
                if current_score < best_score:
                    best_score   = current_score
                    best_weights = dict(current_weights)

            if iteration % LOG_EVERY == 0:
                log.info(
                    "Iter %5d | T=%8.3f | Score=%12.2f | Best=%12.2f",
                    iteration, T, current_score, best_score,
                )
                history.append((iteration, T, current_score, best_score))

        T *= COOLING_RATE  # geometric cooling after each temperature block

    log.info("SA complete — %d total iterations", iteration)
    log.info("Initial score: %.2f  →  Best score: %.2f  (Δ=%.2f, %.1f%% reduction)",
             objective(initial_weights, initial_weights, bottleneck_adj),
             best_score,
             objective(initial_weights, initial_weights, bottleneck_adj) - best_score,
             100.0 * (1.0 - best_score /
                      max(1e-9, objective(initial_weights, initial_weights, bottleneck_adj))))
    return best_weights, history


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------

def build_recommendations(initial_weights: dict, best_weights: dict,
                           node_attrs: dict) -> list:
    """
    Diff the initial and best weight dicts.

    Returns a list of dicts, sorted so reductions (donors) come first:
        {corridor, u, v, original, final, delta, direction}
    where direction is 'reduced' or 'increased'.
    """
    changes = []
    for ek, w0 in initial_weights.items():
        w1 = best_weights.get(ek, w0)
        delta = w1 - w0
        if abs(delta) < 0.5:   # ignore sub-pedestrian noise
            continue
        u, v = ek
        u_name = node_attrs.get(u, {}).get("name", u)
        v_name = node_attrs.get(v, {}).get("name", v)
        changes.append({
            "corridor":  f"{u_name} ↔ {v_name}",
            "u": u_name, "v": v_name,
            "original":  w0,
            "final":     w1,
            "delta":     delta,
            "direction": "reduced" if delta < 0 else "increased",
        })
    changes.sort(key=lambda x: x["delta"])  # largest reductions first
    return changes


def write_report(changes: list, initial_var: float, best_var: float,
                 output_path: str) -> None:
    """Write a plain-English rerouting report to disk and echo to stdout."""
    reduced   = [c for c in changes if c["direction"] == "reduced"]
    increased = [c for c in changes if c["direction"] == "increased"]
    net_delta = initial_var - best_var
    pct       = 100.0 * net_delta / max(1e-9, initial_var)

    sep  = "=" * 72
    sep2 = "-" * 72
    lines = [
        sep,
        "  MELBOURNE PEDESTRIAN NETWORK — REROUTING RECOMMENDATIONS",
        sep,
        "",
        "  SUMMARY",
        sep2,
        f"  Initial flow variance : {initial_var:>14,.2f}",
        f"  Optimised variance    : {best_var:>14,.2f}",
        f"  Variance reduction    : {net_delta:>14,.2f}  ({pct:.1f}%)",
        f"  Corridors with reduced flow  : {len(reduced)}",
        f"  Corridors with increased flow: {len(increased)}",
        "",
        "  INTERPRETATION",
        sep2,
        "  Corridors marked REDUCED had excess pedestrian load redistributed.",
        "  Corridors marked INCREASED absorbed that redistributed flow.",
        "  Structural bottleneck nodes are protected — no flow was added to",
        "  edges adjacent to EntPark1671_T or Signal1647_T.",
        "",
    ]

    # --- Donor corridors (flow reduced) ---
    lines += [sep, f"  FLOW REDUCTIONS  ({len(reduced)} corridors)", sep]
    for i, c in enumerate(reduced, 1):
        lines.append(
            f"  {i:>3}. Corridor : {c['corridor']}"
        )
        lines.append(
            f"       Before   : {c['original']:>8.1f} peds/hr"
        )
        lines.append(
            f"       After    : {c['final']:>8.1f} peds/hr"
            f"   (reduced by {abs(c['delta']):.1f} peds/hr,"
            f" {100*abs(c['delta'])/max(1,c['original']):.1f}%)"
        )
        lines.append("")

    # --- Receiver corridors (flow increased) ---
    lines += [sep, f"  FLOW REDISTRIBUTIONS  ({len(increased)} corridors)", sep]
    for i, c in enumerate(increased, 1):
        lines.append(f"  {i:>3}. Corridor : {c['corridor']}")
        lines.append(
            f"       Before   : {c['original']:>8.1f} peds/hr"
        )
        lines.append(
            f"       After    : {c['final']:>8.1f} peds/hr"
            f"   (+{c['delta']:.1f} peds/hr absorbed)"
        )
        lines.append("")

    lines += [sep, "  END OF REPORT", sep, ""]
    text = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    log.info("Report saved → %s", output_path)
    print("\n" + text)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_distribution(initial_weights: dict, best_weights: dict,
                       output_path: str) -> None:
    """
    Save a before/after histogram of edge weight distributions.
    Overlapping semi-transparent bars with variance annotations.
    """
    w_init = np.array(list(initial_weights.values()))
    w_best = np.array([best_weights.get(ek, v) for ek, v in initial_weights.items()])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                              gridspec_kw={"wspace": 0.35})
    fig.suptitle("Melbourne Pedestrian Network — Flow Distribution Optimisation",
                 fontsize=13, fontweight="bold", y=1.01)

    bins = 30
    kw_before = dict(bins=bins, alpha=0.65, color="#E05C5C", edgecolor="white", linewidth=0.5)
    kw_after  = dict(bins=bins, alpha=0.65, color="#4C9BE8", edgecolor="white", linewidth=0.5)

    # Left: overlay
    ax = axes[0]
    ax.hist(w_init, label=f"Before  (σ²={np.var(w_init):,.0f})", **kw_before)
    ax.hist(w_best, label=f"After   (σ²={np.var(w_best):,.0f})", **kw_after)
    ax.set_title("Before vs After (overlay)", fontsize=11)
    ax.set_xlabel("Edge weight  (avg peds/hr)")
    ax.set_ylabel("Number of corridors")
    ax.legend(framealpha=0.9, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # Right: side-by-side summary stats box
    ax2 = axes[1]
    metrics = {
        "Mean":   (np.mean(w_init), np.mean(w_best)),
        "Median": (np.median(w_init), np.median(w_best)),
        "Std dev":(np.std(w_init), np.std(w_best)),
        "Min":    (np.min(w_init), np.min(w_best)),
        "Max":    (np.max(w_init), np.max(w_best)),
        "Variance":(np.var(w_init), np.var(w_best)),
    }
    labels = list(metrics.keys())
    before_vals = [v[0] for v in metrics.values()]
    after_vals  = [v[1] for v in metrics.values()]

    x = np.arange(len(labels))
    width = 0.35
    ax2.bar(x - width/2, before_vals, width, label="Before", color="#E05C5C", alpha=0.75)
    ax2.bar(x + width/2, after_vals,  width, label="After",  color="#4C9BE8", alpha=0.75)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax2.set_title("Key Statistics Comparison", fontsize=11)
    ax2.set_ylabel("peds/hr")
    ax2.legend(framealpha=0.9, fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Plot saved → %s", output_path)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_optimized_graph(G: nx.Graph, best_weights: dict,
                            output_path: str) -> None:
    """Update graph edge weights with best-state values and save as GraphML."""
    for u, v in G.edges():
        ek = _ekey(u, v)
        if ek in best_weights:
            G[u][v]["weight"] = round(best_weights[ek], 4)
    nx.write_graphml(G, output_path)
    log.info("Optimised graph saved → %s", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Melbourne Pedestrian Flow Optimizer (Simulated Annealing)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input",         default=DEFAULT_INPUT,
                        help=f"Annotated GraphML input (default: {DEFAULT_INPUT})")
    parser.add_argument("--output-graph",  default=DEFAULT_OUT_GRAPH)
    parser.add_argument("--output-report", default=DEFAULT_OUT_REPORT)
    parser.add_argument("--output-plot",   default=DEFAULT_OUT_PLOT)
    parser.add_argument("--steps-per-temp", type=int, default=STEPS_PER_TEMP,
                        help=f"SA inner iterations per temperature step (default: {STEPS_PER_TEMP})")
    parser.add_argument("--penalty-lambda", type=float, default=PENALTY_LAMBDA,
                        help=f"Penalty weight for bottleneck load increase (default: {PENALTY_LAMBDA})")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Override module-level constant if user changed it
    global PENALTY_LAMBDA
    PENALTY_LAMBDA = args.penalty_lambda

    # 1. Load graph and pre-compute index
    G   = load_graph(args.input)
    idx = build_index(G)

    initial_weights = idx["initial_weights"]
    initial_var     = objective(initial_weights, initial_weights, idx["bottleneck_adj"])

    # 2. Run simulated annealing
    best_weights, history = run_sa(G, idx, steps_per_temp=args.steps_per_temp)
    best_var = objective(best_weights, initial_weights, idx["bottleneck_adj"])

    # 3. Generate and write recommendations report
    changes = build_recommendations(initial_weights, best_weights, idx["node_attrs"])
    write_report(changes, initial_var, best_var, args.output_report)

    # 4. Export optimised graph
    export_optimized_graph(G, best_weights, args.output_graph)

    # 5. Plot before/after distribution
    plot_distribution(initial_weights, best_weights, args.output_plot)

    print(f"\nAll outputs written:")
    print(f"  Graph   : {args.output_graph}")
    print(f"  Report  : {args.output_report}")
    print(f"  Plot    : {args.output_plot}\n")


if __name__ == "__main__":
    main()
