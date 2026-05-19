"""
flow_analyzer.py
----------------
Step 3: Flow Analysis Module — Bottleneck Detection & Corridor Assessment

Loads the graph built by graph_builder.py and performs:
  1. Betweenness centrality — identifies sensors on the most critical routing paths
  2. Congestion flagging     — nodes whose avg_count exceeds a percentile threshold
  3. Underutilisation flagging — edges whose weight falls below a percentile threshold

Outputs:
  - flow_analysis_report.txt          (human-readable summary)
  - melbourne_graph_annotated.graphml  (graph with congestion/utilisation labels)

Usage:
    python3 flow_analyzer.py
    python3 flow_analyzer.py --input melbourne_graph.graphml
    python3 flow_analyzer.py --congestion-pct 75 --underutil-pct 25

Dependencies:
    pip install networkx pandas
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import networkx as nx
import pandas as pd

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

DEFAULT_INPUT          = "melbourne_graph.graphml"
DEFAULT_OUTPUT_GRAPH   = "melbourne_graph_annotated.graphml"
DEFAULT_OUTPUT_REPORT  = "flow_analysis_report.txt"
DEFAULT_CONGESTION_PCT = 75    # flag nodes above this percentile of avg_count
DEFAULT_UNDERUTIL_PCT  = 25    # flag edges below this percentile of weight


# ---------------------------------------------------------------------------
# Step A: Load Graph
# ---------------------------------------------------------------------------

def load_graph(graphml_path: str) -> nx.Graph:
    """
    Loads the NetworkX graph from a GraphML file.

    Args:
        graphml_path: Path to the .graphml file from graph_builder.py

    Returns:
        Loaded nx.Graph with node/edge attributes intact.
    """
    path = Path(graphml_path)
    if not path.exists():
        log.error("Graph file not found: %s — run graph_builder.py first.", graphml_path)
        sys.exit(1)

    log.info("Loading graph: %s", graphml_path)
    G = nx.read_graphml(graphml_path)

    # GraphML stores all attributes as strings; cast numeric ones back
    for node_id, attrs in G.nodes(data=True):
        for key in ["lat", "lon", "avg_count"]:
            if key in attrs:
                try:
                    G.nodes[node_id][key] = float(attrs[key])
                except (ValueError, TypeError):
                    pass

    for u, v, attrs in G.edges(data=True):
        for key in ["distance_m", "weight"]:
            if key in attrs:
                try:
                    G[u][v][key] = float(attrs[key])
                except (ValueError, TypeError):
                    pass

    log.info(
        "Graph loaded — %d nodes, %d edges, %d connected component(s).",
        G.number_of_nodes(),
        G.number_of_edges(),
        nx.number_connected_components(G),
    )
    return G


# ---------------------------------------------------------------------------
# Step B: Betweenness Centrality
# ---------------------------------------------------------------------------

def compute_betweenness(G: nx.Graph) -> dict:
    """
    Computes normalised betweenness centrality for all nodes.

    Betweenness centrality measures the fraction of all shortest paths in the
    graph that pass through each node.  High-centrality nodes are bottlenecks:
    removing or congesting them disrupts many routes.

    Uses edge weight as the distance metric so heavily-used corridors are
    preferred paths (higher weight = shorter effective distance is intentional
    here since we want to route through busy, well-connected corridors).

    For disconnected graphs the calculation is performed per component and
    normalised globally so scores are comparable.

    Args:
        G: The pedestrian sensor graph.

    Returns:
        Dict {node_id: centrality_score} with values in [0, 1].
    """
    log.info("Computing betweenness centrality ...")

    if G.number_of_edges() == 0:
        log.warning("Graph has no edges — all betweenness scores will be 0.")
        return {n: 0.0 for n in G.nodes()}

    # Use weight=None so centrality is purely topological (hop-based).
    # This avoids bias from pedestrian volume when assessing structural criticality.
    centrality = nx.betweenness_centrality(G, normalized=True, weight=None)

    top5 = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:5]
    log.info("Top-5 nodes by betweenness centrality:")
    for node_id, score in top5:
        name = G.nodes[node_id].get("name", node_id)
        log.info("  %-12s %-20s  centrality=%.4f", node_id, name, score)

    return centrality


# ---------------------------------------------------------------------------
# Step C: Congestion & Underutilisation Flagging
# ---------------------------------------------------------------------------

def flag_congested_nodes(
    G: nx.Graph,
    centrality: dict,
    congestion_pct: float,
) -> dict:
    """
    Flags nodes as 'congested' if their avg_count exceeds the given percentile.

    Also attaches betweenness centrality scores to all node attributes so they
    are available in the exported graph.

    Args:
        G:               The pedestrian graph.
        centrality:      Dict from compute_betweenness().
        congestion_pct:  Percentile threshold (e.g. 75 → top 25% of avg_count).

    Returns:
        Dict {node_id: {"avg_count", "centrality", "congested"}}
    """
    avg_counts = {n: G.nodes[n].get("avg_count", 0.0) for n in G.nodes()}
    counts_series = pd.Series(avg_counts)
    threshold = counts_series.quantile(congestion_pct / 100.0)

    log.info(
        "Congestion threshold (%.0fth percentile of avg_count): %.1f peds/hr",
        congestion_pct, threshold,
    )

    node_info = {}
    for node_id in G.nodes():
        avg = avg_counts[node_id]
        cent = centrality.get(node_id, 0.0)
        congested = avg >= threshold

        # Write annotations back into the graph for GraphML export
        G.nodes[node_id]["betweenness_centrality"] = round(cent, 6)
        G.nodes[node_id]["congested"] = str(congested)   # GraphML needs strings

        node_info[node_id] = {
            "name":        G.nodes[node_id].get("name", node_id),
            "avg_count":   avg,
            "centrality":  cent,
            "congested":   congested,
        }

    n_congested = sum(1 for v in node_info.values() if v["congested"])
    log.info("Flagged %d / %d nodes as congested.", n_congested, len(node_info))
    return node_info


def flag_underutilised_edges(G: nx.Graph, underutil_pct: float) -> dict:
    """
    Flags edges as 'underutilised' if their weight is below the given percentile.

    Args:
        G:              The pedestrian graph.
        underutil_pct:  Percentile threshold (e.g. 25 → bottom 25% of weight).

    Returns:
        Dict {(u, v): {"weight", "distance_m", "underutilised"}}
    """
    weights = {(u, v): G[u][v].get("weight", 0.0) for u, v in G.edges()}
    if not weights:
        return {}

    w_series = pd.Series(list(weights.values()))
    threshold = w_series.quantile(underutil_pct / 100.0)

    log.info(
        "Underutilisation threshold (%.0fth percentile of edge weight): %.1f peds/hr",
        underutil_pct, threshold,
    )

    edge_info = {}
    for (u, v), w in weights.items():
        underutil = w <= threshold

        # Annotate the graph edge for export
        G[u][v]["underutilised"] = str(underutil)

        edge_info[(u, v)] = {
            "weight":        w,
            "distance_m":    G[u][v].get("distance_m", 0.0),
            "underutilised": underutil,
        }

    n_underutil = sum(1 for v in edge_info.values() if v["underutilised"])
    log.info("Flagged %d / %d edges as underutilised.", n_underutil, len(edge_info))
    return edge_info


# ---------------------------------------------------------------------------
# Step D: Write Report
# ---------------------------------------------------------------------------

def write_report(
    G: nx.Graph,
    node_info: dict,
    edge_info: dict,
    congestion_pct: float,
    underutil_pct: float,
    report_path: str,
) -> None:
    """
    Writes a plain-text analysis report to disk.

    Sections:
      1. Run metadata (timestamp, graph stats, thresholds)
      2. Congested nodes — sorted by avg_count descending
      3. Underutilised corridors — sorted by weight ascending
      4. High-centrality nodes — sorted by betweenness descending

    Args:
        G:               Annotated graph.
        node_info:       Output of flag_congested_nodes().
        edge_info:       Output of flag_underutilised_edges().
        congestion_pct:  Percentile used for congestion flagging.
        underutil_pct:   Percentile used for underutilisation flagging.
        report_path:     Destination .txt file path.
    """
    congested   = {k: v for k, v in node_info.items() if v["congested"]}
    underutil   = {k: v for k, v in edge_info.items()  if v["underutilised"]}
    all_nodes_sorted_cent = sorted(
        node_info.items(), key=lambda x: x[1]["centrality"], reverse=True
    )

    lines = []
    sep  = "=" * 70
    sep2 = "-" * 70

    # ---- Header ----
    lines += [
        sep,
        "  MELBOURNE PEDESTRIAN FLOW ANALYSIS REPORT",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        sep,
        "",
        "  GRAPH STATISTICS",
        sep2,
        f"  Nodes (sensors)      : {G.number_of_nodes()}",
        f"  Edges (corridors)    : {G.number_of_edges()}",
        f"  Connected components : {nx.number_connected_components(G)}",
        "",
        "  ANALYSIS PARAMETERS",
        sep2,
        f"  Congestion threshold : top {100 - congestion_pct:.0f}% of avg hourly count",
        f"  Underutil threshold  : bottom {underutil_pct:.0f}% of edge weight",
        "",
    ]

    # ---- Section 1: Congested Nodes ----
    lines += [
        sep,
        f"  CONGESTED NODES  ({len(congested)} flagged — above {congestion_pct:.0f}th percentile)",
        sep,
        f"  {'Sensor ID':<12} {'Name':<22} {'Avg Count':>12}  {'Centrality':>12}",
        "  " + sep2,
    ]
    for node_id, info in sorted(congested.items(), key=lambda x: x[1]["avg_count"], reverse=True):
        lines.append(
            f"  {node_id:<12} {info['name']:<22} {info['avg_count']:>12.1f}  {info['centrality']:>12.6f}"
        )
    if not congested:
        lines.append("  (none flagged)")
    lines.append("")

    # ---- Section 2: Underutilised Corridors ----
    lines += [
        sep,
        f"  UNDERUTILISED CORRIDORS  ({len(underutil)} flagged — below {underutil_pct:.0f}th percentile)",
        sep,
        f"  {'From':<12} {'To':<12} {'Weight (peds/hr)':>18}  {'Distance (m)':>14}",
        "  " + sep2,
    ]
    for (u, v), info in sorted(underutil.items(), key=lambda x: x[1]["weight"]):
        u_name = node_info.get(u, {}).get("name", u)
        v_name = node_info.get(v, {}).get("name", v)
        lines.append(
            f"  {u_name:<12} {v_name:<12} {info['weight']:>18.1f}  {info['distance_m']:>14.0f}"
        )
    if not underutil:
        lines.append("  (none flagged)")
    lines.append("")

    # ---- Section 3: Top-15 Nodes by Betweenness Centrality ----
    lines += [
        sep,
        "  TOP-15 NODES BY BETWEENNESS CENTRALITY  (structural bottlenecks)",
        sep,
        f"  {'Sensor ID':<12} {'Name':<22} {'Centrality':>12}  {'Avg Count':>12}  {'Congested?':>12}",
        "  " + sep2,
    ]
    for node_id, info in all_nodes_sorted_cent[:15]:
        lines.append(
            f"  {node_id:<12} {info['name']:<22} {info['centrality']:>12.6f}"
            f"  {info['avg_count']:>12.1f}  {'YES' if info['congested'] else 'no':>12}"
        )
    lines.append("")

    # ---- Footer ----
    lines += [
        sep,
        "  END OF REPORT",
        sep,
        "",
    ]

    report_text = "\n".join(lines)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    log.info("Report saved → %s", report_path)

    # Also echo the full report to stdout
    print("\n" + report_text)


# ---------------------------------------------------------------------------
# Step E: Export Annotated Graph
# ---------------------------------------------------------------------------

def export_annotated_graph(G: nx.Graph, output_path: str) -> None:
    """
    Saves the graph with added congestion/centrality annotations to GraphML.

    Args:
        G:            Graph with annotations applied by flagging functions.
        output_path:  Destination .graphml file.
    """
    nx.write_graphml(G, output_path)
    log.info("Annotated graph saved → %s", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Melbourne Pedestrian Flow Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", type=str, default=DEFAULT_INPUT,
        help=f"Input GraphML file from graph_builder.py (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--congestion-pct", type=float, default=DEFAULT_CONGESTION_PCT,
        help=(
            f"Percentile threshold for congestion flagging. Nodes with avg_count "
            f"above this percentile are marked congested (default: {DEFAULT_CONGESTION_PCT} → top 25%%)."
        ),
    )
    parser.add_argument(
        "--underutil-pct", type=float, default=DEFAULT_UNDERUTIL_PCT,
        help=(
            f"Percentile threshold for underutilisation flagging. Edges with weight "
            f"below this percentile are marked underutilised (default: {DEFAULT_UNDERUTIL_PCT} → bottom 25%%)."
        ),
    )
    parser.add_argument(
        "--output-graph", type=str, default=DEFAULT_OUTPUT_GRAPH,
        help=f"Annotated GraphML output (default: {DEFAULT_OUTPUT_GRAPH})",
    )
    parser.add_argument(
        "--output-report", type=str, default=DEFAULT_OUTPUT_REPORT,
        help=f"Text report output (default: {DEFAULT_OUTPUT_REPORT})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # A. Load the graph
    G = load_graph(args.input)

    # B. Betweenness centrality
    centrality = compute_betweenness(G)

    # C. Flag congested nodes and underutilised edges
    node_info = flag_congested_nodes(G, centrality, args.congestion_pct)
    edge_info  = flag_underutilised_edges(G, args.underutil_pct)

    # D. Write the analysis report
    write_report(
        G, node_info, edge_info,
        congestion_pct=args.congestion_pct,
        underutil_pct=args.underutil_pct,
        report_path=args.output_report,
    )

    # E. Export annotated graph
    export_annotated_graph(G, args.output_graph)


if __name__ == "__main__":
    main()
