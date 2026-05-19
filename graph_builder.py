"""
graph_builder.py
----------------
Step 2: Graph Construction Module — Melbourne Pedestrian Sensor Network

Reads the merged CSV produced by data_ingestion.py and constructs a spatial
graph where:
  - Each unique sensor is a node (attributes: name, lat, lon, avg hourly count)
  - Edges connect sensors that are within a configurable distance threshold
  - Edge weights represent the average pedestrian flow between two connected sensors

Exports:
  - melbourne_graph.graphml   (full NetworkX graph)

Usage:
    python3 graph_builder.py
    python3 graph_builder.py --input melbourne_pedestrian_merged.csv --threshold 500
    python3 graph_builder.py --threshold 300 --output my_graph.graphml

Dependencies:
    pip install networkx geopy pandas
"""

import argparse
import logging
import sys

import networkx as nx
import pandas as pd
from geopy.distance import geodesic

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
# Default Parameters
# ---------------------------------------------------------------------------

DEFAULT_INPUT     = "melbourne_pedestrian_merged.csv"
DEFAULT_OUTPUT    = "melbourne_graph.graphml"
DEFAULT_THRESHOLD = 400   # metres — sensors within this distance get an edge


# ---------------------------------------------------------------------------
# Step A: Load and Aggregate the Merged CSV
# ---------------------------------------------------------------------------

def load_sensor_nodes(csv_path: str) -> pd.DataFrame:
    """
    Reads the merged CSV and aggregates per-sensor statistics needed for
    node attributes.

    For each unique sensor we compute:
      - sensor_name  : human-readable label
      - latitude     : GPS latitude
      - longitude    : GPS longitude
      - avg_count    : mean hourly pedestrian count across all records

    Args:
        csv_path: Path to melbourne_pedestrian_merged.csv

    Returns:
        DataFrame with one row per sensor, indexed by sensor_id (str).
    """
    log.info("Loading merged CSV: %s", csv_path)
    try:
        df = pd.read_csv(csv_path, dtype={"sensor_id": str})
    except FileNotFoundError:
        log.error("Input file not found: %s — run data_ingestion.py first.", csv_path)
        sys.exit(1)

    required = ["sensor_id", "sensor_name", "latitude", "longitude", "hourly_count"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        log.error("Missing required columns in CSV: %s", missing)
        sys.exit(1)

    # Aggregate: one row per sensor
    sensors = (
        df.groupby("sensor_id")
          .agg(
              sensor_name=("sensor_name", "first"),
              latitude=("latitude",  "first"),
              longitude=("longitude", "first"),
              avg_count=("hourly_count", "mean"),
              record_count=("hourly_count", "count"),
          )
          .reset_index()
    )

    # Sanity-drop sensors with missing GPS (should be none after ingestion cleanup)
    before = len(sensors)
    sensors = sensors.dropna(subset=["latitude", "longitude"])
    if len(sensors) < before:
        log.warning("Dropped %d sensors with missing GPS coordinates.", before - len(sensors))

    log.info(
        "Loaded %d unique sensors  |  avg hourly count across all: %.1f",
        len(sensors),
        sensors["avg_count"].mean(),
    )
    return sensors


# ---------------------------------------------------------------------------
# Step B: Build the Graph
# ---------------------------------------------------------------------------

def build_graph(sensors: pd.DataFrame, distance_threshold_m: float) -> nx.Graph:
    """
    Constructs an undirected NetworkX graph from sensor data.

    Node attributes:
        name        (str)   — sensor_name
        lat         (float) — GPS latitude
        lon         (float) — GPS longitude
        avg_count   (float) — average hourly pedestrian count

    Edge attributes:
        distance_m  (float) — great-circle distance between sensors in metres
        weight      (float) — average of the two connected sensors' avg_count
                              (proxy for pedestrian flow on that corridor)

    Args:
        sensors:              DataFrame from load_sensor_nodes().
        distance_threshold_m: Maximum distance (metres) for an edge to be drawn.

    Returns:
        Populated nx.Graph.
    """
    log.info("Building graph with distance threshold = %.0f m ...", distance_threshold_m)

    G = nx.Graph()

    # ---- Add nodes ----
    for _, row in sensors.iterrows():
        G.add_node(
            row["sensor_id"],
            name=row["sensor_name"],
            lat=float(row["latitude"]),
            lon=float(row["longitude"]),
            avg_count=round(float(row["avg_count"]), 2),
        )

    log.info("Added %d nodes.", G.number_of_nodes())

    # ---- Add edges ----
    # Compare every unique pair of sensors.
    # For N=100 sensors this is ~4,950 distance calculations — fast with geopy.
    node_list = list(sensors.itertuples(index=False))
    edge_count = 0

    for i in range(len(node_list)):
        for j in range(i + 1, len(node_list)):
            a = node_list[i]
            b = node_list[j]

            coord_a = (a.latitude, a.longitude)
            coord_b = (b.latitude, b.longitude)

            # Geodesic distance in metres (WGS-84 ellipsoid, accurate for city scale)
            dist_m = geodesic(coord_a, coord_b).meters

            if dist_m <= distance_threshold_m:
                # Edge weight = mean of the two sensors' average counts
                # This approximates the pedestrian flow that "uses" the corridor
                flow_weight = round((a.avg_count + b.avg_count) / 2.0, 2)

                G.add_edge(
                    a.sensor_id,
                    b.sensor_id,
                    distance_m=round(dist_m, 1),
                    weight=flow_weight,
                )
                edge_count += 1

    log.info("Added %d edges (distance ≤ %.0f m).", edge_count, distance_threshold_m)

    if edge_count == 0:
        log.warning(
            "No edges were created! Try increasing --threshold (currently %.0f m). "
            "The average inter-sensor distance in Melbourne CBD is ~300–600 m.",
            distance_threshold_m,
        )

    return G


# ---------------------------------------------------------------------------
# Step C: Export and Summarise
# ---------------------------------------------------------------------------

def export_graph(G: nx.Graph, output_path: str) -> None:
    """
    Saves the graph as a GraphML file compatible with Gephi, Cytoscape,
    and NetworkX.

    Args:
        G:           The NetworkX graph to export.
        output_path: Destination .graphml file path.
    """
    # GraphML requires all attribute values to be native Python types (not numpy).
    # Ensure node attributes are plain floats/strings.
    for node_id, attrs in G.nodes(data=True):
        for key, val in attrs.items():
            if hasattr(val, "item"):          # numpy scalar → Python scalar
                G.nodes[node_id][key] = val.item()

    nx.write_graphml(G, output_path)
    log.info("Graph exported → %s", output_path)


def print_summary(G: nx.Graph) -> None:
    """Prints a human-readable summary of the graph's key metrics."""
    edges = list(G.edges(data=True))
    weights    = [d["weight"]     for _, _, d in edges] if edges else [0]
    distances  = [d["distance_m"] for _, _, d in edges] if edges else [0]
    avg_counts = [d["avg_count"]  for _, d in G.nodes(data=True)]

    print("\n" + "=" * 60)
    print("  GRAPH CONSTRUCTION COMPLETE")
    print("=" * 60)
    print(f"  Nodes (sensors)      : {G.number_of_nodes()}")
    print(f"  Edges (corridors)    : {G.number_of_edges()}")
    print(f"  Connected components : {nx.number_connected_components(G)}")
    print()
    print(f"  Node avg_count  — mean : {sum(avg_counts)/len(avg_counts):.1f} peds/hr")
    print(f"  Node avg_count  — max  : {max(avg_counts):.1f} peds/hr")
    print()
    print(f"  Edge weight     — mean : {sum(weights)/len(weights):.1f} peds/hr")
    print(f"  Edge weight     — max  : {max(weights):.1f} peds/hr")
    print(f"  Edge weight     — min  : {min(weights):.1f} peds/hr")
    print()
    print(f"  Edge distance   — mean : {sum(distances)/len(distances):.0f} m")
    print(f"  Edge distance   — max  : {max(distances):.0f} m")
    print("=" * 60 + "\n")

    # List the top-5 busiest nodes for a quick sanity check
    top_nodes = sorted(
        G.nodes(data=True),
        key=lambda x: x[1].get("avg_count", 0),
        reverse=True,
    )[:5]

    print("  Top-5 busiest sensors:")
    print(f"  {'Sensor ID':<12} {'Name':<18} {'Avg Count':>12}")
    print("  " + "-" * 44)
    for node_id, attrs in top_nodes:
        print(f"  {node_id:<12} {attrs.get('name','?'):<18} {attrs.get('avg_count',0):>12.1f}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Melbourne Pedestrian Graph Builder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", type=str, default=DEFAULT_INPUT,
        help=f"Merged CSV from data_ingestion.py (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help=(
            f"Maximum distance in metres between two sensors for an edge to be drawn "
            f"(default: {DEFAULT_THRESHOLD} m). Increase if graph has too few edges."
        ),
    )
    parser.add_argument(
        "--output", type=str, default=DEFAULT_OUTPUT,
        help=f"Output GraphML filename (default: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # A. Load sensor data from CSV
    sensors = load_sensor_nodes(args.input)

    # B. Build spatial graph
    G = build_graph(sensors, distance_threshold_m=args.threshold)

    # C. Export
    export_graph(G, args.output)

    # D. Summary
    print_summary(G)


if __name__ == "__main__":
    main()
