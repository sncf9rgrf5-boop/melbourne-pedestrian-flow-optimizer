# Melbourne Pedestrian Flow Optimizer

A data pipeline that pulls live pedestrian sensor data from the City of Melbourne's open API, models the sensor network as a spatial graph, identifies congestion bottlenecks, and uses simulated annealing to recommend corridor rerouting strategies that reduce network-wide flow variance.

## Results

- 20.6% reduction in pedestrian flow variance across the network
- 24 of 94 sensors identified as congested (above 464 peds/hr)
- 67 donor corridors redistributed to 34 underutilized receiver corridors
- 2 structural bottleneck nodes protected from rerouting (EntPark1671_T, Signal1647_T)

## Methodology

### 1. Data Ingestion
Live data is pulled from two City of Melbourne Open Data API endpoints and merged on sensor ID, producing a unified dataset of hourly pedestrian counts with GPS coordinates for each sensor.

### 2. Graph Construction
Each sensor becomes a node with attributes including average hourly count, GPS coordinates, and sensor name. Edges are drawn between geographically adjacent sensors within a configurable distance threshold (default 400m), weighted by average pedestrian flow.

### 3. Flow Analysis
Betweenness centrality is computed across the graph to identify structural bottlenecks, sensors that bridge critical paths regardless of their own traffic volume. Nodes are flagged as congested above the 75th percentile threshold and edges as underutilized below the 25th percentile threshold.

### 4. Optimization
A simulated annealing optimizer redistributes flow from congested corridors to underutilized parallel paths. The objective function minimizes variance of pedestrian flow across all edges. Structural bottleneck nodes (centrality above 0.15) are fully protected from rerouting. Total network flow is conserved across all iterations.

### 5. Visualization
An interactive Folium map renders the sensor network on Melbourne's street grid with color-coded congestion levels, bottleneck markers, and toggleable pre/post optimization edge layers.

## Project Structure


data_ingestion.py        # Pulls and merges Melbourne Open Data API endpoints
graph_builder.py         # Constructs spatial graph from merged sensor data
flow_analyzer.py         # Computes centrality, flags congestion and underutilization
optimizer.py             # Simulated annealing rerouting optimizer
visualizer.py            # Generates interactive Folium map




## How to Run

Install dependencies:
```bash
pip install requests pandas networkx geopy folium branca matplotlib numpy
```

Run the pipeline in order:
```bash
python data_ingestion.py
python graph_builder.py
python flow_analyzer.py
python optimizer.py
python visualizer.py
```

Each script produces output files consumed by the next. Open `melbourne_flow_map.html` in a browser to explore the results interactively.

## Configuration

Each module accepts CLI arguments for custom thresholds:
```bash
python data_ingestion.py --year 2023
python graph_builder.py --distance-threshold 400
python flow_analyzer.py --congestion-pct 75 --underutil-pct 25
python optimizer.py --steps-per-temp 100 --penalty-lambda 5000 --seed 123
```

## Data Source

City of Melbourne Pedestrian Counting System
https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-monthly-counts-per-hour/

Sensor locations:
https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-sensor-locations/

## Tech Stack

- `requests` / `pandas` — data ingestion and processing
- `networkx` — spatial graph construction and centrality analysis
- `geopy` — GPS distance calculations
- `numpy` / `math` — simulated annealing optimization
- `folium` / `branca` — interactive map visualization
- `matplotlib` — flow distribution histogram
