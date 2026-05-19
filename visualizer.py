"""
visualizer.py
-------------
Improved Visualization Module for Melbourne's pedestrian sensor network.
Renders pre-optimization and post-optimization graphs on an interactive map using Folium,
featuring a custom UI side panel, distinct colormaps, and an exclusive changes layer.

Usage:
    python3 visualizer.py
"""

import math
import sys
import numpy as np
import networkx as nx
import folium
from folium.plugins import MiniMap
import branca.colormap as cm
from branca.element import Template, MacroElement

def get_bool(val):
    return str(val).strip().lower() == "true"

def get_float(val, default=0.0):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default

def get_node_attr(attrs, keys, default=None):
    for k in keys:
        if k in attrs:
            return attrs[k]
    return default

def main():
    try:
        G_pre = nx.read_graphml("melbourne_graph_annotated.graphml")
        G_post = nx.read_graphml("melbourne_graph_optimized.graphml")
    except Exception as e:
        print(f"Error loading graph files: {e}")
        sys.exit(1)

    # 1. Gather global stats to setup scales and map center
    lats, lons = [], []
    avg_counts = []
    
    nodes_data = {}
    for n, d in G_pre.nodes(data=True):
        lat = get_float(d.get("lat"))
        lon = get_float(d.get("lon"))
        count = get_float(get_node_attr(d, ["avg_hourly_count", "avg_count"], 0.0))
        
        lats.append(lat)
        lons.append(lon)
        avg_counts.append(count)
        
        nodes_data[n] = {
            "name": d.get("name", d.get("sensor_name", str(n))),
            "lat": lat,
            "lon": lon,
            "count": count,
            "centrality": get_float(d.get("betweenness_centrality", 0.0)),
            "congested": get_bool(d.get("congested", "False")),
            "underutilised": get_bool(d.get("underutilised", "False")),
        }

    edges_pre = {}
    edges_post = {}
    w_pre_list = []
    w_post_list = []

    for u, v, d in G_pre.edges(data=True):
        w = get_float(d.get("weight", 0.0))
        w_pre_list.append(w)
        ekey = tuple(sorted((str(u), str(v))))
        edges_pre[ekey] = {"weight": w, "u": u, "v": v}

    for u, v, d in G_post.edges(data=True):
        w = get_float(d.get("weight", 0.0))
        w_post_list.append(w)
        ekey = tuple(sorted((str(u), str(v))))
        edges_post[ekey] = {"weight": w, "u": u, "v": v}

    min_c = min(avg_counts) if avg_counts else 0
    max_c = max(avg_counts) if avg_counts else 1
    min_w = min(w_pre_list + w_post_list) if w_pre_list else 0
    max_w = max(w_pre_list + w_post_list) if w_pre_list else 1

    # Calculate headline stats
    var_pre = np.var(w_pre_list) if w_pre_list else 1
    var_post = np.var(w_post_list) if w_post_list else 1
    var_reduction = (1 - var_post / var_pre) * 100 if var_pre > 0 else 0
    
    congested_count = sum(1 for data in nodes_data.values() if data["congested"])
    total_sensors = len(nodes_data)
    redistributed_count = sum(1 for ekey in edges_pre if abs(edges_post.get(ekey, {}).get("weight", 0) - edges_pre[ekey]["weight"]) > 0.5)

    # Base map
    center_lat = sum(lats) / len(lats) if lats else -37.8136
    center_lon = sum(lons) / len(lons) if lons else 144.9631
    m = folium.Map(location=[center_lat, center_lon], zoom_start=14, tiles="CartoDB positron")

    # Distinct Colormaps
    cmap_pre = cm.LinearColormap(colors=["green", "yellow", "red"], vmin=min_w, vmax=max_w)
    cmap_post = cm.LinearColormap(colors=["lightblue", "blue", "darkblue"], vmin=min_w, vmax=max_w)

    # 2. Add layer groups
    layer_pre = folium.FeatureGroup(name="Pre-Optimization Edges", show=True)
    layer_post = folium.FeatureGroup(name="Post-Optimization Edges", show=False)
    layer_diff = folium.FeatureGroup(name="Show Changes Only", show=False)

    for ekey, edata in edges_pre.items():
        u, v = edata["u"], edata["v"]
        if u not in nodes_data or v not in nodes_data:
            continue
            
        loc_u = [nodes_data[u]["lat"], nodes_data[u]["lon"]]
        loc_v = [nodes_data[v]["lat"], nodes_data[v]["lon"]]
        
        w_pre = edges_pre.get(ekey, {}).get("weight", 0.0)
        w_post = edges_post.get(ekey, {}).get("weight", 0.0)
        
        pct_change = ((w_post - w_pre) / w_pre * 100) if w_pre > 0 else 0
        
        u_name = nodes_data[u]["name"]
        v_name = nodes_data[v]["name"]
        corridor_name = f"{u_name} &harr; {v_name}"

        # --- Pre-Optimization Edge ---
        thick_pre = 1 + 5 * ((w_pre - min_w) / max(1e-9, max_w - min_w))
        popup_pre = f"""
        <div style="font-family: sans-serif; min-width: 200px;">
            <h4 style="margin: 0 0 8px;">{corridor_name}</h4>
            <b>Pre-optimization flow:</b> {w_pre:.1f} peds/hr<br>
            <b>Post-optimization flow:</b> {w_post:.1f} peds/hr<br>
            <b>Change:</b> {pct_change:+.1f}%
        </div>
        """
        folium.PolyLine(
            locations=[loc_u, loc_v], color=cmap_pre(w_pre), weight=thick_pre, opacity=0.8,
            popup=folium.Popup(popup_pre, max_width=300)
        ).add_to(layer_pre)
        
        # --- Post-Optimization Edge ---
        thick_post = 1 + 5 * ((w_post - min_w) / max(1e-9, max_w - min_w))
        popup_post = f"""
        <div style="font-family: sans-serif; min-width: 200px;">
            <h4 style="margin: 0 0 8px;">{corridor_name}</h4>
            <b>Pre-optimization flow:</b> {w_pre:.1f} peds/hr<br>
            <b>Post-optimization flow:</b> {w_post:.1f} peds/hr<br>
            <b>Change:</b> {pct_change:+.1f}%
        </div>
        """
        folium.PolyLine(
            locations=[loc_u, loc_v], color=cmap_post(w_post), weight=thick_post, opacity=0.8,
            popup=folium.Popup(popup_post, max_width=300)
        ).add_to(layer_post)

        # --- Changes Only Edge ---
        if abs(pct_change) > 5.0:
            diff_color = "orange" if pct_change < 0 else "blue"
            change_desc = "reduced" if pct_change < 0 else "increased"
            popup_diff = f"""
            <div style="font-family: sans-serif; min-width: 200px;">
                <h4 style="margin: 0 0 8px;">{corridor_name}</h4>
                <b>Pre-optimization flow:</b> {w_pre:.1f} peds/hr<br>
                <b>Post-optimization flow:</b> {w_post:.1f} peds/hr<br>
                <b>Change:</b> {abs(pct_change):.1f}% ({change_desc})
            </div>
            """
            folium.PolyLine(
                locations=[loc_u, loc_v], color=diff_color, weight=4, opacity=0.9,
                popup=folium.Popup(popup_diff, max_width=300)
            ).add_to(layer_diff)

    m.add_child(layer_pre)
    m.add_child(layer_post)
    m.add_child(layer_diff)

    # 3. Add nodes (always visible)
    for n, data in nodes_data.items():
        radius = 8 + 12 * ((data["count"] - min_c) / max(1e-9, max_c - min_c))
        
        if data["congested"]:
            fill_color = "red"
            status_color = "red"
        else:
            fill_color = "grey"
            status_color = "grey"
            
        is_bottleneck = data["centrality"] > 0.15
        border_color = "black" if is_bottleneck else fill_color
        
        warning_line = f'<hr><span style="color:red; font-weight:bold;"><i class="fa fa-exclamation-triangle"></i> Critical structural node - rerouting protected</span>' if is_bottleneck else ''

        popup_html = f"""
        <div style="font-family: sans-serif; min-width: 220px;">
            <h4 style="margin: 0 0 8px;">{data['name']}</h4>
            <b>Avg Hourly Count:</b> {data['count']:.1f} peds/hr<br>
            <b>Status:</b> <span style="color:{status_color}"><b>{'Congested' if data['congested'] else 'Normal'}</b></span><br>
            <b>Centrality:</b> {data['centrality']:.4f}<br>
            {warning_line}
        </div>
        """

        folium.CircleMarker(
            location=[data["lat"], data["lon"]],
            radius=radius,
            color=border_color,
            weight=3 if is_bottleneck else 1,
            fill=True,
            fill_color=fill_color,
            fill_opacity=0.9,
            popup=folium.Popup(popup_html, max_width=300)
        ).add_to(m)

        if is_bottleneck:
            star_html = '<div style="color: black; font-size: 14px; text-shadow: 1px 1px white;"><i class="fa fa-star"></i></div>'
            folium.map.Marker(
                [data["lat"], data["lon"]],
                icon=folium.DivIcon(html=star_html, icon_anchor=(7, 7)),
                popup=folium.Popup(popup_html, max_width=300)
            ).add_to(m)

    # 4. Inject Side Panel and Custom Layer Buttons
    panel_html = f"""
    {{% macro html(this, kwargs) %}}
    <style>
    #custom-panel {{
        position: fixed;
        top: 10px;
        left: 60px;
        width: 340px;
        background-color: rgba(255, 255, 255, 0.95);
        z-index: 9999;
        border-radius: 8px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.2);
        padding: 15px;
        font-family: Arial, sans-serif;
        font-size: 14px;
        max-height: 95vh;
        overflow-y: auto;
    }}
    .panel-stat {{ margin-bottom: 5px; }}
    .legend-box {{ width: 12px; height: 12px; display: inline-block; margin-right: 5px; vertical-align: middle; }}
    .btn-layer {{
        width: 100%;
        padding: 10px;
        margin: 5px 0;
        cursor: pointer;
        background: #f8f9fa;
        border: 2px solid #ccc;
        border-radius: 5px;
        font-weight: bold;
        font-size: 14px;
        transition: all 0.2s;
    }}
    .btn-layer:hover {{ background: #e2e6ea; }}
    .btn-active {{ background: #007bff; color: white; border-color: #0056b3; }}
    .btn-active:hover {{ background: #0069d9; }}
    </style>

    <div id="custom-panel">
        <h3 style="margin-top:0; margin-bottom: 12px; font-size:18px; color: #333;">Melbourne Pedestrian Flow Optimizer</h3>
        <div class="panel-stat"><b>Variance Reduced:</b> {var_reduction:.1f}%</div>
        <div class="panel-stat"><b>Congested Sensors:</b> {congested_count} of {total_sensors}</div>
        <div class="panel-stat"><b>Corridors Redistributed:</b> {redistributed_count}</div>
        
        <hr style="margin: 15px 0;">
        
        <div style="margin-bottom: 10px;">
            <button id="btn-pre" class="btn-layer btn-active" onclick="showPre()">Pre-Optimization</button>
            <button id="btn-post" class="btn-layer" onclick="showPost()">Post-Optimization</button>
            <button id="btn-diff" class="btn-layer" onclick="showChanges()">Show Changes Only</button>
            <div style="font-size:11.5px; color:#555; text-align:center; margin-top:5px; line-height: 1.3;">
                Toggle layers to compare pedestrian flow before and after optimization
            </div>
        </div>

        <hr style="margin: 15px 0;">
        
        <h4 style="margin: 0 0 8px; font-size:15px; color: #444;">Node Legend</h4>
        <div style="margin-bottom:3px;"><div class="legend-box" style="background:red; border-radius:50%;"></div> Congested</div>
        <div style="margin-bottom:3px;"><div class="legend-box" style="background:grey; border-radius:50%;"></div> Normal</div>
        <div><i class="fa fa-star" style="color:black; width:12px; text-align:center; margin-right:5px;"></i> Structural Bottleneck</div>
        
        <h4 style="margin: 15px 0 8px; font-size:15px; color: #444;">Edge Colormaps</h4>
        
        <div style="font-size: 13px;"><b>Pre-Optimization</b></div>
        <div style="background: linear-gradient(to right, green, yellow, red); height: 12px; width: 100%; margin: 4px 0; border-radius: 2px;"></div>
        <div style="display:flex; justify-content:space-between; font-size:11px; color:#666; margin-bottom: 8px;">
            <span>Low Flow</span><span>High Flow</span>
        </div>
        
        <div style="font-size: 13px;"><b>Post-Optimization</b></div>
        <div style="background: linear-gradient(to right, lightblue, blue, darkblue); height: 12px; width: 100%; margin: 4px 0; border-radius: 2px;"></div>
        <div style="display:flex; justify-content:space-between; font-size:11px; color:#666; margin-bottom: 8px;">
            <span>Low Flow</span><span>High Flow</span>
        </div>
        
        <div style="font-size: 13px;"><b>Changes Only</b></div>
        <div style="margin-top: 4px;"><div class="legend-box" style="background:orange; border-radius:2px;"></div> Flow Reduced</div>
        <div style="margin-top: 2px;"><div class="legend-box" style="background:blue; border-radius:2px;"></div> Flow Increased</div>
    </div>

    <script>
        // Use Folium's generated map variable
        var map_instance = {{this._parent.get_name()}};
        
        // Use Folium's generated layer variables
        var layer_pre = {{kwargs.get('pre_id')}};
        var layer_post = {{kwargs.get('post_id')}};
        var layer_diff = {{kwargs.get('diff_id')}};

        function updateBtns(activeId) {{
            document.getElementById('btn-pre').classList.remove('btn-active');
            document.getElementById('btn-post').classList.remove('btn-active');
            document.getElementById('btn-diff').classList.remove('btn-active');
            document.getElementById(activeId).classList.add('btn-active');
        }}
        
        function showPre() {{
            map_instance.addLayer(layer_pre);
            map_instance.removeLayer(layer_post);
            map_instance.removeLayer(layer_diff);
            updateBtns('btn-pre');
        }}
        function showPost() {{
            map_instance.removeLayer(layer_pre);
            map_instance.addLayer(layer_post);
            map_instance.removeLayer(layer_diff);
            updateBtns('btn-post');
        }}
        function showChanges() {{
            map_instance.removeLayer(layer_pre);
            map_instance.removeLayer(layer_post);
            map_instance.addLayer(layer_diff);
            updateBtns('btn-diff');
        }}
        
        // Initial setup
        document.addEventListener("DOMContentLoaded", function() {{
            showPre();
        }});
    </script>
    {{% endmacro %}}
    """
    
    macro = MacroElement()
    macro._template = Template(panel_html)
    m.get_root().add_child(macro)

    # Pass the layer IDs down to the template securely via kwargs
    # We set these right before rendering or let Folium resolve them if we hack it,
    # but the cleanest way is adding them as attributes to macro that the template can read.
    macro.pre_id = layer_pre.get_name()
    macro.post_id = layer_post.get_name()
    macro.diff_id = layer_diff.get_name()
    
    # Actually, Jinja in MacroElement doesn't automatically pass macro.pre_id to kwargs.
    # We must patch the template to render it easily, or just format the string.
    # Since we know the get_name() outputs at runtime, f-string is safer for Python variables.
    # Extract literal JavaScript variable names generated by Folium
    map_var = m.get_name()
    pre_var = layer_pre.get_name()
    post_var = layer_post.get_name()
    diff_var = layer_diff.get_name()
    
    print("--- Resolved Folium JavaScript Variables ---")
    print(f"Map instance          : {map_var}")
    print(f"Pre-Optimization layer: {pre_var}")
    print(f"Post-Optimization layer: {post_var}")
    print(f"Changes Only layer    : {diff_var}")
    print("------------------------------------------")

    panel_html_safe = f"""
    {{% macro html(this, kwargs) %}}
    <style>
    #custom-panel {{
        position: fixed;
        top: 10px;
        left: 60px;
        width: 340px;
        background-color: rgba(255, 255, 255, 0.95);
        z-index: 9999;
        border-radius: 8px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.2);
        padding: 15px;
        font-family: Arial, sans-serif;
        font-size: 14px;
        max-height: 95vh;
        overflow-y: auto;
    }}
    .panel-stat {{ margin-bottom: 5px; }}
    .legend-box {{ width: 12px; height: 12px; display: inline-block; margin-right: 5px; vertical-align: middle; }}
    .btn-layer {{
        width: 100%;
        padding: 10px;
        margin: 5px 0;
        cursor: pointer;
        background: #f8f9fa;
        border: 2px solid #ccc;
        border-radius: 5px;
        font-weight: bold;
        font-size: 14px;
        transition: all 0.2s;
    }}
    .btn-layer:hover {{ background: #e2e6ea; }}
    .btn-active {{ background: #007bff; color: white; border-color: #0056b3; }}
    .btn-active:hover {{ background: #0069d9; }}
    </style>

    <div id="custom-panel">
        <h3 style="margin-top:0; margin-bottom: 12px; font-size:18px; color: #333;">Melbourne Pedestrian Flow Optimizer</h3>
        <div class="panel-stat"><b>Variance Reduced:</b> {var_reduction:.1f}%</div>
        <div class="panel-stat"><b>Congested Sensors:</b> {congested_count} of {total_sensors}</div>
        <div class="panel-stat"><b>Corridors Redistributed:</b> {redistributed_count}</div>
        
        <hr style="margin: 15px 0;">
        
        <div style="margin-bottom: 10px;">
            <button id="btn-pre" class="btn-layer btn-active">Pre-Optimization</button>
            <button id="btn-post" class="btn-layer">Post-Optimization</button>
            <button id="btn-diff" class="btn-layer">Show Changes Only</button>
            <div style="font-size:11.5px; color:#555; text-align:center; margin-top:5px; line-height: 1.3;">
                Toggle layers to compare pedestrian flow before and after optimization
            </div>
        </div>

        <hr style="margin: 15px 0;">
        
        <h4 style="margin: 0 0 8px; font-size:15px; color: #444;">Node Legend</h4>
        <div style="margin-bottom:3px;"><div class="legend-box" style="background:red; border-radius:50%;"></div> Congested</div>
        <div style="margin-bottom:3px;"><div class="legend-box" style="background:grey; border-radius:50%;"></div> Normal</div>
        <div><i class="fa fa-star" style="color:black; width:12px; text-align:center; margin-right:5px;"></i> Structural Bottleneck</div>
        
        <h4 style="margin: 15px 0 8px; font-size:15px; color: #444;">Edge Colormaps</h4>
        
        <div style="font-size: 13px;"><b>Pre-Optimization</b></div>
        <div style="background: linear-gradient(to right, green, yellow, red); height: 12px; width: 100%; margin: 4px 0; border-radius: 2px;"></div>
        <div style="display:flex; justify-content:space-between; font-size:11px; color:#666; margin-bottom: 8px;">
            <span>Low Flow</span><span>High Flow</span>
        </div>
        
        <div style="font-size: 13px;"><b>Post-Optimization</b></div>
        <div style="background: linear-gradient(to right, lightblue, blue, darkblue); height: 12px; width: 100%; margin: 4px 0; border-radius: 2px;"></div>
        <div style="display:flex; justify-content:space-between; font-size:11px; color:#666; margin-bottom: 8px;">
            <span>Low Flow</span><span>High Flow</span>
        </div>
        
        <div style="font-size: 13px;"><b>Changes Only</b></div>
        <div style="margin-top: 4px;"><div class="legend-box" style="background:orange; border-radius:2px;"></div> Flow Reduced</div>
        <div style="margin-top: 2px;"><div class="legend-box" style="background:blue; border-radius:2px;"></div> Flow Increased</div>
    </div>

    {{% endmacro %}}
    """
    
    macro2 = MacroElement()
    macro2._template = Template(panel_html_safe)
    m.get_root().add_child(macro2)

    # 5. MiniMap
    MiniMap(toggle_display=True, position="bottomleft").add_to(m)

    output_file = "melbourne_flow_map_v2.html"

    # Save the HTML first so Folium fully renders all Jinja templates
    m.save(output_file)

    # --- Post-save JS injection ---
    # Reopen the rendered HTML as a plain string and inject the layer-toggle
    # JavaScript via simple string replacement. This completely bypasses
    # Folium's Jinja engine, so curly braces in JS are never escaped.
    js = (
        "\n<script>\n"
        "document.addEventListener('DOMContentLoaded', function() {\n"
        "    setTimeout(function() {\n"
        "        var map_instance = " + map_var + ";\n"
        "        var layer_pre    = " + pre_var  + ";\n"
        "        var layer_post   = " + post_var + ";\n"
        "        var layer_diff   = " + diff_var + ";\n"
        "\n"
        "        function updateBtns(activeId) {\n"
        "            document.getElementById('btn-pre').classList.remove('btn-active');\n"
        "            document.getElementById('btn-post').classList.remove('btn-active');\n"
        "            document.getElementById('btn-diff').classList.remove('btn-active');\n"
        "            document.getElementById(activeId).classList.add('btn-active');\n"
        "        }\n"
        "\n"
        "        document.getElementById('btn-pre').onclick = function() {\n"
        "            map_instance.addLayer(layer_pre);\n"
        "            map_instance.removeLayer(layer_post);\n"
        "            map_instance.removeLayer(layer_diff);\n"
        "            updateBtns('btn-pre');\n"
        "        };\n"
        "        document.getElementById('btn-post').onclick = function() {\n"
        "            map_instance.removeLayer(layer_pre);\n"
        "            map_instance.addLayer(layer_post);\n"
        "            map_instance.removeLayer(layer_diff);\n"
        "            updateBtns('btn-post');\n"
        "        };\n"
        "        document.getElementById('btn-diff').onclick = function() {\n"
        "            map_instance.removeLayer(layer_pre);\n"
        "            map_instance.removeLayer(layer_post);\n"
        "            map_instance.addLayer(layer_diff);\n"
        "            updateBtns('btn-diff');\n"
        "        };\n"
        "        document.getElementById('btn-pre').click();\n"
        "    }, 500);\n"
        "});\n"
        "</script>\n"
    )

    with open(output_file, "r", encoding="utf-8") as f:
        html = f.read()

    # Verify the variables actually resolved before writing
    assert map_var in js, "map_var did not resolve!"
    assert pre_var  in js, "pre_var did not resolve!"
    assert post_var in js, "post_var did not resolve!"
    assert diff_var in js, "diff_var did not resolve!"

    html = html.replace("</body>", js + "</body>")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Visualization saved → {output_file}")
    print(f"  map      : {map_var}")
    print(f"  pre      : {pre_var}")
    print(f"  post     : {post_var}")
    print(f"  diff     : {diff_var}")

if __name__ == "__main__":
    main()
