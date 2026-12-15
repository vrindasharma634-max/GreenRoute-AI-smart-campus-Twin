"""
GreenRoute AI - Accessibility & Disruption-Aware Campus Route Engine (Dijkstra & A*)

Computes campus routes across the digital twin graph using:
- Live ML-predicted congestion & safety risk scores
- Active SQLite pathway disruptions (Blocked / Maintenance / Crowded / Unsafe)
- Accessibility geometry (stairs vs step-free ramps, obstacles, width)
- Preferences: fastest, less_crowded, safer, accessible, balanced (plus legacy shortest)
"""

import heapq
import json
from typing import Any

from backend.database.db import get_db
from backend.services.live_engine import get_active_campus_context
from backend.services.ml_service import get_latest_campus_road_states, get_predictor
from config import Config
from ml.campus_network import NODES, haversine_meters

HARD_BLOCK_TYPES = {"Blocked", "Under Maintenance", "Temporarily Closed"}


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    keys = ("distance", "congestion", "risk", "pedestrian_conflict")
    raw = {k: max(0.0, float(weights.get(k, Config.DEFAULT_ROUTE_WEIGHTS[k]))) for k in keys}
    total = sum(raw.values())
    if total <= 0:
        return dict(Config.DEFAULT_ROUTE_WEIGHTS)
    return {k: round(v / total, 4) for k, v in raw.items()}


def get_configured_route_weights() -> dict[str, float]:
    db = get_db()
    row = db.execute("SELECT value FROM app_settings WHERE key = 'route_weights'").fetchone()
    if row:
        try:
            return _normalize_weights(json.loads(row["value"]))
        except (ValueError, TypeError):
            pass
    return dict(Config.DEFAULT_ROUTE_WEIGHTS)


def _edge_cost(
    edge: dict,
    weights: dict[str, float],
    max_dist: float,
    accessible_only: bool = False,
) -> float:
    d_norm = edge["distance_m"] / max(1.0, max_dist)
    c_norm = edge["ml_congestion_score"] / 100.0
    r_norm = edge["ml_risk_score"] / 100.0
    acc = max(0.45, float(edge["accessibility_score"]))
    p_norm = min(1.0, float(edge["pedestrian_zone"]) * (edge["current_state"]["pedestrian_count"] / 180.0)) / acc

    cost = (
        weights["distance"] * d_norm
        + weights["congestion"] * c_norm
        + weights["risk"] * r_norm
        + weights["pedestrian_conflict"] * p_norm
    )

    # Disruption penalty for soft disruptions (Crowded / Unsafe)
    dis = edge.get("active_disruption")
    if dis and dis.get("disruption_type") in ("Crowded", "Unsafe"):
        cost *= 1.45

    # Heavy penalty for stairs/no-ramp in accessibility mode
    if accessible_only and (edge.get("has_stairs") or not edge.get("has_ramp", True)):
        cost += 4.0

    return max(0.001, float(cost))


def _shortest_path(
    adj: dict[str, list[dict]],
    start_node: str,
    end_node: str,
    weights: dict[str, float],
    max_dist: float,
    algorithm: str = "dijkstra",
    accessible_only: bool = False,
    blocked_ids: set[str] | None = None,
    active_nodes: dict | None = None,
) -> tuple[list[dict], float]:
    nodes_map = active_nodes or NODES
    target = nodes_map[end_node]
    blocked = blocked_ids or set()

    def heuristic(node_id: str) -> float:
        if algorithm != "astar":
            return 0.0
        cur = nodes_map[node_id]
        straight_m = haversine_meters(cur["lat"], cur["lng"], target["lat"], target["lng"])
        return weights["distance"] * (straight_m / max(1.0, max_dist))

    pq: list[tuple[float, float, str, list[dict]]] = [(heuristic(start_node), 0.0, start_node, [])]
    best_g: dict[str, float] = {start_node: 0.0}

    while pq:
        _, g_score, u, path_edges = heapq.heappop(pq)
        if u == end_node:
            return path_edges, g_score
        if g_score > best_g.get(u, float("inf")) + 1e-9:
            continue

        for item in adj.get(u, []):
            edge = item["edge"]
            if edge["road_id"] in blocked:
                continue
            v = item["next_node"]
            step_cost = _edge_cost(edge, weights, max_dist, accessible_only=accessible_only)
            new_g = g_score + step_cost
            if new_g < best_g.get(v, float("inf")):
                best_g[v] = new_g
                f_score = new_g + heuristic(v)
                heapq.heappush(pq, (f_score, new_g, v, path_edges + [item]))

    return [], float("inf")


def _build_route_summary(
    route_key: str,
    route_name: str,
    path_items: list[dict],
    total_cost: float,
    weights: dict[str, float],
    start_node: str,
    active_nodes: dict | None = None,
) -> dict[str, Any]:
    if not path_items:
        return {}

    nodes_map = active_nodes or NODES
    total_dist = sum(item["edge"]["distance_m"] for item in path_items)
    total_time_min = 0.0
    total_walk_min = 0.0
    weighted_cong = 0.0
    weighted_risk = 0.0
    any_stairs = False
    all_ramps = True
    obstacles = []
    disruptions = []

    coords = [[nodes_map[start_node]["lat"], nodes_map[start_node]["lng"]]]
    node_sequence = [{"node_id": start_node, "name": nodes_map[start_node]["name"]}]
    segments = []

    for item in path_items:
        edge = item["edge"]
        nxt = item["next_node"]
        dist = float(edge["distance_m"])
        eff_speed = max(6.0, float(edge["effective_speed_kmh"]))
        seg_time = (dist / 1000.0) / eff_speed * 60.0

        # Simulated walking speed: 4.7 km/h reduced up to 35% by pedestrian crowd density
        crowd_drag = 1.0 - min(0.35, (edge["current_state"]["pedestrian_count"] / 250.0) * 0.35)
        walk_kmh = max(2.6, 4.7 * crowd_drag)
        seg_walk = (dist / 1000.0) / walk_kmh * 60.0

        total_time_min += seg_time
        total_walk_min += seg_walk
        weighted_cong += dist * edge["ml_congestion_score"]
        weighted_risk += dist * edge["ml_risk_score"]

        if edge.get("has_stairs"):
            any_stairs = True
        if not edge.get("has_ramp", True):
            all_ramps = False
        if edge.get("known_obstacles") and edge["known_obstacles"] != "None":
            obstacles.append(f"{edge['road_name']}: {edge['known_obstacles']}")
        if edge.get("active_disruption"):
            disruptions.append(f"{edge['road_name']} ({edge['active_disruption']['disruption_type']})")

        edge_coords = edge.get("coordinates") or [[nodes_map[nxt]["lat"], nodes_map[nxt]["lng"]]]
        if item["from_node"] == edge["from_node"]:
            seg_pts = edge_coords[1:] if len(edge_coords) > 1 else edge_coords
        else:
            rev = list(reversed(edge_coords))
            seg_pts = rev[1:] if len(rev) > 1 else rev
        coords.extend(seg_pts)
        node_sequence.append({"node_id": nxt, "name": nodes_map[nxt]["name"]})
        segments.append(
            {
                "road_id": edge["road_id"],
                "road_name": edge["road_name"],
                "pathway_mode": edge.get("pathway_mode", "shared_corridor"),
                "from_node": item["from_node"],
                "to_node": nxt,
                "distance_m": round(dist, 1),
                "walking_time_min": round(seg_walk, 1),
                "congestion_score": round(edge["ml_congestion_score"], 1),
                "traffic_level": edge["ml_traffic_level"],
                "risk_score": round(edge["ml_risk_score"], 1),
                "risk_level": edge["ml_risk_level"],
                "has_stairs": bool(edge.get("has_stairs", False)),
                "has_ramp": bool(edge.get("has_ramp", True)),
                "effective_speed_kmh": round(eff_speed, 1),
            }
        )

    avg_cong = weighted_cong / max(1.0, total_dist)
    avg_risk = weighted_risk / max(1.0, total_dist)
    avg_acc = sum(float(i["edge"]["accessibility_score"]) * float(i["edge"]["distance_m"]) for i in path_items) / max(1.0, total_dist)

    crowd_lbl = "Overcrowded" if avg_cong >= 74 else ("Crowded" if avg_cong >= 52 else ("Moderate" if avg_cong >= 32 else "Low"))
    acc_badge = "Step-Free & Ramp" if (not any_stairs and all_ramps) else "Contains Stairs"

    return {
        "route_key": route_key,
        "route_name": route_name,
        "distance_m": round(total_dist, 1),
        "estimated_time_min": round(total_time_min, 2),
        "walking_time_min": round(total_walk_min, 1),
        "time_label": "Estimated (Simulated)",
        "congestion_score": round(avg_cong, 2),
        "crowd_level": crowd_lbl,
        "risk_score": round(avg_risk, 2),
        "accessibility_score": round(avg_acc, 2),
        "accessibility_badge": acc_badge,
        "has_stairs": any_stairs,
        "has_ramp": all_ramps,
        "obstacles": obstacles,
        "disruption_notes": disruptions,
        "route_cost": round(total_cost, 4),
        "weights_used": weights,
        "node_sequence": node_sequence,
        "segments": segments,
        "coordinates": coords,
    }


def optimize_campus_routes(
    start_node: str,
    end_node: str,
    preference: str = "balanced",
    algorithm: str = "dijkstra",
    hour: int | None = None,
    weather: str | None = None,
    custom_weights: dict[str, float] | None = None,
    accessible_only: bool = False,
    ignore_disruptions: bool = False,
    extra_blocked_roads: set[str] | None = None,
) -> dict[str, Any]:
    """
    Compute campus routes using live ML edge scores, active disruptions, and
    accessibility geometry. Always returns at least Shortest/Fastest, Safer,
    and Recommended Balanced routes (plus Accessible route when requested).
    """
    if start_node not in NODES or end_node not in NODES:
        raise ValueError("Invalid start or destination campus node.")
    if start_node == end_node:
        raise ValueError("Start and destination must be different intersections.")

    roads = get_latest_campus_road_states(hour_filter=hour)
    predictor = get_predictor()

    blocked_ids: set[str] = set(extra_blocked_roads or set())
    active_disruptions_summary = []

    for r in roads:
        if ignore_disruptions:
            r["active_disruption"] = None
        else:
            dis = r.get("active_disruption")
            if dis:
                active_disruptions_summary.append(dis)
                if dis["disruption_type"] in HARD_BLOCK_TYPES:
                    blocked_ids.add(r["road_id"])

        st = dict(r["current_state"])
        if weather:
            st["weather"] = weather
            vis_map = {"Clear": 950, "Cloudy": 780, "Light Rain": 500, "Heavy Rain": 240, "Fog": 180}
            st["visibility"] = vis_map.get(weather, st["visibility"])
        if hour is not None:
            st["hour"] = hour

        payload = {
            "road_id": r["road_id"],
            "vehicle_count": st["vehicle_count"],
            "pedestrian_count": st["pedestrian_count"],
            "average_speed": st["average_speed"],
            "occupancy": st["occupancy"],
            "weather": st["weather"],
            "visibility": st["visibility"],
            "hour": st["hour"],
            "day_of_week": st["day_of_week"],
            "historical_avg_occupancy": st["occupancy"],
        }
        t_pred = predictor.predict_traffic(payload, include_shap=False)
        r_pred = predictor.predict_risk(payload, include_shap=False)

        r["current_state"] = st
        r["ml_congestion_score"] = t_pred["congestion_score"]
        r["ml_traffic_level"] = t_pred["traffic_level"]
        r["ml_risk_score"] = r_pred["risk_score"]
        r["ml_risk_level"] = r_pred["risk_level"]
        r["effective_speed_kmh"] = max(7.0, r["speed_limit"] * (1.0 - 0.65 * (t_pred["congestion_score"] / 100.0)))

    active_nodes = get_active_campus_context().get("nodes", NODES)
    max_dist = max(r["distance_m"] for r in roads)
    adj: dict[str, list[dict]] = {nid: [] for nid in active_nodes}
    for r in roads:
        adj[r["from_node"]].append({"from_node": r["from_node"], "next_node": r["to_node"], "edge": r})
        adj[r["to_node"]].append({"from_node": r["to_node"], "next_node": r["from_node"], "edge": r})

    balanced_weights = _normalize_weights(custom_weights) if custom_weights else get_configured_route_weights()
    shortest_weights = {"distance": 1.0, "congestion": 0.0, "risk": 0.0, "pedestrian_conflict": 0.0}
    safer_weights = {"distance": 0.12, "congestion": 0.13, "risk": 0.50, "pedestrian_conflict": 0.25}
    less_crowded_weights = {"distance": 0.15, "congestion": 0.50, "risk": 0.10, "pedestrian_conflict": 0.25}
    accessible_weights = {"distance": 0.25, "congestion": 0.20, "risk": 0.25, "pedestrian_conflict": 0.30}

    algo = "astar" if str(algorithm).lower() == "astar" else "dijkstra"

    s_items, s_cost = _shortest_path(adj, start_node, end_node, shortest_weights, max_dist, algo, False, blocked_ids, active_nodes)
    safe_items, safe_cost = _shortest_path(adj, start_node, end_node, safer_weights, max_dist, algo, accessible_only, blocked_ids, active_nodes)

    pref_l = preference.lower()
    if pref_l == "less_crowded":
        bal_items, bal_cost = _shortest_path(adj, start_node, end_node, less_crowded_weights, max_dist, algo, accessible_only, blocked_ids, active_nodes)
        bal_name = "Less Crowded Route"
        bal_weights_used = less_crowded_weights
    elif pref_l == "accessible" or accessible_only:
        bal_items, bal_cost = _shortest_path(adj, start_node, end_node, accessible_weights, max_dist, algo, True, blocked_ids, active_nodes)
        bal_name = "Accessible Step-Free Route"
        bal_weights_used = accessible_weights
    else:
        bal_items, bal_cost = _shortest_path(adj, start_node, end_node, balanced_weights, max_dist, algo, accessible_only, blocked_ids, active_nodes)
        bal_name = "Recommended Balanced Route"
        bal_weights_used = balanced_weights

    # Fallback if hard disruptions disconnected the graph
    if not s_items or not safe_items or not bal_items:
        raise ValueError("No valid campus path exists between these buildings under current hard blockages.")

    shortest_route = _build_route_summary(
        "shortest",
        "Fastest / Shortest Route" if pref_l == "fastest" else "Shortest Route",
        s_items,
        s_cost,
        shortest_weights,
        start_node,
        active_nodes,
    )
    safer_route = _build_route_summary("safer", "Safer Route", safe_items, safe_cost, safer_weights, start_node, active_nodes)
    balanced_route = _build_route_summary("recommended", bal_name, bal_items, bal_cost, bal_weights_used, start_node, active_nodes)

    pref_map = {
        "shortest": "shortest",
        "fastest": "shortest",
        "safer": "safer",
        "balanced": "recommended",
        "recommended": "recommended",
        "less_crowded": "recommended",
        "accessible": "recommended",
    }
    chosen_key = pref_map.get(pref_l, "recommended")

    routes = [shortest_route, safer_route, balanced_route]
    for rt in routes:
        if rt["route_key"] == chosen_key:
            rt["recommendation"] = "Primary Selected"
        elif rt["route_key"] == "safer":
            rt["recommendation"] = "Lowest Safety Risk"
        elif rt["route_key"] == "shortest":
            rt["recommendation"] = "Minimum Distance"
        else:
            rt["recommendation"] = "Optimal Campus Fit"

    formula = (
        "Cost(e) = w_d*(Distance/MaxDist) + w_c*(ML_Congestion/100) + "
        "w_r*(ML_Risk/100) + w_p*(PedestrianConflict / Accessibility)"
    )

    return {
        "start_node": active_nodes[start_node],
        "end_node": active_nodes[end_node],
        "algorithm": "A* (Haversine Heuristic)" if algo == "astar" else "Dijkstra's Shortest Path",
        "preference": preference,
        "accessible_only": accessible_only or pref_l == "accessible",
        "recommended_key": chosen_key,
        "blocked_road_ids": sorted(blocked_ids),
        "active_disruptions": active_disruptions_summary,
        "mathematical_formula": formula,
        "time_disclaimer": "Walking & shuttle travel times are simulated from campus geometry and ML-predicted crowd friction.",
        "routes": routes,
    }
