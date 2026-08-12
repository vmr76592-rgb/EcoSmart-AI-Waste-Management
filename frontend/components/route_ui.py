"""
Fleet Route Optimization & Dispatch UI Component.
Solves Capacitated Vehicle Routing Problem (CVRP) and Traveling Salesperson Problem (TSP),
visualizes multi-truck routes on interactive maps, and provides turn-by-turn dispatch manifests.
"""

import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
from backend.optimizer import optimizer_service
from backend.iot_simulator import iot_service
from backend.models import RouteOptimizationRequest

ROUTE_COLORS = ["#0ea5e9", "#10b981", "#f59e0b", "#ec4899", "#8b5cf6"]


def render_route_optimizer():
    st.markdown("### 🚛 Smart Route Optimization & Fleet Dispatch")
    st.markdown("Algorithmic dispatch solver (CVRP / TSP 2-Opt) prioritizing high fill % and hazardous bins with fuel and carbon abatement analytics.")

    all_bins = iot_service.get_all_bins()

    # Controls Bar
    with st.expander("⚙️ Route Solver Parameters & Fleet Constraints", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            threshold = st.slider("Bin Fill Trigger Threshold (%):", 40, 95, 75, help="Only bins with fill level >= threshold will be collected unless hazardous")
        with c2:
            num_trucks = st.slider("Active Fleet Trucks:", 1, 4, 2, help="Number of collection trucks to allocate")
        with c3:
            capacity = st.number_input("Max Truck Capacity (kg):", min_value=200.0, max_value=2500.0, value=600.0, step=50.0)
        with c4:
            haz_priority = st.checkbox("Hazardous Bin High Priority", value=True, help="Force collection of hazardous bins regardless of fill level")

    # Run Optimization
    opt_req = RouteOptimizationRequest(
        fill_threshold_pct=float(threshold),
        num_trucks=int(num_trucks),
        truck_capacity_kg=float(capacity),
        include_hazardous_priority=haz_priority
    )

    with st.spinner("Computing 2-Opt heuristic and clustering routes..."):
        result = optimizer_service.optimize_fleet(all_bins, opt_req)

    # Executive Impact Metrics Row
    st.markdown("##### 📈 Operational Efficiency & Carbon Abatement")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(
            label="🚛 Optimized Route Distance",
            value=f"{result.fleet_total_distance_km} km",
            delta=f"-{result.unoptimized_baseline_distance_km - result.fleet_total_distance_km:.1f} km vs Unoptimized",
            delta_color="normal"
        )
    with m2:
        st.metric(
            label="⛽ Diesel Fuel Saved",
            value=f"{result.fuel_saved_liters} L",
            delta=f"{result.efficiency_gain_pct}% Efficiency Gain",
            delta_color="normal"
        )
    with m3:
        st.metric(
            label="🌱 CO₂ Emissions Avoided",
            value=f"{result.co2_saved_kg} kg CO₂e",
            delta="Direct Abatement",
            delta_color="normal"
        )
    with m4:
        st.metric(
            label="📦 Total Waste Cleared",
            value=f"{result.fleet_total_waste_kg} kg",
            delta=f"{result.bins_requiring_collection} Bins Collected",
            delta_color="off"
        )

    # Route Visualization Map & Truck Manifest
    map_col, manifest_col = st.columns([1.5, 1.5], gap="medium")

    with map_col:
        st.markdown("##### 🗺️ Multi-Vehicle Route Geometry")

        depot_lat, depot_lng = opt_req.depot_lat, opt_req.depot_lng
        m = folium.Map(
            location=[depot_lat, depot_lng],
            zoom_start=13,
            tiles="CartoDB dark_matter"
        )

        # Central Depot Marker
        folium.Marker(
            [depot_lat, depot_lng],
            tooltip="Central Municipal Fleet Depot (Start/Finish)",
            popup="<b>Central Depot Hub</b>",
            icon=folium.Icon(color="darkblue", icon="truck", prefix="fa")
        ).add_to(m)

        for t_idx, route in enumerate(result.routes):
            color = ROUTE_COLORS[t_idx % len(ROUTE_COLORS)]
            coords = []

            for stop in route.stops:
                coords.append([stop.latitude, stop.longitude])
                if stop.action == "COLLECT":
                    folium.CircleMarker(
                        location=[stop.latitude, stop.longitude],
                        radius=8,
                        popup=f"<b>Stop #{stop.sequence}: {stop.name}</b><br>Type: {stop.waste_type}<br>Fill: {stop.fill_pct}%<br>Weight: {stop.weight_kg} kg",
                        tooltip=f"Truck #{t_idx+1} | Stop #{stop.sequence} ({stop.name})",
                        color=color,
                        fill=True,
                        fill_color=color,
                        fill_opacity=0.9,
                        weight=2
                    ).add_to(m)

            # Draw Route Polyline
            if len(coords) > 1:
                folium.PolyLine(
                    locations=coords,
                    color=color,
                    weight=4,
                    opacity=0.85,
                    dash_array="5, 10" if t_idx % 2 == 1 else None,
                    tooltip=f"{route.truck_name} Route ({route.total_distance_km} km)"
                ).add_to(m)

        st_folium(m, width=None, height=480, returned_objects=[])

    with manifest_col:
        st.markdown("##### 📋 Truck Dispatch Manifests")

        for t_idx, route in enumerate(result.routes):
            color = ROUTE_COLORS[t_idx % len(ROUTE_COLORS)]
            with st.container():
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.7); border-left: 4px solid {color}; border-radius: 8px; padding: 1rem; margin-bottom: 0.8rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <b style="color: #f8fafc; font-size: 1.1rem;">🚚 {route.truck_name}</b>
                        <span style="background: {color}; color: #ffffff; padding: 0.2rem 0.6rem; border-radius: 12px; font-size: 0.75rem; font-weight: 700;">
                            {route.total_waste_collected_kg} / {route.capacity_kg} kg ({route.total_waste_collected_kg / route.capacity_kg * 100:.0f}%)
                        </span>
                    </div>
                    <div style="color: #94a3b8; font-size: 0.85rem; margin-top: 0.3rem;">
                        <b>Distance:</b> {route.total_distance_km} km | <b>Est. Duration:</b> {route.estimated_duration_mins} mins | <b>Fuel:</b> {route.fuel_consumed_liters} L
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Stops table
                stops_data = [{
                    "#": s.sequence,
                    "Location": s.name,
                    "Action": s.action,
                    "Waste Stream": s.waste_type,
                    "Payload": f"{s.weight_kg} kg" if s.weight_kg > 0 else "-"
                } for s in route.stops]
                st.dataframe(pd.DataFrame(stops_data), use_container_width=True, height=160)
