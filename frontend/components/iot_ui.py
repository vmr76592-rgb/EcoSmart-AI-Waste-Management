"""
Smart City IoT Bin Grid & Telemetry Dashboard Component.
Displays real-time sensor streams, interactive geographic mapping,
gas/odor emission alerts, and manual/automated telemetry simulator controls.
"""

import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
from backend.iot_simulator import iot_service
from backend.models import BinUpdateRequest


def get_status_color(status: str, waste_type: str) -> str:
    if "Hazardous" in waste_type or "E-Waste" in waste_type:
        return "#9333EA"  # Purple for hazard/e-waste
    if status == "CRITICAL":
        return "#EF4444"  # Red
    if status == "WARNING":
        return "#F59E0B"  # Yellow/Amber
    return "#10B981"      # Emerald Green


def render_iot_dashboard():
    st.markdown("### 🌐 Smart City IoT Bin Grid & Live Telemetry")
    st.markdown("Real-time telemetry from connected ultrasonic fill sensors, methane/VOC detectors, load cells, and GPS nodes.")

    bins = iot_service.get_all_bins()

    # Simulator Actions Bar
    col_act1, col_act2, col_act3 = st.columns([1.5, 1.5, 2], gap="small")
    with col_act1:
        if st.button("⚡ Simulate Sensor Telemetry Tick", use_container_width=True):
            bins = iot_service.simulate_tick()
            st.toast("Updated real-time telemetry from 10 smart bin sensors!", icon="📡")
    with col_act2:
        if st.button("🔄 Reset / Empty Collected Bins", use_container_width=True):
            bins = iot_service.reset_bin_collection()
            st.toast("Emptied all bins across the municipal grid!", icon="🧹")

    # Grid Summary Cards
    total_bins = len(bins)
    critical_count = sum(1 for b in bins if b.status == "CRITICAL")
    warning_count = sum(1 for b in bins if b.status == "WARNING")
    normal_count = sum(1 for b in bins if b.status == "NORMAL")
    total_waste_kg = sum(b.weight_kg for b in bins)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Smart Bins", f"{total_bins} Nodes", "Active Grid")
    with c2:
        st.metric("Critical / Urgent Bins", f"{critical_count}", delta=f"Needs Pickup", delta_color="inverse")
    with c3:
        st.metric("Warning Level Bins", f"{warning_count}", delta="Approaching Capacity", delta_color="off")
    with c4:
        st.metric("Total Waste in Grid", f"{total_waste_kg:.1f} kg", f"{normal_count} Nominal")

    # Layout: Map & Telemetry Details
    map_col, table_col = st.columns([1.6, 1.4], gap="medium")

    with map_col:
        st.markdown("##### 🗺️ Geographic Bin Distribution & Status")
        
        # Center map around average coordinates
        if bins:
            avg_lat = sum(b.latitude for b in bins) / len(bins)
            avg_lng = sum(b.longitude for b in bins) / len(bins)
        else:
            avg_lat, avg_lng = 12.9716, 77.5946

        m = folium.Map(
            location=[avg_lat, avg_lng],
            zoom_start=13,
            tiles="CartoDB dark_matter"
        )

        # Plot Depot
        folium.Marker(
            [12.9716, 77.5946],
            tooltip="Central Municipal Fleet Depot",
            popup="<b>Central Fleet Hub</b><br>Truck Fleet & Recovery Center",
            icon=folium.Icon(color="blue", icon="home", prefix="fa")
        ).add_to(m)

        for b in bins:
            color_hex = get_status_color(b.status, b.waste_type)
            folium.CircleMarker(
                location=[b.latitude, b.longitude],
                radius=9 + (b.current_fill_pct / 18.0),
                popup=f"""
                <div style='font-family: sans-serif; min-width: 160px;'>
                    <b style='color: {color_hex}; font-size: 14px;'>{b.name}</b><br>
                    <b>ID:</b> {b.id}<br>
                    <b>Waste:</b> {b.waste_type}<br>
                    <b>Fill Level:</b> {b.current_fill_pct}%<br>
                    <b>Weight:</b> {b.weight_kg} kg<br>
                    <b>Methane:</b> {b.methane_ppm} ppm<br>
                    <b>Status:</b> {b.status}
                </div>
                """,
                tooltip=f"{b.id} | {b.name} ({b.current_fill_pct}% Full)",
                color=color_hex,
                fill=True,
                fill_color=color_hex,
                fill_opacity=0.75,
                weight=2
            ).add_to(m)

        st_folium(m, width=None, height=480, returned_objects=[])

    with table_col:
        st.markdown("##### 📊 Live Sensor Stream Table")
        
        df_bins = pd.DataFrame([{
            "ID": b.id,
            "Name": b.name,
            "Type": b.waste_type,
            "Fill %": f"{b.current_fill_pct:.0f}%",
            "Weight (kg)": b.weight_kg,
            "Gas (ppm)": b.methane_ppm,
            "Battery": f"{b.battery_pct:.0f}%",
            "Status": b.status
        } for b in bins])

        st.dataframe(
            df_bins,
            use_container_width=True,
            height=320,
            column_config={
                "Status": st.column_config.TextColumn(
                    "Status",
                    help="Bin Operational Status"
                )
            }
        )

        st.markdown("##### 🛠️ Manual Sensor Override & Injector")
        selected_bin_id = st.selectbox("Select Bin Node to Calibrate:", [b.id for b in bins])
        target_bin = iot_service.get_bin_by_id(selected_bin_id)

        if target_bin:
            sc1, sc2 = st.columns(2)
            with sc1:
                fill_delta = st.slider("Adjust Fill Level (%):", 0, 100, int(target_bin.current_fill_pct))
            with sc2:
                methane_val = st.slider("Methane (ppm):", 0, 80, int(target_bin.methane_ppm))

            if st.button("Apply Sensor Adjustment", use_container_width=True):
                target_bin.current_fill_pct = float(fill_delta)
                target_bin.methane_ppm = float(methane_val)
                target_bin.weight_kg = round((fill_delta / 100.0) * (target_bin.capacity_liters / 10.0), 1)
                iot_service.save_bins()
                st.success(f"Updated sensor telemetry for {target_bin.name} ({target_bin.id})!")
                st.rerun()
