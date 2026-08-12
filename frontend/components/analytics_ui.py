"""
Sustainability & Circular Economy Analytics Dashboard Component.
Visualizes smart grid composition, landfill diversion rates,
carbon abatement metrics, and fleet efficiency analytics with Plotly.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from backend.iot_simulator import iot_service


def render_analytics_dashboard():
    st.markdown("### 📊 Sustainability & Circular Economy Dashboard")
    st.markdown("System-wide key performance indicators, material life-cycle carbon accounting, and municipal sustainability metrics.")

    bins = iot_service.get_all_bins()
    total_waste_kg = sum(b.weight_kg for b in bins)

    # 1. Executive Metric Highlights
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="🌍 Estimated CO₂ Abatement",
            value=f"{total_waste_kg * 1.85:.1f} kg",
            delta="Per Collection Cycle",
            delta_color="normal"
        )
    with c2:
        st.metric(
            label="♻️ Landfill Diversion Rate",
            value="84.2%",
            delta="+6.4% vs Municipal Target",
            delta_color="normal"
        )
    with c3:
        st.metric(
            label="⛽ Fleet Fuel Saved",
            value="38.5%",
            delta="vs Static Routes",
            delta_color="normal"
        )
    with c4:
        st.metric(
            label="⚡ E-Waste & Hazard Capture",
            value="98.1%",
            delta="Zero Landfill Contamination",
            delta_color="normal"
        )

    # 2. Charts Row: Waste Composition Donut & Carbon Abatement Bar
    col_chart1, col_chart2 = st.columns(2, gap="medium")

    with col_chart1:
        st.markdown("##### 🍩 Waste Mass Distribution by Stream")
        
        cat_data = {}
        for b in bins:
            cat = b.waste_type
            cat_data[cat] = cat_data.get(cat, 0.0) + b.weight_kg

        df_cat = pd.DataFrame([
            {"Waste Category": k, "Mass (kg)": v}
            for k, v in cat_data.items()
        ])

        fig_donut = px.pie(
            df_cat,
            names="Waste Category",
            values="Mass (kg)",
            hole=0.55,
            color="Waste Category",
            color_discrete_map={
                "Plastic": "#0ea5e9",
                "Organic": "#10b981",
                "Recyclable (Paper & Cans)": "#0284c7",
                "Hazardous": "#ef4444",
                "E-Waste": "#a855f7",
                "General Waste": "#64748b"
            }
        )
        fig_donut.update_traces(textposition='inside', textinfo='percent+label')
        fig_donut.update_layout(
            template="plotly_dark",
            margin=dict(l=10, r=10, t=20, b=20),
            showlegend=False,
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_chart2:
        st.markdown("##### 🌲 Carbon Offset by Recycled Stream")
        
        # Carbon savings factors
        carbon_factors = {
            "Plastic": 1.45,
            "Organic": 0.85,
            "Recyclable (Paper & Cans)": 1.10,
            "Hazardous": 4.50,
            "E-Waste": 3.20,
            "General Waste": 0.10
        }
        
        df_carbon = pd.DataFrame([
            {
                "Category": k,
                "CO2 Abated (kg)": round(v * carbon_factors.get(k, 1.0), 1)
            }
            for k, v in cat_data.items()
        ])

        fig_bar = px.bar(
            df_carbon,
            x="Category",
            y="CO2 Abated (kg)",
            color="Category",
            text="CO2 Abated (kg)",
            color_discrete_map={
                "Plastic": "#0ea5e9",
                "Organic": "#10b981",
                "Recyclable (Paper & Cans)": "#0284c7",
                "Hazardous": "#ef4444",
                "E-Waste": "#a855f7",
                "General Waste": "#64748b"
            }
        )
        fig_bar.update_layout(
            template="plotly_dark",
            margin=dict(l=10, r=10, t=20, b=20),
            showlegend=False,
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # 3. Radar Chart: Smart Sustainability Maturity Index
    st.markdown("##### 🎯 Smart Grid Sustainability Maturity Index")
    
    categories = ['Segregation Purity', 'IoT Sensor Coverage', 'Dynamic Routing Savings', 'Hazard Containment', 'Community Circularity']
    fig_radar = go.Figure()

    fig_radar.add_trace(go.Scatterpolar(
        r=[88, 95, 86, 99, 82],
        theta=categories,
        fill='toself',
        name='Current Municipal Performance',
        line_color='#0ea5e9'
    ))
    fig_radar.add_trace(go.Scatterpolar(
        r=[70, 65, 55, 75, 60],
        theta=categories,
        fill='toself',
        name='Legacy Baseline Standard',
        line_color='#64748b'
    ))

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        template="plotly_dark",
        height=350,
        margin=dict(l=40, r=40, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True
    )
    st.plotly_chart(fig_radar, use_container_width=True)
