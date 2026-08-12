"""
Smart Waste Management System - Main Streamlit Dashboard Application.
Combines OpenCV Waste Classification, IoT Smart Bins, Fleet Route Optimization,
and RAG-grounded Agentic AI Copilot.
"""

import os
import sys

# ---------------------------------------------------------
# Add project root to Python path
# This fixes: ModuleNotFoundError: No module named 'frontend'
# ---------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="EcoSmart | AI Waste Management Platform",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------
# Load Custom CSS
# ---------------------------------------------------------
CSS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "styles.css"
)

if os.path.exists(CSS_PATH):
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


# ---------------------------------------------------------
# Import Components
# ---------------------------------------------------------
from frontend.components.vision_ui import render_vision_scanner
from frontend.components.iot_ui import render_iot_dashboard
from frontend.components.route_ui import render_route_optimizer
from frontend.components.rag_ui import render_rag_assistant
from frontend.components.analytics_ui import render_analytics_dashboard

from backend.iot_simulator import iot_service
from backend.rag_engine import rag_service


# ---------------------------------------------------------
# Main Application
# ---------------------------------------------------------
def main():

    # -----------------------------------------------------
    # Top Header
    # -----------------------------------------------------
    st.markdown(
        '<div class="main-header">'
        '♻️ EcoSmart AI &bull; Smart Waste Management & Logistics Platform'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-header">'
        'Automated OpenCV Vision Classification &middot; '
        'Real-time IoT Smart Grid &middot; '
        'CVRP Fleet Optimization &middot; '
        'Agentic RAG Assistant'
        '</div>',
        unsafe_allow_html=True
    )


    # -----------------------------------------------------
    # Sidebar Navigation
    # -----------------------------------------------------
    with st.sidebar:

        st.markdown("### 🧭 System Navigation")

        selected_tab = st.radio(
            "Go to Module:",
            [
                "📷 AI Vision Waste Scanner",
                "🌐 Smart City IoT Bin Grid",
                "🚛 Fleet Route Optimizer",
                "🤖 Agentic AI & RAG Advisor",
                "📊 Sustainability Analytics"
            ],
            index=0
        )


        # -------------------------------------------------
        # System Live Status
        # -------------------------------------------------
        st.markdown("---")

        st.markdown("### 📡 System Live Status")

        bins = iot_service.get_all_bins()

        critical_count = sum(
            1 for b in bins
            if b.status == "CRITICAL"
        )

        st.markdown(
            f"""
            <div style="
                background: rgba(30, 41, 59, 0.6);
                padding: 0.8rem;
                border-radius: 8px;
                border: 1px solid rgba(255,255,255,0.06);
                font-size: 0.85rem;
            ">
                <div>
                    <b>Backend Engine:</b>
                    <span style="color: #22c55e;">● Active</span>
                </div>

                <div>
                    <b>Monitored Bins:</b>
                    <b>{len(bins)} Nodes</b>
                </div>

                <div>
                    <b>Critical Alerts:</b>
                    <span style="
                        color: {'#ef4444' if critical_count > 0 else '#22c55e'};
                        font-weight: 700;
                    ">
                        {critical_count} Bins
                    </span>
                </div>

                <div>
                    <b>RAG Documents:</b>
                    <b>{len(rag_service.documents)} Indexed</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


        # -------------------------------------------------
        # Quick Grid Actions
        # -------------------------------------------------
        st.markdown("---")

        st.markdown("### ⚡ Quick Grid Actions")

        if st.button(
            "📡 Inflow Sensor Tick",
            use_container_width=True
        ):
            iot_service.simulate_tick()

            st.toast(
                "Simulated sensor telemetry inflow!",
                icon="⚡"
            )

            st.rerun()


        if st.button(
            "🧹 Reset Grid Bins",
            use_container_width=True
        ):
            iot_service.reset_bin_collection()

            st.toast(
                "Emptied all smart bins!",
                icon="✨"
            )

            st.rerun()


        # -------------------------------------------------
        # Footer
        # -------------------------------------------------
        st.markdown("---")

        st.caption(
            "EcoSmart v1.0 · OpenCV, Streamlit, FastAPI, "
            "RAG & Agentic AI"
        )


    # -----------------------------------------------------
    # Render Selected Module
    # -----------------------------------------------------
    if selected_tab == "📷 AI Vision Waste Scanner":

        render_vision_scanner()

    elif selected_tab == "🌐 Smart City IoT Bin Grid":

        render_iot_dashboard()

    elif selected_tab == "🚛 Fleet Route Optimizer":

        render_route_optimizer()

    elif selected_tab == "🤖 Agentic AI & RAG Advisor":

        render_rag_assistant()

    elif selected_tab == "📊 Sustainability Analytics":

        render_analytics_dashboard()


# ---------------------------------------------------------
# Run Application
# ---------------------------------------------------------
if __name__ == "__main__":
    main()