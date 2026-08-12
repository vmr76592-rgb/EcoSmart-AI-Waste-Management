<<<<<<< HEAD
# 🌱 EcoSmart AI: Smart Waste Management & Logistics Platform

An enterprise-grade, AI-driven Smart Waste Management and Fleet Logistics system featuring **OpenCV Computer Vision Classification**, **IoT Smart Bin Telemetry Grid**, **CVRP/TSP 2-Opt Vehicle Route Optimization**, and an **Agentic AI RAG Knowledge Assistant**.

---

## 🌟 Key Features

1. **📷 AI Computer Vision Waste Scanner (OpenCV & Deep Features)**:
   - Automated contour segmentation, bounding box localization, and ROI spectral extraction.
   - Multi-category classification: `Plastic`, `Organic / Biodegradable`, `Recyclable Paper & Cardboard`, `Recyclable Glass & Metal`, `Hazardous & Chemical`, `E-Waste`.
   - Real-time calculations for **Recyclability Score (0-100)**, **Lifecycle Carbon Factor (kg CO₂e)**, and **Decomposition Estimates**.
   - Dual input options: Preset benchmark gallery, drag-and-drop file upload, or live camera input.

2. **🌐 Smart City IoT Bin Grid & Telemetry**:
   - Real-time monitoring of ultrasonic fill level sensors, methane/VOC gas detectors, battery state-of-charge, and payload weights.
   - Interactive GIS Dark-Matter map with color-coded status nodes (`Nominal`, `Warning`, `Critical`, `Hazard`).
   - Integrated sensor telemetry stream simulator and manual node calibration controls.

3. **🚛 Fleet Route Optimizer & Dispatch (CVRP & TSP 2-Opt)**:
   - Solves Capacitated Vehicle Routing Problem (CVRP) and Traveling Salesperson Problem (TSP) with 2-Opt local search.
   - Dynamic thresholding (dispatches only to bins $\ge 75\%$ fill or flagged hazardous).
   - Generates turn-by-turn dispatch sheets, estimated route durations, fuel consumption (L), and direct CO₂ emission abatement compared to unoptimized baseline routes.

4. **🤖 Agentic AI & RAG Regulatory Assistant**:
   - Vectorized Knowledge Base indexing Municipal Solid Waste (MSW) Rules, EPA/CPCB Hazardous Material SOPs, E-Waste Directives, and Circular Economy Benchmarks.
   - Multi-persona Agentic Reasoning:
     - 🌿 **Eco-Consultant**: Polymer identification codes (PIC), composting kinetics, circular economy sorting.
     - 🚛 **Fleet-Dispatcher**: Dynamic dispatch briefings, fuel savings, capacity management.
     - ⚠️ **Hazard-Auditor**: Chemical spill protocols, lithium battery thermal runaway containment, bio-hazard rules.
   - Grounded responses with precise document citations and actionable step-by-step checklists.

5. **📊 Circular Economy & Sustainability Dashboard**:
   - Plotly interactive charts for waste mass distributions, material-specific carbon offsets, and smart sustainability maturity indices.

---

## 🏗️ System Architecture

```
EcoSmart Platform
├── backend/
│   ├── main.py            # FastAPI Application & REST Endpoints
│   ├── classifier.py      # OpenCV Image Processing & Feature Classifier
│   ├── optimizer.py       # CVRP / TSP 2-Opt Fleet Route Optimizer
│   ├── rag_engine.py      # TF-IDF Vector Index & Agentic AI Reasoning
│   ├── iot_simulator.py   # IoT Smart Bin Grid State & Simulator
│   └── models.py          # Pydantic Schemas
├── frontend/
│   ├── app.py             # Streamlit Main Dashboard Entry Point
│   ├── styles.css         # Glassmorphism Luxury Styling
│   └── components/        # Modular UI Components (Vision, IoT, Route, RAG, Analytics)
├── data/
│   ├── knowledge_base/    # SWM, Hazardous & E-Waste Policy Datasets
│   ├── sample_images/     # Benchmark Test Images
│   └── city_bins.json     # Smart Bin Grid Geo-Coordinates & Telemetry
├── run.py                 # Unified Startup Launcher
└── run.bat                # 1-Click Windows Launcher
```

---

## 🚀 Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Launching the Entire System (Backend + UI)
```bash
python run.py
```
*Alternatively on Windows, double-click `run.bat`.*

- **🖥️ Streamlit Interactive UI**: [http://localhost:8501](http://localhost:8501)
- **📡 FastAPI Interactive Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📡 REST API Specifications

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Health status and indexed document count |
| `/api/classify` | `POST` | Base64 image OpenCV analysis & waste classification |
| `/api/bins` | `GET` | Retrieve real-time smart bin telemetry |
| `/api/bins/tick` | `POST` | Simulate sensor telemetry inflow across city grid |
| `/api/bins/collect`| `POST` | Record bin collection and reset sensor fill levels |
| `/api/optimize-route` | `POST` | Execute CVRP/TSP 2-Opt route optimizer |
| `/api/rag/query` | `POST` | Vector search across municipal waste guidelines |
| `/api/rag/chat` | `POST` | Multi-persona Agentic RAG chat |
| `/api/analytics/metrics` | `GET` | System-wide sustainability & carbon metrics |

---

## 📐 Algorithmic Formulation

### 1. Haversine Distance
$$d = 2r \arcsin\left(\sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)}\right)$$

### 2. Carbon Abatement Calculation
$$\text{CO}_2 \text{ Saved (kg)} = (\Delta \text{Distance}_{\text{km}} \times \text{Fuel Rate}_{\text{L/km}} \times \text{Emission Factor}_{\text{kg CO}_2/\text{L}}) + \sum (\text{Mass}_i \times \text{LCA Factor}_i)$$
=======
# EcoSmart-AI-Waste-Management
AI-powered waste management system that uses computer vision, IoT, route optimization, RAG, and sustainability analytics for smart and efficient waste management.  GitHub About section
>>>>>>> a84e9259b67f79c261c9e2de2f9a42d958eafb78
