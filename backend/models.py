"""
Pydantic Data Models for Smart Waste Management System.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

# --- Vision & Classification Models ---
class ContourBox(BaseModel):
    x: int
    y: int
    w: int
    h: int
    area: float
    aspect_ratio: float

class ClassificationResult(BaseModel):
    category: str
    sub_type: str
    confidence: float
    recyclability_score: int  # 0 to 100
    carbon_intensity_kg_co2: float
    decomposition_estimate: str
    bin_color_code: str
    handling_protocol: str
    hazard_warning: Optional[str] = None
    features_detected: Dict[str, Any] = {}
    contours: List[ContourBox] = []

class ImageClassifyRequest(BaseModel):
    image_base64: str

# --- IoT Smart Bin Models ---
class SmartBin(BaseModel):
    id: str
    name: str
    zone: str
    latitude: float
    longitude: float
    capacity_liters: float
    current_fill_pct: float
    waste_type: str
    battery_pct: float
    methane_ppm: float
    weight_kg: float
    temperature_c: float
    status: str  # NORMAL, WARNING, CRITICAL
    address: str

class BinUpdateRequest(BaseModel):
    fill_pct_delta: Optional[float] = 0.0
    methane_ppm_delta: Optional[float] = 0.0
    weight_delta_kg: Optional[float] = 0.0

# --- Route Optimization Models ---
class RouteStop(BaseModel):
    sequence: int
    bin_id: str
    name: str
    latitude: float
    longitude: float
    waste_type: str
    fill_pct: float
    weight_kg: float
    action: str  # "COLLECT" or "DEPOT_START" or "RECYCLING_DEPOT_END"

class TruckRoute(BaseModel):
    truck_id: str
    truck_name: str
    capacity_kg: float
    assigned_waste_types: List[str]
    stops: List[RouteStop]
    total_distance_km: float
    total_waste_collected_kg: float
    estimated_duration_mins: float
    fuel_consumed_liters: float
    carbon_emissions_kg_co2: float

class RouteOptimizationRequest(BaseModel):
    fill_threshold_pct: float = Field(default=75.0, description="Only collect bins above this fill percentage unless hazardous")
    num_trucks: int = Field(default=2, ge=1, le=10)
    truck_capacity_kg: float = Field(default=500.0)
    include_hazardous_priority: bool = Field(default=True)
    depot_lat: float = Field(default=12.9716)
    depot_lng: float = Field(default=77.5946)

class RouteOptimizationResponse(BaseModel):
    timestamp: str
    total_bins_evaluated: int
    bins_requiring_collection: int
    routes: List[TruckRoute]
    fleet_total_distance_km: float
    fleet_total_waste_kg: float
    fleet_fuel_liters: float
    fleet_co2_kg: float
    unoptimized_baseline_distance_km: float
    fuel_saved_liters: float
    co2_saved_kg: float
    efficiency_gain_pct: float

# --- RAG & Agentic AI Models ---
class RAGQueryRequest(BaseModel):
    query: str
    top_k: int = 3
    category_filter: Optional[str] = None

class RAGDocumentCitation(BaseModel):
    id: str
    title: str
    category: str
    snippet: str
    relevance_score: float

class RAGQueryResponse(BaseModel):
    query: str
    answer: str
    citations: List[RAGDocumentCitation]
    agent_reasoning: str

class AgentChatRequest(BaseModel):
    message: str
    conversation_history: List[Dict[str, str]] = []
    agent_role: str = "Eco-Consultant"  # "Eco-Consultant", "Fleet-Dispatcher", "Hazard-Auditor"

class AgentChatResponse(BaseModel):
    reply: str
    citations: List[RAGDocumentCitation] = []
    recommended_actions: List[str] = []
    confidence: float = 0.95

# --- Analytics Models ---
class SustainabilityAnalytics(BaseModel):
    total_bins_monitored: int
    critical_bins_count: int
    total_waste_in_grid_kg: float
    plastic_pct: float
    organic_pct: float
    recyclable_pct: float
    hazardous_pct: float
    estimated_monthly_co2_abatement_kg: float
    avg_fleet_efficiency_pct: float
