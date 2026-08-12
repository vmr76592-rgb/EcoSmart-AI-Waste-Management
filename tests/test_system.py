"""
Comprehensive End-to-End Test Suite for Smart Waste Management System.
Tests Vision Classifier, Route Optimizer, IoT Simulator, and RAG Engine.
"""

import os
import sys

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from backend.classifier import classifier_service, WASTE_CATEGORIES
from backend.optimizer import optimizer_service
from backend.iot_simulator import iot_service
from backend.rag_engine import rag_service
from backend.models import RouteOptimizationRequest, BinUpdateRequest


def test_vision_classifier():
    print("Testing Vision Classifier with synthetic sample...")
    sample_img = np.full((300, 300, 3), 200, dtype=np.uint8)
    cv2.circle(sample_img, (150, 150), 80, (20, 180, 50), -1)  # Green circle
    
    annotated, contours, features = classifier_service.process_opencv_contours(sample_img)
    assert len(contours) > 0, "Contour detection should find at least 1 ROI"
    
    res = classifier_service.classify(sample_img)
    assert res.category in WASTE_CATEGORIES, "Result category must be valid"
    assert res.recyclability_score >= 0, "Recyclability score must be non-negative"
    print(f"  [OK] Vision test passed: Classified as '{res.category}' ({res.confidence*100:.1f}%) with {len(contours)} contours.")


def test_iot_simulator():
    print("Testing IoT Smart Bin Simulator...")
    bins = iot_service.get_all_bins()
    assert len(bins) > 0, "City bins list should not be empty"
    
    initial_fill = bins[0].current_fill_pct
    updated_bins = iot_service.simulate_tick()
    assert len(updated_bins) == len(bins), "Bin count should match"
    print(f"  [OK] IoT test passed: Monitored {len(bins)} bins. First bin fill drifted from {initial_fill}% to {updated_bins[0].current_fill_pct}%.")


def test_route_optimizer():
    print("Testing Route Optimizer (CVRP / TSP 2-Opt)...")
    bins = iot_service.get_all_bins()
    req = RouteOptimizationRequest(fill_threshold_pct=50.0, num_trucks=2)
    res = optimizer_service.optimize_fleet(bins, req)
    
    assert len(res.routes) > 0, "Should generate at least 1 route"
    assert res.fleet_total_distance_km > 0, "Total distance should be positive"
    assert res.fuel_saved_liters >= 0, "Fuel saved should be non-negative"
    print(f"  [OK] Route Optimizer passed: {len(res.routes)} truck routes, Total Dist: {res.fleet_total_distance_km} km, CO2 Saved: {res.co2_saved_kg} kg.")


def test_rag_engine():
    print("Testing RAG Vector Retrieval & Agentic Reasoning...")
    citations = rag_service.retrieve("How to dispose lithium battery safely?", top_k=2)
    assert len(citations) > 0, "RAG should retrieve at least 1 document citation"
    
    chat_res = rag_service.run_agentic_reasoning(
        message="What are the hazardous protocols for lithium-ion batteries?",
        role="Hazard-Auditor"
    )
    assert len(chat_res.reply) > 20, "Agent reply should be substantive"
    assert len(chat_res.citations) > 0, "Agent response should include citations"
    assert len(chat_res.recommended_actions) > 0, "Agent response should include action checklist"
    print(f"  [OK] RAG Agent passed: Retrieved '{citations[0].title}', Generated response with {len(chat_res.recommended_actions)} action items.")


if __name__ == "__main__":
    print("\n--- Running EcoSmart System Tests ---\n")
    test_vision_classifier()
    test_iot_simulator()
    test_route_optimizer()
    test_rag_engine()
    print("\n>>> ALL TESTS PASSED SUCCESSFULLY! <<<\n")
