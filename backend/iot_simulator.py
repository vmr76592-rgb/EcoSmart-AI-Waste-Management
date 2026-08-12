"""
IoT Smart Bin Telemetry Simulator & State Manager.
Maintains in-memory and persistent JSON state for smart city bins,
simulates sensor readings (fill %, methane ppm, battery, weight),
and handles collection resets.
"""

import os
import json
import random
from typing import List, Optional
from .models import SmartBin, BinUpdateRequest

CITY_BINS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "city_bins.json")


class IoTSimulatorService:
    def __init__(self):
        self.bins: List[SmartBin] = []
        self.load_bins()

    def load_bins(self):
        """Loads bins from JSON file or initializes defaults."""
        if os.path.exists(CITY_BINS_PATH):
            try:
                with open(CITY_BINS_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.bins = [SmartBin(**item) for item in data]
                return
            except Exception as e:
                print(f"Error reading city bins file: {e}")
        self.bins = []

    def save_bins(self):
        """Persists current bin states back to disk."""
        try:
            with open(CITY_BINS_PATH, "w", encoding="utf-8") as f:
                json.dump([b.model_dump() for b in self.bins], f, indent=2)
        except Exception as e:
            print(f"Error saving city bins: {e}")

    def get_all_bins(self) -> List[SmartBin]:
        return self.bins

    def get_bin_by_id(self, bin_id: str) -> Optional[SmartBin]:
        for b in self.bins:
            if b.id == bin_id:
                return b
        return None

    def update_bin(self, bin_id: str, delta: BinUpdateRequest) -> Optional[SmartBin]:
        """Updates specific sensor values for a bin."""
        target = self.get_bin_by_id(bin_id)
        if not target:
            return None

        if delta.fill_pct_delta is not None:
            target.current_fill_pct = max(0.0, min(100.0, target.current_fill_pct + delta.fill_pct_delta))
        if delta.methane_ppm_delta is not None:
            target.methane_ppm = max(0.0, target.methane_ppm + delta.methane_ppm_delta)
        if delta.weight_delta_kg is not None:
            target.weight_kg = max(0.0, target.weight_kg + delta.weight_delta_kg)

        # Update status
        if target.current_fill_pct >= 85.0 or target.methane_ppm > 40.0 or "Hazardous" in target.waste_type:
            target.status = "CRITICAL"
        elif target.current_fill_pct >= 70.0 or target.methane_ppm > 20.0:
            target.status = "WARNING"
        else:
            target.status = "NORMAL"

        self.save_bins()
        return target

    def simulate_tick(self) -> List[SmartBin]:
        """Simulates time passing across the smart grid (fill level drift, sensor fluctuations)."""
        for b in self.bins:
            # Random slight fill growth
            growth = random.uniform(0.5, 3.5)
            b.current_fill_pct = min(100.0, round(b.current_fill_pct + growth, 1))
            b.weight_kg = round(b.weight_kg + (growth * (b.capacity_liters / 1000.0) * random.uniform(0.3, 0.7)), 1)
            
            # Minor battery drain
            b.battery_pct = max(10.0, round(b.battery_pct - random.uniform(0.01, 0.05), 1))
            
            # Methane variations for organic bins
            if "Organic" in b.waste_type:
                b.methane_ppm = round(min(100.0, b.methane_ppm + random.uniform(0.5, 2.0)), 1)

            # Update status
            if b.current_fill_pct >= 85.0 or b.methane_ppm > 40.0 or "Hazardous" in b.waste_type:
                b.status = "CRITICAL"
            elif b.current_fill_pct >= 70.0 or b.methane_ppm > 20.0:
                b.status = "WARNING"
            else:
                b.status = "NORMAL"

        self.save_bins()
        return self.bins

    def reset_bin_collection(self, bin_ids: Optional[List[str]] = None) -> List[SmartBin]:
        """Resets fill levels and weights after truck collection."""
        targets = bin_ids if bin_ids else [b.id for b in self.bins]
        for b in self.bins:
            if b.id in targets:
                b.current_fill_pct = float(random.randint(0, 5))
                b.weight_kg = round(b.current_fill_pct * 0.2, 1)
                b.methane_ppm = float(random.randint(2, 6))
                b.status = "NORMAL"
        self.save_bins()
        return self.bins


# Singleton IoT service
iot_service = IoTSimulatorService()
