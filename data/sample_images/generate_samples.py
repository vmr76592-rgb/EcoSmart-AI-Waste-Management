"""
Generates synthetic benchmark test images for each waste category
(Plastic, Organic, Cardboard, Metal/Glass, Battery/Hazardous, E-Waste PCB)
for instant zero-friction UI testing and automated test suites.
"""

import os
import cv2
import numpy as np

SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sample_images")
os.makedirs(SAMPLE_DIR, exist_ok=True)


def create_plastic_bottle_image():
    img = np.full((480, 480, 3), 245, dtype=np.uint8)
    # Draw plastic bottle contour
    pts = np.array([[210, 80], [270, 80], [260, 130], [310, 200], [310, 400], [170, 400], [170, 200], [220, 130]], np.int32)
    cv2.fillPoly(img, [pts], (220, 180, 70))  # Cyan/Blue hue in BGR
    cv2.polylines(img, [pts], True, (160, 120, 30), 4)
    # Cap
    cv2.rectangle(img, (205, 55), (275, 80), (180, 40, 20), -1)
    # Label
    cv2.rectangle(img, (170, 240), (310, 310), (255, 255, 255), -1)
    cv2.putText(img, "PET 100%", (190, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.imwrite(os.path.join(SAMPLE_DIR, "plastic_bottle.png"), img)


def create_organic_food_image():
    img = np.full((480, 480, 3), 240, dtype=np.uint8)
    # Banana / Fruit peel shapes
    cv2.ellipse(img, (240, 240), (160, 60), 35, 0, 360, (30, 200, 230), -1)  # Yellow
    cv2.ellipse(img, (230, 250), (140, 45), 35, 0, 360, (20, 150, 60), -1)   # Greenish
    cv2.circle(img, (130, 160), 22, (20, 40, 180), -1)  # Apple scrap
    cv2.circle(img, (330, 310), 18, (10, 80, 30), -1)   # Leaf
    cv2.imwrite(os.path.join(SAMPLE_DIR, "organic_food_waste.png"), img)


def create_cardboard_image():
    img = np.full((480, 480, 3), 245, dtype=np.uint8)
    # Kraft Cardboard Box
    box_pts = np.array([[120, 160], [360, 160], [380, 380], [100, 380]], np.int32)
    cv2.fillPoly(img, [box_pts], (140, 180, 210))  # Kraft Cardboard Brown BGR
    cv2.polylines(img, [box_pts], True, (90, 130, 160), 4)
    # Flaps
    cv2.line(img, (240, 160), (240, 380), (100, 140, 170), 3)
    cv2.putText(img, "RECYCLE", (160, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 60, 40), 2)
    cv2.imwrite(os.path.join(SAMPLE_DIR, "cardboard_box.png"), img)


def create_metal_can_image():
    img = np.full((480, 480, 3), 240, dtype=np.uint8)
    # Aluminum can
    cv2.rectangle(img, (180, 120), (300, 380), (190, 190, 195), -1)
    cv2.ellipse(img, (240, 120), (60, 18), 0, 0, 360, (150, 150, 155), -1)
    cv2.ellipse(img, (240, 380), (60, 18), 0, 0, 360, (130, 130, 135), -1)
    cv2.putText(img, "ALU 100%", (195, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 2)
    cv2.imwrite(os.path.join(SAMPLE_DIR, "aluminum_can.png"), img)


def create_battery_image():
    img = np.full((480, 480, 3), 245, dtype=np.uint8)
    # Hazard Battery Body
    cv2.rectangle(img, (190, 140), (290, 380), (30, 30, 220), -1)  # Red Body
    cv2.rectangle(img, (220, 100), (260, 140), (180, 180, 180), -1)  # Terminal
    cv2.putText(img, "Li-Ion", (205, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img, "HAZARD", (200, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(SAMPLE_DIR, "li_ion_battery.png"), img)


def create_ewaste_pcb_image():
    img = np.full((480, 480, 3), 240, dtype=np.uint8)
    # PCB Board
    cv2.rectangle(img, (110, 110), (370, 370), (40, 140, 30), -1)  # Dark Green PCB
    # IC Chips
    cv2.rectangle(img, (180, 180), (260, 260), (25, 25, 25), -1)
    cv2.rectangle(img, (290, 140), (340, 190), (25, 25, 25), -1)
    # Copper Traces
    for y in range(130, 360, 25):
        cv2.line(img, (120, y), (170, y), (20, 180, 220), 2)
        cv2.line(img, (270, y), (360, y), (20, 180, 220), 2)
    cv2.imwrite(os.path.join(SAMPLE_DIR, "electronic_pcb.png"), img)


def generate_all():
    create_plastic_bottle_image()
    create_organic_food_image()
    create_cardboard_image()
    create_metal_can_image()
    create_battery_image()
    create_ewaste_pcb_image()
    print("Generated 6 synthetic sample test images in data/sample_images/")


if __name__ == "__main__":
    generate_all()
