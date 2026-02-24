"""
generate_data.py — Synthetic Atmospheric Density Dataset

Generates altitude vs. air density data using the barometric formula:
    rho(h) = rho_0 * exp(-h / H)

where:
    rho_0 = 1.225 kg/m^3  (sea-level density)
    H     = 8500 m         (scale height)
    h     = altitude in meters

Output: atmosphere_data.csv with columns [altitude_km, density_kg_m3]
"""

import numpy as np
import os

def generate():
    np.random.seed(42)

    n_samples = 500
    altitudes_km = np.random.uniform(0, 50, n_samples)  # 0-50 km

    rho_0 = 1.225       # kg/m^3
    H = 8.5             # scale height in km
    density = rho_0 * np.exp(-altitudes_km / H)

    # Add ~2% Gaussian noise
    noise = np.random.normal(1.0, 0.02, n_samples)
    density *= noise

    out_path = os.path.join(os.path.dirname(__file__), "atmosphere_data.csv")
    with open(out_path, "w") as f:
        f.write("altitude_km,density_kg_m3\n")
        for a, d in zip(altitudes_km, density):
            f.write(f"{a:.6f},{d:.8f}\n")

    print(f"  Generated {n_samples} samples -> {out_path}")

if __name__ == "__main__":
    generate()
