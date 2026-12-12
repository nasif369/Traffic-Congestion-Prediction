import numpy as np
import pandas as pd

traffic = {
    "hour": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
    "vehicles": [120, 150, 100, 40, 35, 50, 60, 80, 110, 160],
    "temperature": [29, 30, 31, 32, 32, 33, 32, 31, 30, 29],
    "congestion": [
        "Heavy", "Heavy", "Moderate", "Low", "Low",
        "Moderate", "Moderate", "Moderate", "Heavy", "Heavy"
    ]
}

df = pd.DataFrame(traffic)

print(df)

print("\nAverage vehicles:", np.mean(df["vehicles"]))

print("\nMaximum vehicles:", np.max(df["vehicles"]))

print("\nHeavy traffic records:")
print(df[df["congestion"] == "Heavy"])