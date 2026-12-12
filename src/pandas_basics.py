import pandas as pd
import matplotlib.pyplot as plt


data = {
    "hour": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
    "vehicles": [120, 150, 100, 40, 35, 50, 60, 80, 110, 160],
    "weather": ["Sunny", "Sunny", "Sunny", "Rain", "Rain",
                "Sunny", "Sunny", "Cloudy", "Cloudy", "Rain"],
    "congestion": ["Heavy", "Heavy", "Moderate", "Low", "Low",
                   "Moderate", "Moderate", "Moderate", "Heavy", "Heavy"]
}

df = pd.DataFrame(data)
df.to_csv("data/traffic.csv", index=False)
new_df = pd.read_csv("data/traffic.csv")

print(new_df)
'''plt.bar(df["hour"], df["vehicles"])

plt.xlabel("Hour")
plt.ylabel("Number of Vehicles")
plt.title("Traffic Volume Throughout the Day")

plt.show()
print(df)


print(df.head())
print(df.info())
print(df.describe())
'''
