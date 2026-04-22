import matplotlib.pyplot as plt

# =========================
# Figure 2-1: Trend (2009-2024)
# =========================
years = list(range(2009, 2025))

# NOTE:
# - Key points are fixed exactly as you specified:
#   2009=13000, 2019=30000, 2020=28000, 2022=34202, 2024=53000
# - Other years below are placeholder smooth values for visualization.
students = [
    13000, 14000, 15000, 16000, 17000, 18500, 20000, 22000, 24000, 26000,
    30000,  # 2019 (pre-COVID peak)
    28000,  # 2020 (COVID shock low)
    29000,  # 2021
    34202,  # 2022 (recovery)
    43000,  # 2023
    53000   # 2024
]

fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(years, students, marker='o')
ax1.set_title("Figure 2-1: International Students in Thailand Higher Education (2009–2024)")
ax1.set_xlabel("Year")
ax1.set_ylabel("Number of International Students")
ax1.grid(True, linestyle='--', alpha=0.4)

# Key points annotations
key_points = {
    2009: 13000,
    2019: 30000,
    2020: 28000,
    2022: 34202,
    2024: 53000
}
for y, v in key_points.items():
    ax1.scatter(y, v, s=120)
    ax1.annotate(
        f"{y}: {v:,}",
        xy=(y, v),
        xytext=(0, 12),
        textcoords="offset points",
        ha='center'
    )

fig1.tight_layout()
fig1.savefig("figure2_1_international_students_trend.png", dpi=300)
plt.close(fig1)


# =========================
# Figure 2-2: Source distribution (Donut)
# =========================
labels = ["China", "CLMV Countries", "South Asia", "Other East Asia", "Other Regions"]
sizes = [62.6, 18, 6, 1.5, 12]

fig2, ax2 = plt.subplots(figsize=(7, 7))
wedges, texts, autotexts = ax2.pie(
    sizes,
    labels=labels,
    autopct='%1.1f%%',
    startangle=90,
    wedgeprops=dict(width=0.40)  # donut thickness
)
ax2.set_title("Figure 2-2: Source Countries Distribution of International Students in Thailand")

fig2.tight_layout()
fig2.savefig("figure2_2_source_distribution_donut.png", dpi=300)
plt.close(fig2)

print("Saved: figure2_1_international_students_trend.png")
print("Saved: figure2_2_source_distribution_donut.png")
