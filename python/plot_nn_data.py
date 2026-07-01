import json
import numpy as np
import matplotlib.pyplot as plt

# =========================
# Load dataset
# =========================

with open("../json/nn_data.json", "r") as f:
    data_json = json.load(f)

with open("../json/nn_label.json", "r") as f:
    label_json = json.load(f)

# =========================================================
# Separate dataset by class
# =========================================================

x_class0 = []
y_class0 = []

x_class1 = []
y_class1 = []

x_class2 = []
y_class2 = []

data = data_json["data"]
labels = label_json["data"]

for i in range(len(data)):

    x = data[i]["X"]
    y = data[i]["Y"]

    label = labels[i]["label"]

    # =========================
    # Class 0
    # red circles
    # =========================

    if label == 0:

        x_class0.append(x)
        y_class0.append(y)

    # =========================
    # Class 1
    # blue squares
    # =========================

    elif label == 1:

        x_class1.append(x)
        y_class1.append(y)

    # =========================
    # Class 2
    # green triangles
    # =========================

    elif label == 2:

        x_class2.append(x)
        y_class2.append(y)

# =========================================================
# Create mesh grid
# =========================================================

x_min = -1.5
x_max = 1.5

y_min = -1.5
y_max = 1.5

resolution = 400

xx, yy = np.meshgrid(

    np.linspace(x_min, x_max, resolution),
    np.linspace(y_min, y_max, resolution)
)

# =========================================================
# Boundary computation
# =========================================================

"""
Each point:
[1, x, y]
"""

grid_points = np.c_[

    np.ones(xx.ravel().shape[0]),

    xx.ravel(),

    yy.ravel()
]

# =========================================================
# Plot
# =========================================================

plt.figure(figsize=(9,9))

# =========================================================
# Plot dataset
# =========================================================

# -------------------------
# Class 0
# -------------------------

plt.scatter(

    x_class0,
    y_class0,

    c='red',

    marker='o',

    s=25,

    label='Class 0'
)

# -------------------------
# Class 1
# -------------------------

plt.scatter(

    x_class1,
    y_class1,

    c='blue',

    marker='s',

    s=25,

    label='Class 1'
)

# -------------------------
# Class 2
# -------------------------

plt.scatter(

    x_class2,
    y_class2,

    c='green',

    marker='^',

    s=25,

    label='Class 2'
)

# =========================================================
# Config
# =========================================================

plt.title("MLP Decision Boundary")

plt.xlabel("X")

plt.ylabel("Y")

plt.xlim(x_min, x_max)

plt.ylim(y_min, y_max)

plt.grid(True)

plt.axis("equal")

plt.legend()

plt.show()