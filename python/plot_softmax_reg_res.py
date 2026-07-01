import json
import numpy as np
import matplotlib.pyplot as plt

# =========================
# Load dataset
# =========================

with open("../json/softmax_data.json", "r") as f:
    data_json = json.load(f)

with open("../json/softmax_label.json", "r") as f:
    label_json = json.load(f)

with open("../json/softmax_weights.json", "r") as f:
    weights_json = json.load(f)

# =========================
# Parse weights
# =========================

# shape = (C, 2)
W = np.array(weights_json["weights"])
b = np.array(weights_json["b"], dtype=np.float32)

print("W shape =", W.shape)
print(W)

# =========================
# Separate dataset by class
# =========================

x_red = []
y_red = []

x_blue = []
y_blue = []

x_green = []
y_green = []

data = data_json["data"]
labels = label_json["data"]

for i in range(len(data)):

    x = data[i]["X"]
    y = data[i]["Y"]

    label = labels[i]["label"]

    if label == 0:
        x_red.append(x)
        y_red.append(y)

    elif label == 1:
        x_blue.append(x)
        y_blue.append(y)

    elif label == 2:
        x_green.append(x)
        y_green.append(y)

# =========================
# Create mesh grid
# =========================

x_min = -5
x_max = 15

y_min = -5
y_max = 15

resolution = 400

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, resolution),
    np.linspace(y_min, y_max, resolution)
)

# =========================
# Build input grid
# =========================

grid_points = np.c_[
    xx.ravel(),
    yy.ravel()
]

# shape:
# (num_points, 3)

# =========================
# Compute logits
# =========================

# W shape = (C,2

# Need transpose

logits = grid_points @ W.T + b

# shape:
# (num_points, C)

# =========================
# Predicted class
# =========================

Z = np.argmax(logits, axis=1)

Z = Z.reshape(xx.shape)

# =========================
# Plot
# =========================

plt.figure(figsize=(10,8))

# decision regions
plt.contourf(
    xx,
    yy,
    Z,
    alpha=0.25,
    levels=np.arange(W.shape[0] + 1) - 0.5
)

# decision boundaries
plt.contour(
    xx,
    yy,
    Z,
    colors='black',
    linewidths=1,
    levels=np.arange(W.shape[0]-1) + 0.5
)

# =========================
# Samples
# =========================

plt.scatter(
    x_red,
    y_red,
    c='red',
    marker='s',
    s=20,
    label='Class 0'
)

plt.scatter(
    x_blue,
    y_blue,
    c='blue',
    marker='o',
    s=20,
    label='Class 1'
)

plt.scatter(
    x_green,
    y_green,
    c='green',
    marker='^',
    s=20,
    label='Class 2'
)

# =========================
# Config
# =========================

plt.xlabel("X")
plt.ylabel("Y")

plt.title("Softmax Regression Decision Regions")

plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)

plt.grid(True)

plt.legend()

plt.show()

