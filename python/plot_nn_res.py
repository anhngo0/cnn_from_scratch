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

with open("../json/nn_weights.json", "r") as f:
    weight_json = json.load(f)

# =========================================================
# Load weights
# =========================================================

# W0 = np.array(weight_json["W0"], dtype=np.float32)
# b0 = np.array(weight_json["b0"], dtype=np.float32)

# W1 = np.array(weight_json["W1"], dtype=np.float32)
# b1 = np.array(weight_json["b1"], dtype=np.float32)

# W2 = np.array(weight_json["W2"], dtype=np.float32)
# b2 = np.array(weight_json["b2"], dtype=np.float32)

W0 = np.array(
    weight_json["layer_0"]["weights"],
    dtype=np.float32
)

b0 = np.array(
    weight_json["layer_0"]["bias"],
    dtype=np.float32
)


W1 = np.array(
    weight_json["layer_2"]["weights"],
    dtype=np.float32
)

b1 = np.array(
    weight_json["layer_2"]["bias"],
    dtype=np.float32
)


W2 = np.array(
    weight_json["layer_4"]["weights"],
    dtype=np.float32
)

b2 = np.array(
    weight_json["layer_4"]["bias"],
    dtype=np.float32
)

print("W0 shape =", W0.shape)
print("W1 shape =", W1.shape)
print("W2 shape =", W2.shape)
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
# Activation functions
# =========================================================

def relu(x):

    return np.maximum(0, x)

def softmax(z):

    z = z - np.max(z, axis=1, keepdims=True)

    exp_z = np.exp(z)

    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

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
[ x, y]
"""

grid_points = np.c_[

    xx.ravel(),

    yy.ravel()
]

# -------------------------
# Hidden layer
# -------------------------

Z0 = grid_points @ W0 + b0

A0 = relu(Z0)

# -------------------------
# Hidden layer
# -------------------------

Z1 = A0 @ W1 + b1

A1 = relu(Z1)

# -------------------------
# Output layer
# -------------------------

Z2 = A1 @ W2 + b2

P = softmax(Z2)

# -------------------------
# Predicted class
# -------------------------

Z = np.argmax(P, axis=1)

Z = Z.reshape(xx.shape)

# =========================================================
# Plot
# =========================================================

plt.figure(figsize=(9,9))

# =========================================================
# Decision regions
# =========================================================

plt.contourf(
    xx,
    yy,
    Z,
    alpha=0.25,
    levels=np.arange(W2.shape[1] + 1) - 0.5
)

# =========================================================
# Decision boundaries
# =========================================================

plt.contour(

    xx,
    yy,
    Z,

    colors='black',

    linewidths=1.0,

    levels=np.arange(W2.shape[0] - 1) + 0.5
)

print(np.unique(Z))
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