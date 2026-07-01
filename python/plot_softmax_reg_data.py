import json
import matplotlib.pyplot as plt

# =========================
# Load input data
# =========================

with open("../json/softmax_data.json", "r") as f:
    data_json = json.load(f)

with open("../json/softmax_label.json", "r") as f:
    label_json = json.load(f)

# =========================
# Extract data by class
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

    # class 0 -> red square
    if label == 0:
        x_red.append(x)
        y_red.append(y)

    # class 1 -> blue circle
    elif label == 1:
        x_blue.append(x)
        y_blue.append(y)

    # class 2 -> green triangle
    elif label == 2:
        x_green.append(x)
        y_green.append(y)

# =========================
# Plot
# =========================

plt.figure(figsize=(8, 6))

# smaller point size: s=10

plt.scatter(
    x_red,
    y_red,
    c='red',
    marker='s',     # square
    s=10,
    label='Class 0'
)

plt.scatter(
    x_blue,
    y_blue,
    c='blue',
    marker='o',     # circle
    s=10,
    label='Class 1'
)

plt.scatter(
    x_green,
    y_green,
    c='green',
    marker='^',     # triangle
    s=10,
    label='Class 2'
)

plt.xlabel("X")
plt.ylabel("Y")

plt.title("Softmax Regression Dataset")

plt.legend()

plt.grid(True)

plt.xlim(-5, 15)
plt.ylim(-5, 15)

plt.show()