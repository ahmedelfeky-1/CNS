import numpy as np

# ---- Activation Function ----
def tanh(x):
    return np.tanh(x)

# ---- Inputs (modify if your assignment specifies values) ----
x = np.array([0.6, 0.1])

# ---- Random Weights in [-0.5, 0.5] ----
W1 = np.random.uniform(-0.5, 0.5, (2, 2))  # Input → Hidden
W2 = np.random.uniform(-0.5, 0.5, (1, 2))  # Hidden → Output

# ---- Biases ----
b1 = 0.5
b2 = 0.7

# ---- Forward Pass ----
z1 = np.dot(W1, x) + b1
a1 = tanh(z1)

z2 = np.dot(W2, a1) + b2
output = tanh(z2)

# ---- Output ----
print("Weights Input → Hidden:\n", W1)
print("\nWeights Hidden → Output:\n", W2)
print("\nHidden Layer Output:\n", a1)
print("\nFinal Network Output:\n", output)