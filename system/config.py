"""FedIHSC settings shared by the CNN client and server."""

HISTORY = 5
UPDATE_GAP = 10
CLUSTER_ROUND = 25
CLUSTERS = 10

# Convolutional kernels use (output, input, spatial) modes.
# Linear weights use (output, input) modes. Biases pass through unchanged.
CLIENT_RANKS = {
    "base.conv1.0.weight": (10, 3, 20),
    "base.conv2.0.weight": (20, 10, 20),
    "base.fc1.0.weight": (30, 40),
    "head.weight": (10, 30),
}
SERVER_RANKS = {
    "base.conv1.0.weight": (15, 3, 25),
    "base.conv2.0.weight": (25, 15, 25),
    "base.fc1.0.weight": (50, 100),
    "head.weight": (10, 50),
}
