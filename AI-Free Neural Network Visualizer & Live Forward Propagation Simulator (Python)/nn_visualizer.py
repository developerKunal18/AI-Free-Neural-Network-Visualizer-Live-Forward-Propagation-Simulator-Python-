import math
import random
import os
import time

def clear():
    os.system("cls" if os.name == "nt" else "clear")

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def init_network(layer_sizes):
    """Creates weights for each layer."""
    network = []
    for i in range(len(layer_sizes)-1):
        layer = []
        for _ in range(layer_sizes[i+1]):
            # weights for each neuron equal to neurons in previous layer
            weights = [random.uniform(-1, 1) for _ in range(layer_sizes[i])]
            bias = random.uniform(-1, 1)
            layer.append({"weights": weights, "bias": bias})
        network.append(layer)
    return network

def forward(network, inputs):
    """Forward propagate through network."""
    outputs_per_layer = [inputs]
    current = inputs

    for layer in network:
        new_values = []
        for neuron in layer:
            total = sum(w*x for w, x in zip(neuron["weights"], current)) + neuron["bias"]
            activated = sigmoid(total)
            new_values.append(activated)
        outputs_per_layer.append(new_values)
        current = new_values

    return outputs_per_layer

def draw_network(layer_sizes, activations):
    """Draw an ASCII neural network with activation values."""
    clear()
    print("🧠 Neural Network Visualization\n")

    max_width = max(layer_sizes)

    for layer_i, layer_act in enumerate(activations):
        print(f"Layer {layer_i} ({len(layer_act)} neurons):")
        scaled = [f"{a:.3f}" for a in layer_act]

        # center align neurons
        left_pad = (max_width - len(scaled)) // 2
        print("   " * left_pad + "   ".join(scaled))
        print()

def main():
    print("🧠 AI-Free Neural Network Visualizer (Day 50)")
    print("Define your network structure.")
    print("Example: 3 4 2 1 (means 3->4->2->1 layers)")
    layers = input("Enter layer sizes: ").strip().split()
    
    try:
        layer_sizes = [int(x) for x in layers]
    except:
        print("❌ Invalid layer size input.")
        return
    
    if len(layer_sizes) < 2:
        print("❌ Need at least input and output layer.")
        return

    # initialize network
    network = init_network(layer_sizes)

    # get input vector
    inp = input(f"Enter {layer_sizes[0]} input values separated by space: ").split()
    try:
        inputs = [float(x) for x in inp]
    except:
        print("❌ Invalid input values.")
        return

    print("\n🚀 Running forward propagation...\n")
    time.sleep(1)

    # forward pass (step-by-step)
    activations = forward(network, inputs)

    for i, layer_act in enumerate(activations):
        draw_network(layer_sizes, activations[:i+1])
        print("Press Enter for next layer...")
        input()

    print("🎉 Forward propagation complete!")
    print("Final output:", activations[-1])

if __name__ == "__main__":
    main()
