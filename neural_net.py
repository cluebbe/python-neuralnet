# Import numpy for numerical operations
import numpy as np

# Sigmoid activation function
def sigmoid(x):
    """
    Compute the sigmoid activation for the input x.
    """
    return 1 / (1 + np.exp(-x))

# Forward pass through the neural network
def test(input_vector, w_input_hidden, w_hidden_output):
    """
    Propagate input through the network.
    Args:
        input_vector (np.ndarray): Input vector
        w_input_hidden (np.ndarray): Weights from input to hidden layer
        w_hidden_output (np.ndarray): Weights from hidden to output layer
    Returns:
        np.ndarray: Output vector from the network
    """
    # Reshape input to column vector
    x = input_vector.reshape(-1, 1)
    # Calculate signals into hidden layer
    hidden_inputs = np.dot(w_input_hidden, x)
    # Apply sigmoid activation to hidden layer
    hidden_outputs = sigmoid(hidden_inputs)
    # Calculate signals into output layer
    final_inputs = np.dot(w_hidden_output, hidden_outputs)
    # Apply sigmoid activation to output layer
    final_outputs = sigmoid(final_inputs)
    # Return as 1D numpy array
    return final_outputs.flatten()
