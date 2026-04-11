import numpy as np  # Import numpy for numerical operations
import pandas as pd  # Import pandas for data manipulation
from sklearn.model_selection import train_test_split  # Import train_test_split for splitting data

def load_and_prepare_data(path):
	"""
	Reads, splits, and normalizes the MNIST data.
	Args:
		path (str): Path to the CSV data file.
	Returns:
		tuple: (training_data, test_data, training_labels, test_labels)
	"""
	df = pd.read_csv(path, header=None)  # Read the CSV file into a pandas DataFrame without headers
	datalist = df.values.tolist()  # Convert the DataFrame to a list of lists
	label_list = [row[0] for row in datalist]  # Extract the first element of each row as labels
	data_list = [row[1:] for row in datalist]  # Extract the remaining elements of each row as data
	training_data, test_data, training_labels, test_labels = train_test_split(
		np.array(data_list),  # Convert data list to numpy array for splitting
		np.array(label_list),  # Convert label list to numpy array for splitting
		test_size=0.2,  # Use 20% of the data for testing
		random_state=42,  # Set random seed for reproducibility
		shuffle=True  # Shuffle the data before splitting
	)
	training_data = np.asarray(training_data)/255 * 0.99 + 0.01  # Normalize training data to [0.01, 1.0]
	test_data = np.asarray(test_data)/255 * 0.99 + 0.01  # Normalize test data to [0.01, 1.0]
	return training_data, test_data, training_labels, test_labels  # Return the split and normalized data and labels

if __name__ == "__main__":
    from show_data import visualize_datalist  # Import the visualization function
    # Load and prepare data
    training_data, test_data, training_labels, test_labels = load_and_prepare_data("mnist_test.csv")
    # Combine labels and data for visualization (as in the original datalist format)
    training_datalist = [[int(label)] + list(vec) for label, vec in zip(training_labels, training_data)]
    test_datalist = [[int(label)] + list(vec) for label, vec in zip(test_labels, test_data)]
    print("Displaying training data samples:")
    visualize_datalist(training_datalist, title="Training")
    print("Displaying test data samples:")
    visualize_datalist(test_datalist, title="Test")