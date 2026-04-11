import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_prepare_data(path):
	"""
	Reads, splits, and normalizes the MNIST data.
	Args:
		path (str): Path to the CSV data file.
	Returns:
		tuple: (training_data, test_data, training_labels, test_labels)
	"""
	df = pd.read_csv(path, header=None)
	datalist = df.values.tolist()
	label_list = [row[0] for row in datalist]
	data_list = [row[1:] for row in datalist]
	training_data, test_data, training_labels, test_labels = train_test_split(
		np.array(data_list), np.array(label_list), test_size=0.2, random_state=42, shuffle=True
	)
	training_data = np.asarray(training_data)/255 * 0.99 + 0.01
	test_data = np.asarray(test_data)/255 * 0.99 + 0.01
	return training_data, test_data, training_labels, test_labels