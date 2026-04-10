import pandas as pd  # Import pandas for data manipulation
import numpy as np  # Import numpy for numerical operations
import matplotlib.pyplot as plt  # Import matplotlib for plotting images

path = r"mnist_test.csv"  # Path to the MNIST CSV data file
df = pd.read_csv(path, header=None)  # Read the CSV file into a pandas DataFrame without headers

datalist = df.values.tolist()  # Convert the DataFrame to a list of lists

# Prepare a dictionary to collect up to 3 instances for each digit 1-9
instances = {digit: [] for digit in range(1, 10)}

# Search for up to 3 instances of each digit in the dataset
for row in datalist:
    label = row[0]
    if label in instances and len(instances[label]) < 3:
        instances[label].append(row[1:])
    # Stop early if all digits have 3 instances
    if all(len(v) == 3 for v in instances.values()):
        break

# Create a figure with 3 rows (instances) and 9 columns (digits 1-9)
fig, axis = plt.subplots(3, 9, figsize=(18, 6))

for digit in range(1, 10):
    for j in range(3):
        ax = axis[j, digit-1]
        if j < len(instances[digit]):
            image = np.array(instances[digit][j]).reshape(28, 28)
            ax.imshow(image, cmap='gray')
            if j == 0:
                ax.set_title(f"{digit}")  # Set column title only for the first row
        else:
            ax.axis('off')  # Hide axis if no image
        ax.axis('off')  # Hide axis ticks

plt.tight_layout()
plt.show()  # Display the plot with the images
