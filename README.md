# Insurance Charges Neural Network

Built and trained neural network–based regression model using Keras to predict insurance cost based on each patients characters. From the results smoker patients tend to pay high cost of insurance charge.

## Dataset

The notebook loads the [Medical Cost Personal Dataset](https://github.com/TripleTen-DS/Dataset) directly from GitHub.

Features include:

- Age
- Sex
- BMI
- Number of children
- Smoking status
- Region

The target variable is `charges`.

## Notebook Contents

The notebook performs the following steps:

1. Loads and explores the insurance dataset.
2. One-hot encodes categorical features.
3. Splits data into training, validation, and test sets.
4. Standardizes numerical features.
5. Builds a fully connected neural network for regression.
6. Trains the model with early stopping and learning-rate reduction.
7. Evaluates validation and test performance using MSE and MAE.
8. Visualizes training and validation loss/MAE.

## Model Architecture

- Dense: 128 neurons, ReLU
- Dense: 64 neurons, ReLU
- Dense: 32 neurons, ReLU
- Dense: 1 neuron, linear output
- Optimizer: Adam
- Learning rate: `0.001`
- Loss: Mean Squared Error
- Metric: Mean Absolute Error

The notebook also saves the best validation model to `best_model.keras`.

## Requirements

- Python 3.9 or later
- NumPy
- SciPy
- pandas
- scikit-learn
- Matplotlib
- TensorFlow
- Jupyter Notebook or JupyterLab

## Setup

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas scikit-learn matplotlib tensorflow jupyter
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run the Notebook

```bash
jupyter notebook "neuralnetworksdeep_learning .ipynb"
```

Run all cells in order. An internet connection is required because the dataset is loaded from a remote CSV URL.

## Results

The notebook reports:

- Best validation loss
- Validation MSE and MAE
- Test MSE and MAE
- Sample actual and predicted insurance charges
- Training/validation loss and MAE plots
# Neural_network_deep_learning
