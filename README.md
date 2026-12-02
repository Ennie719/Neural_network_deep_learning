# Insurance Charges Neural Network

This project develops a neural network–based regression model with MSE loss metric MAE to predict individual medical insurance charges using the Medical Cost Personal Dataset, which includes demographic and health-related features such as age, BMI, smoking status, and region . Cleaned and prepared the dataset for the model development. The validation dataset monitored with 100 epoch with batch size =16. The best model was achieved at Epoch 96/100 31911356.00000, loss: 20934524.0000 - mae: 2749.9292 - val_loss: 31911356.0000 - val_mae: 3212.5005 - lr: 2.5000e-04. Visualized the comparision of validation and training set, MAE and MSE loss.The results show that the validation set outperforms the test set numerically, which could suggest slight overfitting. However, the loss curves indicate that both training and validation losses(MSE()) decrease in parallel, with no significant divergence. This pattern suggests stable learning and good generalization rather than severe overfitting.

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
