# Alloy Hardness Prediction and Optimization Using Neural Networks and Differential Evolution

## Overview

This project investigates the prediction and optimization of alloy hardness based on the composition of five constituent metals.

Given a dataset containing different combinations of five metals and their experimentally measured hardness values, the objective is to:

1. Learn the relationship between metal composition and alloy hardness using neural networks.
2. Approximate the underlying hardness function.
3. Find an optimal combination of the five metals that maximizes predicted hardness while satisfying composition constraints.

The project combines **Neural Architecture Search (NAS), supervised deep learning, and Differential Evolution (DE)** to approach this problem.

## Problem Formulation

Let \(A,B,C,D,E\) represent the concentrations of five constituent metals.

The objective is to maximize the predicted alloy hardness:

\[
\max_{A,B,C,D,E} f(A,B,C,D,E)
\]

subject to the following constraints:

**Composition bounds:**

\[ 1 \leq A \leq 5 \]

\[
0.5 \leq B \leq 4
\]

\[
0.2 \leq C \leq 3
\]

\[
0 \leq D \leq 2
\]

\[
0.1 \leq E \leq 1
\]

**Total composition constraint:**

\[
A+B+C+D+E \leq 8
\]

Here, \(f\) is the unknown hardness function approximated by a trained neural network.

## Methodology

### 1. Neural Architecture Search

A Genetic Algorithm (GA) is implemented to explore different neural network architectures.

Each individual in the genetic population represents a neural network architecture, encoded as a sequence of hidden layers. Each layer specifies:

- Number of neurons.
- Activation function.

The architecture search considers:

- Different numbers of hidden layers, up to four.
- Different layer widths.
- ReLU, Tanh, and ELU activation functions.

The genetic algorithm uses the following operations:

**Initialization:** Randomly generate neural network architectures.

**Evaluation:** Train each candidate architecture and evaluate its performance using validation loss.

**Selection and elitism:** Retain the better-performing individuals.

**Crossover:** Combine parts of two parent architectures to generate offspring.

**Mutation:** Randomly modify an existing layer or introduce a new hidden layer.

The selected architecture is subsequently used for hardness prediction.

The NAS implementation is provided in `NAS.py`. It is a standalone implementation and currently contains synthetic data generation for testing the search procedure.

### 2. Neural Network-Based Hardness Prediction

The primary prediction model is implemented in `alloy.ipynb`.

The input consists of five metal concentrations:

\[
X=[A,B,C,D,E]
\]

The output is a scalar representing the predicted hardness:

\[
\hat{y}=f_\theta(A,B,C,D,E)
\]

The dataset is divided into training and validation subsets, using an 80/20 split.

Standardization is applied independently to the input features and target values. The scalers are fitted exclusively on the training data.

The final network architecture is:

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 5 | - |
| Hidden 1 | 128 | ReLU |
| Hidden 2 | 32 | Tanh |
| Hidden 3 | 128 | ELU |
| Hidden 4 | 128 | ReLU |
| Output | 1 | Linear |

**Training configuration:**

- Optimizer: Adam
- Learning rate: 0.0003
- Weight decay: 0.0001
- Loss function: Mean Squared Error (MSE)
- Batch size: 32
- Training epochs: 90

The trained network serves as a surrogate model of the underlying alloy hardness function. This allows the optimization algorithm to evaluate candidate compositions without requiring additional physical experiments.

### 3. Differential Evolution Optimization

Differential Evolution is employed to maximize the hardness predicted by the neural network.

Each individual in the population represents a candidate alloy composition:

\[
\mathbf{x}=[A,B,C,D,E]
\]

The algorithm uses three principal operations:

**Mutation**

A mutant vector is generated using the difference between two population members:

\[
\mathbf{v}_i =
\mathbf{x}_{r_1}
+
F(\mathbf{x}_{r_2}-\mathbf{x}_{r_3})
\]

where \(F\) is the scale factor and \(r_1,r_2,r_3\) are distinct population indices.

**Recombination**

The mutant vector is combined with the original individual according to the crossover probability \(CR\).

**Selection**

The candidate with the higher predicted hardness survives:

\[
\mathbf{x}_i^{(t+1)}
=
\begin{cases}
\mathbf{u}_i, & f(\mathbf{u}_i)\geq f(\mathbf{x}_i)\\
\mathbf{x}_i, & \text{otherwise}
\end{cases}
\]

Here, \(f\) is the neural network's predicted hardness.

#### Constraint Handling Through a Repair Mechanism

An important part of this implementation is its custom repair mechanism.

Differential Evolution can generate individuals that violate the composition bounds or the total composition constraint.

Instead of simply discarding all infeasible candidates, the algorithm attempts to repair them.

The repair procedure operates as follows:

1. Identify violations of individual upper and lower composition bounds.
2. Record the number of violations associated with each metal.
3. Correct individual concentrations that exceed their permitted bounds.
4. If the total composition exceeds 8, reduce concentrations while respecting their lower bounds.
5. If the total composition is below 8, increase concentrations while respecting their upper bounds.
6. Use accumulated violation statistics to prioritize which components should be adjusted.

The violation statistics are maintained separately for upper and lower bounds.

This approach introduces a history-dependent repair strategy that uses information accumulated during optimization to guide subsequent corrections.

**Differential Evolution configuration:**

| Parameter | Value |
|---|---:|
| Population size | 10 |
| Scale factor (\(F\)) | 1.0 |
| Crossover rate (\(CR\)) | 0.5 |
| Maximum iterations | 1000 |
| Stagnation limit | 300 |
| Number of decision variables | 5 |

## 4. Alternative Physics-Informed Approach

The project also includes `alloy_physics.ipynb`, which investigates an alternative prediction model incorporating additional structural and physical information.

This approach differs from the primary model in several ways:

**Composition normalization**

The input compositions are normalized to a total of 8:

\[
\mathbf{x}_{norm}
=
\frac{8\mathbf{x}}{\sum_i x_i}
\]

**Quadratic feature expansion**

The model explicitly constructs linear, squared, and pairwise interaction features:

\[
[A,B,C,D,E,A^2,\ldots,E^2,AB,\ldots,DE]
\]

This produces 20 features.

**Physics-informed architecture**

A neural network with two hidden layers (128 and 64 neurons) is trained using these expanded features.

**Gradient-based physical regularization**

The training objective includes an additional penalty discouraging positive gradients with respect to the fourth and fifth components:

\[
L =
L_{\mathrm{MSE}}
+
\lambda_{\mathrm{phys}}L_{\mathrm{phys}}
\]

where:

\[
L_{\mathrm{phys}}
=
\operatorname{mean}(\max(0,\partial f/\partial D))
+
\operatorname{mean}(\max(0,\partial f/\partial E))
\]

This encourages the learned model to respect the assumed decreasing relationships between these components and predicted hardness.

The same Differential Evolution framework is subsequently applied to this alternative model.

## 5. Quadratic Response Surface Analysis

In addition to neural network modeling, `alloy_physics.ipynb` includes a polynomial regression experiment.

A second-degree polynomial model is fitted to the alloy dataset to investigate the relationship between individual metal concentrations, their squared terms, and pairwise interactions.

The resulting approximate response surface is:

\[
\begin{aligned}
f(A,B,C,D,E)\approx {}&
185.91-1.41A^2-1.63C^2\\
&-3.66D^2-11.50E^2\\
&+1.76AB+1.88AE\\
&-1.69BE+2.01CD\\
&+1.29CE+2.35DE
\end{aligned}
\]

The expression displays the principal terms of the fitted model; smaller linear and interaction terms are omitted.

The negative quadratic coefficients provide evidence of concavity in the corresponding individual directions. This analysis also helps interpret the learned relationships and the optimization landscape.

## Repository Structure

```text
.
├── NAS.py
├── alloy.ipynb
├── alloy_physics.ipynb
├── alloy_hardness.csv
├── best.txt
└── best_class.pkl
```

| File | Description |
|---|---|
| `NAS.py` | Genetic Algorithm-based Neural Architecture Search implementation. |
| `alloy.ipynb` | Main neural network training and Differential Evolution optimization workflow. |
| `alloy_physics.ipynb` | Physics-informed neural network, polynomial regression, and alternative optimization workflow. |
| `alloy_hardness.csv` | Input dataset containing alloy compositions and measured hardness values. |
| `best.txt` | Exported optimization results and convergence histories, if generated. |
| `best_class.pkl` | Serialized optimization results and population statistics, if generated. |

The result files are generated by running the corresponding optimization notebook.

## Installation

The project uses Python and the following libraries:

- NumPy
- Pandas
- PyTorch
- Scikit-learn
- Matplotlib

Install the dependencies using:

```bash
pip install numpy pandas torch scikit-learn matplotlib jupyter
```

## Running the Project

### 1. Prepare the dataset

Place `alloy_hardness.csv` in the project directory.

The CSV file must contain the following columns:

```text
A, B, C, D, E, Hardness
```

### 2. Run the primary workflow

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
alloy.ipynb
```

Execute the notebook cells sequentially to:

1. Load and preprocess the dataset.
2. Train the neural network.
3. Evaluate the prediction model.
4. Run Differential Evolution.
5. Inspect the optimal composition and predicted hardness.
6. Save the optimization results.

### 3. Run the physics-informed experiment

Open:

```text
alloy_physics.ipynb
```

Execute its cells to train the alternative physics-informed model, perform polynomial regression, and optimize the predicted hardness using Differential Evolution.

### 4. Run Neural Architecture Search

Execute:

```bash
python NAS.py
```

This runs the standalone genetic architecture search experiment using its current synthetic dataset.

## Results and Visualization

The notebooks provide several visualizations and diagnostic outputs:

- Training and validation loss curves.
- Best fitness progression during optimization.
- Mean population fitness progression.
- Comparison between best and mean fitness.
- Optimal metal composition.
- Cumulative composition.
- Distribution of fitness values.
- Upper and lower constraint violation statistics.

The optimization results include:

- Best predicted hardness.
- Best candidate composition.
- Feasibility of the resulting solution.
- Total composition.
- Historical constraint violation statistics.
- Optimization convergence histories.

## Notes and Limitations

- The neural network predicts hardness based on the available experimental dataset; optimization results are predictions rather than experimentally verified measurements.
- The repair mechanism uses accumulated constraint violation statistics, making the repair process dependent on optimization history.
- The NAS implementation is currently a standalone experiment using synthetic data and is not automatically connected to the final model in `alloy.ipynb`.
- The physics-informed model represents an alternative modeling approach rather than a continuation of the primary neural network architecture.
- The polynomial response surface is an approximation and its reported expression omits smaller fitted terms.
- Reproducing the results requires the original dataset and compatible execution environments.

## Objective

The central objective of this project is to demonstrate how neural networks can approximate complex material-property relationships and how population-based evolutionary optimization can exploit these approximations to identify promising material compositions under practical constraints.

By combining data-driven prediction, evolutionary search, constraint repair, and physics-informed modeling, the project explores an integrated computational approach to alloy composition optimization.
