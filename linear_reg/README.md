# Salary Prediction Using Multiple Linear Regression

A machine learning project that predicts salaries based on years of experience and job category using **Multiple Linear Regression implemented from scratch in Python**.

The project explores the fundamentals of machine learning, including data preprocessing, feature engineering, gradient descent, model evaluation and data visualisation.

## Features

- Multiple Linear Regression implemented from scratch.
- Batch Gradient Descent for model training.
- One-hot encoding for categorical job titles.
- Min-Max scaling for numerical features.
- Manual 80/20 training and testing split.
- Salary predictions based on experience and job category.
- Model evaluation using MAE and RMSE.
- Visualisation of training and prediction results.

## Tech Stack

- **Python** – Programming language
- **NumPy** – Mathematical operations and weight calculations
- **Pandas** – Data manipulation and preprocessing
- **Matplotlib** – Data visualisation

## How It Works

### 1. Data Preprocessing

The dataset is cleaned by removing missing values and filtering relevant job titles.

Job titles are grouped into eight broad categories:

- Engineer
- Analyst
- Manager
- Coordinator
- Scientist
- Developer
- Consultant
- Designer

Categorical features are converted into numerical representations using One-Hot Encoding.

### 2. Feature Scaling

Years of experience is scaled using Min-Max Normalisation:

\[
X_{scaled} = \frac{X-X_{min}}{X_{max}-X_{min}}
\]

The scaling parameters are calculated using the training dataset and reused for the testing dataset.

### 3. Model

The project uses Multiple Linear Regression.

\[
\hat{y} = w_1x_1+w_2x_2+\dots+w_nx_n+b
\]

Where:

- \(\hat{y}\) = Predicted salary
- \(x\) = Input features
- \(w\) = Model weights
- \(b\) = Bias

### 4. Training

The model is trained using Batch Gradient Descent.

Mean Squared Error (MSE) is used as the loss function:

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

Weights and bias are iteratively updated to minimise the loss.

### 5. Evaluation

The model is evaluated on a separate testing dataset using:

- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalising larger errors more heavily.

### 6. Visualisation

Matplotlib is used to generate graphs for analysing the dataset and model:

- Experience vs Salary
- Actual vs Predicted Salary
- Residual Plot
- Gradient Descent Loss Curve
- Feature Coefficients
- Average Salary by Job Category

## Project Structure

```text
linear_reg/
│
├── dataset/
│   └── Salary_Data.csv
│
├── graphs/
│
├── parameters.csv
│
├── main.py
│
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ronxxk/Machine-Learning/tree/main/linear_reg
```

Navigate to the project directory:

```bash
cd linear_reg
```

Install dependencies:

```bash
pip install numpy pandas matplotlib
```

## Usage

Run the main Python file:

```bash
python main.py
```

The program provides two options:

1. **Train:** Preprocesses the dataset, trains the model and evaluates its performance.
2. **Prediction:** Takes years of experience and job category as input to predict salary.

## Learning Outcomes

Through this project, I explored:

- Implementing machine learning algorithms without Scikit-learn.
- Understanding the mathematics behind linear regression.
- Implementing gradient descent and loss functions.
- Working with numerical and categorical features.
- Understanding training and testing datasets.
- Evaluating regression models.
- Visualising model performance.

## Future Improvements

- Implement NumPy vectorisation to optimise gradient descent.
- Experiment with different learning rates and hyperparameters.
- Improve model performance through feature engineering.
- Compare predictions across different job categories.
- Experiment with additional regression algorithms.
- Add more graphs

---

**Built as a hands-on project to understand the fundamentals of Machine Learning by implementing algorithms from scratch.**