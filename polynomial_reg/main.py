import pandas as pd;
import matplotlib.pyplot as plt;
import numpy as np
import math



dataset = "linear_reg/dataset/Salary_Data.csv"

df = (pd.read_csv(dataset))

experience = "Years of Experience"
salary = "Salary"
title = "Job Title"

keywords = [
    "Engineer",
    "Analyst",
    "Manager",
    "Coordinator",
    "Scientist",
    "Developer",
    "Consultant",
    "Designer"
]

def categorize(title):

    for keyword in keywords:
        if keyword.lower() in title.lower():
            return keyword

    return None


pattern = "|".join(keywords)

df = df.dropna(subset=[experience, salary, title])
df = df[df[title].str.contains(pattern, case=False, na=False)]

data = df.head(100).copy()
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

data["Job Category"] = data[title].apply(categorize)
category_salary = data.groupby("Job Category")[salary].mean()

plt.figure(figsize=(10, 5))

plt.bar(category_salary.index, category_salary.values)

plt.xlabel("Job Category")
plt.ylabel("Average Salary")
plt.title("Average Salary by Job Category")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y")

plt.tight_layout()
plt.show()

data = pd.get_dummies(data, columns=["Job Category"], dtype=int)

split = int(len(data) * 0.8)

train_data = data.iloc[:split].copy()
test_data = data.iloc[split:].copy()

min_age = train_data[experience].min()
max_age = train_data[experience].max()

train_data[experience] = (
    (train_data[experience] - min_age) / (max_age - min_age)
)

test_data[experience] = (
    (test_data[experience] - min_age) / (max_age - min_age)
)




print("Training rows:", len(train_data))
print("Testing rows:", len(test_data))

print(max_age, min_age)




features = [experience] + [
    col for col in data.columns
    if col.startswith("Job Category_")
]


def loss_vector(weights, b, X, y):    
    y_pred = np.dot(X, weights) + b
    errors = y - y_pred

    return np.mean(errors ** 2)

def descent_vector(weights, b, X, y, L):

    y_pred = np.dot(X, weights) + b
    errors = y - y_pred

    weights_des = -(2 / len(y)) * np.dot(X.T, errors)
    b_des = -(2 / len(y)) * np.sum(errors)

    weights = weights - L * weights_des
    b = b - L * b_des

    return weights, b

def predict(x, weights, b):
    return np.dot(weights, x) + b

X = train_data[features].to_numpy(dtype=float)
y = train_data[salary].to_numpy(dtype=float)

n_samples, n_features = X.shape

X_poly = [X]

X_poly.append(X ** 2)

for i in range(n_features):
    for j in range(i + 1, n_features):
        interaction = (X[:, i] * X[:, j]).reshape(-1, 1)
        X_poly.append(interaction)

X = np.concatenate(X_poly, axis=1)

print(X.shape)

weights = np.zeros(X.shape[1])
b = 0

L = 0.01
loop = 5000

loss_history = []

for i in range(loop):

    weights, b = descent_vector(weights, b, X, y, L)

    current_loss = loss_vector(weights, b, X, y)
    loss_history.append(current_loss)

    if i % 100 == 0:
        print("Iteration:", i, "Loss:", current_loss)



print("Weights:", weights)
print("Bias:", b)

with open("linear_reg/parameters.csv", "a") as f:
    f.write(f"{weights},{b}\n")

X_test = test_data[features].to_numpy(dtype=float)
y_test = test_data[salary].to_numpy(dtype=float)

n_features = X_test.shape[1]

X_test_poly = [X_test, X_test ** 2]

for i in range(n_features):
    for j in range(i + 1, n_features):
        interaction = (X_test[:, i] * X_test[:, j]).reshape(-1, 1)
        X_test_poly.append(interaction)

X_test = np.concatenate(X_test_poly, axis=1)

predicted = np.dot(X_test, weights) + b

errors = y_test - predicted

mae = np.mean(np.abs(errors))
rmse = np.sqrt(np.mean(errors ** 2))

for actual, pred, error in zip(y_test, predicted, errors):
    print(
        f"Actual: {actual:.2f} | "
        f"Predicted: {pred:.2f} | "
        f"Error: {abs(error):.2f}"
    )

print("\nTEST RESULTS")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

plt.figure(figsize=(8, 5))

plt.scatter(
    train_data[experience] * 25,
    train_data[salary],
    label="Training Data"
)

plt.scatter(
    test_data[experience] * 25,
    test_data[salary],
    label="Testing Data"
)

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Experience vs Salary")
plt.legend()
plt.grid()
plt.show()        
        
    
    
keywords = [
    "Engineer", "Analyst", "Manager", "Coordinator",
    "Scientist", "Developer", "Consultant", "Designer"
]

for k, keyword in enumerate(keywords):
    print(keyword, k)

job = int(input("Select job category: "))

if job < 0 or job > 7:
    job = 0

age = int(input("Enter experience (Max 25): "))

if age < 0 or age > 25:
    print("Experience must be between 0 and 25")
    exit()

age = age / 25

# Original 9 features
x = np.array([age] + [int(i == job) for i in range(8)], dtype=float)

# Generate polynomial features
x_poly = [x, x ** 2]

for i in range(len(x)):
    for j in range(i + 1, len(x)):
        x_poly.append(np.array([x[i] * x[j]]))

# Combine into a single vector
x_poly = np.concatenate(x_poly)

# Predict
ans = np.dot(x_poly, weights) + b

print(f"Predicted Salary: {ans:.2f}")
    