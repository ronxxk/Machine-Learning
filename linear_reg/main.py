import pandas as pd;
import matplotlib.pyplot as plt;
import numpy as np
import math

choice = int(input("1 for Train, 2 for Prediction: "))
if choice == 1:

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

    def loss(weights, b, points):

        total_error = 0
        n = len(points)

        for i in range(n):

            x = points.iloc[i][features].values.astype(float)
            y = points.iloc[i][salary]

            y_pred = np.dot(weights, x) + b

            total_error += (y - y_pred) ** 2

        return total_error / n

        
    def descent(weights, b_now, points, L):

        n = len(points)

        weights_des = np.zeros(len(weights))
        b_des = 0

        for i in range(n):

            x = points.iloc[i][features].values.astype(float)
            y = points.iloc[i][salary]

            error = y - (np.dot(weights, x) + b_now)

            weights_des += -(2/n) * x * error
            b_des += -(2/n) * error

        weights = weights - weights_des * L
        b = b_now - b_des * L

        return weights, b

    def predict(x, weights, b):
        return np.dot(weights, x) + b

    weights = np.zeros(len(features))
    b = 0

    loop = 5000
    L = 0.01

    print("Initial Loss:", loss(weights, b, train_data))

    loss_history = []


    for i in range(loop):

        weights, b = descent(weights, b, train_data, L)
        current_loss = loss(weights, b, train_data)
        loss_history.append(current_loss)

        if i % 100 == 0:
            print("Iteration:", i, "Loss:", current_loss)


    print("Weights:", weights)
    print("Bias:", b)

    with open("linear_reg/parameters.csv", "a") as f:
        f.write(f"{weights},{b}\n")

    mae = 0
    rmse = 0

    for i in range(len(test_data)):

        x = test_data.iloc[i][features].values.astype(float)
        actual = test_data.iloc[i][salary]

        predicted = predict(x, weights, b)

        error = actual - predicted

        mae += abs(error)
        rmse += error ** 2

        print(
            f"Actual: {actual:.2f} | "
            f"Predicted: {predicted:.2f} | "
            f"Error: {abs(error):.2f}"
        )

    mae /= len(test_data)
    rmse = math.sqrt(rmse / len(test_data))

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
    

        
    
    
    
else:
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
    k = 0
    for i in keywords:
        print(i, k)
        k += 1
    job = int(input("type int for the job (default 0): "))
    
    if job < 0 or job > 7:
        job = 0
    age = int(input("Enter the Experience in the field (Max 25): "))
    age = age / 25 if age <= 25 else 1
    if age < 0 or age > 25:
        print("Experience must be between 0 and 25")
        exit()    
    age = np.array([age])
    l = [0] * 8
    
    l[job] = 1 
    arr_fe = np.array([
    105797.56515529, -2065.97702887, 25967.88972158, 
    -21433.40831102, -107.64295992, -2830.08885478, 
    20764.32897523, 3447.22769843
    ])
    arr_age = np.array([27003.81393604])
    arr2 = np.array(l)
    
    ans = (arr_fe @ arr2) + (arr_age @ age) + 50746.14317669435
    print(ans)
    
    
    