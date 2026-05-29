import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("data.csv")

# Print dataset
print(df.head())

# Select X and Y values
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict values
y_pred = model.predict(X)

# Print coefficient
print("Coefficient:", model.coef_)

# Print intercept
print("Intercept:", model.intercept_)

# Plot scatter graph
plt.scatter(X.iloc[:,0], y)

# Plot regression line
plt.plot(X.iloc[:,0], y_pred)

# Add labels
plt.xlabel("X Values")
plt.ylabel("Y Values")

# Add title
plt.title("Regression Graph")

# Show graph
plt.show()