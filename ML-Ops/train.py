import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

data = pd.read_csv("houses.csv")

X = data[["area", "bedrooms", "bathrooms", "age", "distance"]]
y = data["price"]

model = LinearRegression()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))
print("Model trained and saved")