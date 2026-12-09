import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

FEATURES = ["area", "bedrooms", "bathrooms", "age", "distance"]

# Load and clean the data
data = pd.read_csv("houses.csv")
data = data.drop_duplicates().dropna()
print("Rows after cleaning:", len(data))

X = data[FEATURES]
y = data["price"]

# Split: 80% for training, 20% kept aside as unseen test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Training rows:", len(X_train))
print("Testing rows :", len(X_test))

# Train only on the training split
model = LinearRegression()
model.fit(X_train, y_train)

pickle.dump(model, open("model.pkl", "wb"))
print("Model trained and saved")
