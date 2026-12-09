import pandas as pd
import pickle
from sklearn.model_selection import train_test_split

FEATURES = ["area", "bedrooms", "bathrooms", "age", "distance"]

# Load the saved model
model = pickle.load(open("model.pkl", "rb"))
print("Model loaded OK")
print("Number of inputs it expects:", model.n_features_in_)
print("Input names:", list(model.feature_names_in_))

# Recreate the same split used in train.py (same cleaning, same random_state)
data = pd.read_csv("houses.csv").drop_duplicates().dropna()
X = data[FEATURES]
y = data["price"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Predict on the unseen test houses and compare with the real prices
predicted = model.predict(X_test)

print("\nUnseen test houses: actual vs predicted price (lakhs)")
for actual, pred in zip(y_test, predicted):
    print(f"  actual: {actual:6.1f}   predicted: {pred:6.1f}")
