import pickle

model = pickle.load(open("model.pkl", "rb"))

print("Model loaded OK")
print("Number of inputs it expects:", model.n_features_in_)
print("Input names:", list(model.feature_names_in_))