import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Sample data
data = {
    "distance": [5, 10, 15, 7, 12, 20],
    "signals": [2, 5, 8, 3, 6, 10],
    "traffic": ["low", "medium", "high", "low", "medium", "high"]
}

df = pd.DataFrame(data)

X = df[['distance', 'signals']]
y = df['traffic']

model = RandomForestClassifier()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))

print("✅ model.pkl created")