import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# Load Dataset

df = pd.read_csv('diabetes.csv')

# Features and Target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
# Save Model
pickle.dump(model, open('diabetes_model.pkl', 'wb'))

print('Model Trained and Saved Successfully')