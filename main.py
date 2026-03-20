from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.model import train_random_forest
from src.evaluate import evaluate_model
import joblib

# Load dataset
df = load_data("data/creditcard.csv")

# Preprocess
X_train, X_test, y_train, y_test = preprocess_data(df)

# Train model
model = train_random_forest(X_train, y_train)

# Evaluate model
evaluate_model(model, X_test, y_test)

# Save model
joblib.dump(model, "models/fraud_model.pkl")

print("Model saved successfully!")