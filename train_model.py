import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Generate a simple past-batch dataset so the model can learn mark patterns
np.random.seed(42)
rows = 400

attendance = np.random.randint(1, 6, rows)       # out of 5
assignment = np.random.randint(1, 6, rows)       # out of 5
internal = np.random.randint(4, 16, rows)        # out of 15
model_exam = np.random.randint(15, 76, rows)     # out of 75
prev_sem = np.random.randint(35, 96, rows)       # percentage

# Typical semester outcome with small natural variation
noise = np.random.normal(0, 3.5, rows)
final_pct = (
    attendance
    + assignment
    + internal
    + (model_exam * 0.85)
    + (prev_sem * 0.15)
    + noise
)
final_pct = np.clip(final_pct, 0, 100).round(2)

data = pd.DataFrame({
    "attendance": attendance,
    "assignment": assignment,
    "internal": internal,
    "model_exam": model_exam,
    "prev_sem": prev_sem,
    "final_pct": final_pct
})

X = data[["attendance", "assignment", "internal", "model_exam", "prev_sem"]]
y = data["final_pct"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print(f"Model trained! Accuracy score: {round(score * 100, 2)}%")

# Save the trained model
joblib.dump(model, "student_model.pkl")
print("Saved as student_model.pkl")
