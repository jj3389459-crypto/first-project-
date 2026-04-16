from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import joblib

# Read dataset
train_df = pd.read_csv("Datasets/train.csv")

# Target variable
target = train_df['stream']

# Features
data = train_df[['grades_math', 'grades_sci', 'grades_eng', 'grades_ss', 'grades_comp',
                 'Computer', 'CivilServices', 'MarketingSales', 'Science', 'Mathematics',
                 'SocialSciencesHumanities', 'PerformingFineArts', 'Business', 'FinanceAccounting',
                 'Healthcare', 'Aptitude', 'science', 'commerce', 'arts', 'general1', 'general2']]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    data, target, test_size=0.3, random_state=42
)

# Train model
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

# Predictions
y_pred = rf_model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Detailed report
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(rf_model, 'random_forest_model.pkl')