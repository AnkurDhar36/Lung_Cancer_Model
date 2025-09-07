import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# --- 1. Load the Dataset ---
# Load the data from the CSV file into a pandas DataFrame.
try:
    df = pd.read_csv('lung_cancer.zip/Lung Cancer/dataset_med.csv')
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ Error: dataset_med.csv not found. Please ensure the file path is correct.")
    exit()

# --- 2. Data Preprocessing and Feature Engineering ---

# Drop the 'id' column as it's just an identifier and not useful for prediction.
df = df.drop('id', axis=1)

# Feature Engineering: Calculate treatment duration in days.
# Convert date columns to datetime objects.
df['diagnosis_date'] = pd.to_datetime(df['diagnosis_date'])
df['end_treatment_date'] = pd.to_datetime(df['end_treatment_date'])

# Create a new feature for the duration of the treatment.
df['treatment_duration_days'] = (df['end_treatment_date'] - df['diagnosis_date']).dt.days

# Drop the original date columns as they are no longer needed.
df = df.drop(['diagnosis_date', 'end_treatment_date'], axis=1)

# Handle potential missing values (if any). For this dataset, we fill with the median for safety.
if df.isnull().sum().any():
    print("Missing values found. Filling with median.")
    df.fillna(df.median(), inplace=True)

# Encode Categorical Features
# Convert categorical string columns into numerical format for the model.
categorical_cols = ['gender', 'country', 'cancer_stage', 'family_history', 'smoking_status', 'treatment_type']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le # Store the encoder if needed later

print("\nData after preprocessing:")
print(df.head())

# --- 3. Splitting the Data ---
# Separate the features (X) from the target variable (y).
X = df.drop('survived', axis=1)
y = df['survived']

# Split the data into training (80%) and testing (20%) sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nData split into training ({X_train.shape[0]} samples) and testing ({X_test.shape[0]} samples) sets.")

# --- 4. Model Training ---
# Initialize the Random Forest Classifier.
# n_estimators is the number of trees in the forest.
# random_state ensures reproducibility.
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

print("\nTraining the Random Forest model...")
# Train the model on the training data.
model.fit(X_train, y_train)
print("✅ Model training complete!")

# --- 5. Model Evaluation ---
print("\n--- Model Performance ---")
# Make predictions on the test set.
y_pred = model.predict(X_test)

# Calculate and print the accuracy.
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Accuracy: {accuracy:.4f}")

# Print a detailed classification report.
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Did not survive', 'Survived']))

# Display the confusion matrix.
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualize the confusion matrix for better interpretation.
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Did not survive', 'Survived'],
            yticklabels=['Did not survive', 'Survived'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# --- 6. Feature Importance ---
# Display which features the model found most important.
feature_importances = pd.Series(model.feature_importances_, index=X.columns)
feature_importances = feature_importances.sort_values(ascending=False)

print("\n📊 Top 10 Feature Importances:")
print(feature_importances.head(10))

plt.figure(figsize=(10, 8))
sns.barplot(x=feature_importances.head(10), y=feature_importances.head(10).index)
plt.title('Top 10 Feature Importances')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.show()