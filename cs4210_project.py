import kagglehub
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn.tree import export_text

# loading path of Kaggle dataset
path = kagglehub.dataset_download("fedesoriano/stroke-prediction-dataset")
file_path = os.path.join(path, "healthcare-dataset-stroke-data.csv")
df = pd.read_csv(file_path)

# dropping useless ID value
df.drop('id', axis=1, inplace=True)

imputer = SimpleImputer(strategy='median')
df['bmi'] = imputer.fit_transform(df[['bmi']])

label_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
le = LabelEncoder()
for col in label_cols:
    df[col] = le.fit_transform(df[col])

X = df.drop('stroke', axis=1)
y = df['stroke']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scaling BEFORE SMOTE
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Apply SMOTE to the scaled data
smote = SMOTE(random_state=42)
X_resampled_scaled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

# Translate back to human units: Age 67, not -0.28
X_train_final_raw = scaler.inverse_transform(X_resampled_scaled)
X_train_final_df = pd.DataFrame(X_train_final_raw, columns=X.columns)

# 6. Train Model on the "Translated" Data
dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_model.fit(X_train_final_df, y_train_resampled)

# 7. Predict on X_test (Use original X_test since the model now speaks "Normal Units")
y_pred = dt_model.predict(X_test)

# 8. Visualization
plt.figure(figsize=(30, 10))
tree.plot_tree(
    dt_model,
    feature_names=X.columns,
    class_names=['No Stroke', 'Stroke'],
    filled=True,
    rounded=True,
    fontsize=7,
    impurity=False, # Removes Gini for a cleaner look
    precision=1     # Rounds values like Age to 1 decimal place
)
plt.title("Decision Tree", fontsize=15)
plt.show()

# Text output and Evaluation
print(export_text(dt_model, feature_names=list(X.columns)))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))