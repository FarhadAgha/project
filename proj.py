# Step 1: Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
# Step 2: Create sample dataset
data = {
    'Customer_ID': [1,2,3,4,5,6,7,8,9,10],
    'Age': [22,19,25,30,28,35,40,23,32,27],
    'Gender': ['M','F','M','F','M','F','M','F','M','F'],
    'Product_ID': [101,102,103,104,105,106,107,108,109,110],
    'Product_Category': ['Shoes','Mobile','Laptop','Shoes','Laptop','Mobile','Shoes','Mobile','Laptop','Shoes'],
    'Rating': [5,4,3,5,4,3,5,4,3,5],
    'Purchased': ['Yes','Yes','No','Yes','Yes','No','Yes','Yes','No','Yes']
}

df = pd.DataFrame(data)
print("Dataset:\n", df)

# Step 3: Encode categorical columns
le_gender = LabelEncoder()
df['Gender'] = le_gender.fit_transform(df['Gender'])  # M=1, F=0

le_category = LabelEncoder()
df['Product_Category'] = le_category.fit_transform(df['Product_Category'])  # Shoes=2, Laptop=1, Mobile=0

le_purchased = LabelEncoder()
df['Purchased'] = le_purchased.fit_transform(df['Purchased'])  # Yes=1, No=0

print("\nEncoded Dataset:\n", df)

# Step 4: Features and target
X = df[['Age', 'Gender', 'Product_Category', 'Rating']]  # Features
y = df['Purchased']  # Target

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



# Optional: Scale features for KNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# KNN Model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)
print("\nKNN Accuracy:", accuracy_score(y_test, y_pred_knn))

# Random Forest Model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

# Perceptron Model
perceptron = Perceptron(max_iter=1000, random_state=42)
perceptron.fit(X_train_scaled, y_train)
y_pred_perc = perceptron.predict(X_test_scaled)
print("Perceptron Accuracy:", accuracy_score(y_test, y_pred_perc))

# Confusion Matrices
print("\nKNN Confusion Matrix:\n", confusion_matrix(y_test, y_pred_knn))
print("\nRandom Forest Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("\nPerceptron Confusion Matrix:\n", confusion_matrix(y_test, y_pred_perc))

# Step 7: Recommendation function
def recommend_products(customer_features):
    customer_scaled = scaler.transform([customer_features])
    knn_pred = knn.predict(customer_scaled)[0]
    rf_pred = rf.predict([customer_features])[0]
    perc_pred = perceptron.predict(customer_scaled)[0]
    
    print("\nPredictions for the customer:")
    print("KNN Prediction:", "Will Buy" if knn_pred==1 else "Will Not Buy")
    print("Random Forest Prediction:", "Will Buy" if rf_pred==1 else "Will Not Buy")
    print("Perceptron Prediction:", "Will Buy" if perc_pred==1 else "Will Not Buy")
# Step 8: Test
# Customer features: Age=26, Gender=M(1), Product_Category=Shoes(2), Rating=4
recommend_products([26,1,2,4])

# Step 9: Popular products bar chart
plt.figure(figsize=(6,4))
df['Product_Category'].value_counts().plot(kind='bar', color='skyblue')
plt.title("Popular Product Categories")
plt.xlabel("Product Category")
plt.ylabel("Count")
plt.show()
