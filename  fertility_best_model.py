import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.tree import plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
data=pd.read_csv("/content/titanic.csv")
data=data.drop(columns="Name")
data=data.drop(columns="Cabin")
data=data.drop(columns="PassengerId")
data=data.drop(columns="Ticket")
data["Fare"]=data["Fare"].fillna("32.2042")
data["Age"]=data["Age"].fillna("24")
data["Age"]=data["Age"].astype(int)
data["Fare"]=data["Fare"].astype(int)
data["Embarked"]=data["Embarked"].fillna("Q")
le=LabelEncoder()
data["Sex"]=le.fit_transform(data["Sex"])
data["Embarked"]=le.fit_transform(data["Embarked"])
x=data[["Pclass","Sex","Age","SibSp","Parch","Fare"]]
feature_names=x.columns
y=data["Survived"]
x=x.to_numpy()
y=y.to_numpy()
x_train,x_text,y_train,y_text=train_test_split(x,y,train_size=0.2,random_state=42)
scaler=StandardScaler()
x_train[:,[5]]=scaler.fit_transform(x_train[:,[5]])
x_text[:,[5]]=scaler.transform(x_text[:,[5]])
model=XGBClassifier(random_state=42)
model.fit(x_train,y_train)
y_prediction=model.predict(x_text)
print(y_prediction)
score=accuracy_score(y_text,y_prediction)
print(score)
importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance=importance.sort_values("Importance", ascending=False)
print(importance)
plt.bar(importance['Feature'],importance["Importance"])
plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Feature Importance")
plt.show()
matrix=confusion_matrix(y_text,y_prediction)
print(matrix)
classification_report=(y_text,y_prediction)
print(classification_report)
