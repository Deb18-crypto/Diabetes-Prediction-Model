import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.neighbors import KNeighborsClassifier
d = pd.read_csv("D:\DIABETES PREDICTION\diabetes.csv")
print(d.head())
print(d.describe())
print(d.info())
print(d.isna().sum())
print(d.duplicated().sum())

#DATA VISUALIZATION
plt.figure(figsize=(12,6))
sns.countplot(x='Outcome', data=d)
plt.show()
#OBSERVING THE OUTLIERSpython
plt.figure(figsize=(12,12))
for i, column in enumerate(d.columns[:-1]):
    plt.subplot(3,3,i+1)
    sns.boxplot(x=column, data=d)
plt.show()

sns.pairplot(d, hue='Outcome')
plt.show()

plt.figure(figsize=(12,12))
for i, column in enumerate(d.columns[:-1]):
    plt.subplot(3,3,i+1)
    sns.histplot(x=column, data=d, kde=True, bins=20)
plt.show()

plt.figure(figsize=(12,12))
sns.heatmap(d.corr(), vmin=-1.0, center=0, cmap='RdBu_r', annot=True)
plt.show()

#STANDARD SCALLING AND LABLE ENCODING
sc_x=StandardScaler()   
X = pd.DataFrame(sc_x.fit_transform(d.drop('Outcome', axis=1)), columns=d.columns[:-1])
y = d['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,random_state=0)
test_scores = []
train_scores = []
for k in range(1, 15):
    knn = KNeighborsClassifier(k)
    knn.fit(X_train, y_train)
    train_scores.append(knn.score(X_train, y_train))
    test_scores.append(knn.score(X_test, y_test))

max_train_scores= max(train_scores)
train_scores_index =[ i for i, v in enumerate(train_scores) if v== max_train_scores]
print("Max Train Score {} % and k = {}".format(max_train_scores * 100, list(map(lambda x: x+1, train_scores_index))))

max_test_scores= max(test_scores)
test_scores_index =[ i for i, v in enumerate(test_scores) if v== max_test_scores]
print("Max Test Score {} % and k = {}".format(max_test_scores * 100, list(map(lambda x: x+1, test_scores_index))))

plt.figure(figsize=(12,5))
p = sns.lineplot(x=range(1, 15), y=train_scores, marker='*', label='Train Score')
p = sns.lineplot(x=range(1, 15), y=test_scores, marker='o', label='Test Score')
plt.show()

knn = KNeighborsClassifier(13)
knn.fit(X_train, y_train)
print(knn.score(X_test, y_test))

y_pred = knn.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))