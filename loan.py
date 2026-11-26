#===========================================================
#Project: Predicting Loan Default with Decision Trees
#============================================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

# Load dataset
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data'
df = pd.read_csv(url, sep=r'\s+', header=None)
print(df.describe())

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# One-hot encode the categorical string features to make them numeric
X = pd.get_dummies(X, drop_first=True)

# Convert all feature names/column names to string type to satisfy scikit-learn
X.columns = X.columns.astype(str)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create Decision Tree mode
model = DecisionTreeClassifier(max_depth=3, min_samples_split=10)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Accuracy
normal_accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", normal_accuracy)

# Gini Index vs Entropy

model_gini = DecisionTreeClassifier(criterion="gini", random_state=42, max_depth=3)
model_gini.fit(X_train, y_train)
y_pred_gini = model_gini.predict(X_test)
accuracy_score_gini = accuracy_score(y_test, y_pred_gini)
print("Gini Accuracy:", accuracy_score_gini)

plt.figure(figsize=(14, 8))
plot_tree(model_gini, feature_names=X.columns, class_names=["Good", "Bad"], filled=True, rounded=True)
plt.show()

model_entropy = DecisionTreeClassifier(criterion="entropy", random_state=42, max_depth=3)
model_entropy.fit(X_train, y_train)
y_pred_entropy = model_entropy.predict(X_test)
accuracy_score_entropy = accuracy_score(y_test, y_pred_entropy)
print("Entropy Accuracy:", accuracy_score_entropy)

plt.figure(figsize=(14, 8))
plot_tree(model_entropy, feature_names=X.columns, class_names=["Good", "Bad"], filled=True, rounded=True)
plt.show()

# INFORMATION GAIN

ig_tree = DecisionTreeClassifier(criterion="entropy")
ig_tree.fit(X_train, y_train)

print("Information Gain Tree Accuracy:", accuracy_score(y_test, ig_tree.predict(X_test)))

# SPLITTING CRITERIA & TREE DEPTH

shallow_tree=DecisionTreeClassifier(max_depth=2)
deep_tree=DecisionTreeClassifier(max_depth=2)

shallow_tree.fit(X_train,y_train)
deep_tree.fit(X_train,y_train)

print("Shallow Tree Accuracy:",accuracy_score(y_test, shallow_tree.predict(X_test)))
print("Deep Tree Accuracy:",accuracy_score(y_test, deep_tree.predict(X_test)))

plt.figure(figsize=(14, 8))
plot_tree(shallow_tree,feature_names=X.columns,class_names=["Good", "Bad"],filled=True,rounded=True)
plt.show()

plt.figure(figsize=(14, 8))
plot_tree(deep_tree,feature_names=X.columns,class_names=["Good", "Bad"],filled=True,rounded=True)
plt.show()

#overfitting

overfit=DecisionTreeClassifier(max_depth=None)
overfit.fit(X_train,y_train)
print("Overfit Accuracy:",accuracy_score(y_test, overfit.predict(X_test)))

# PRUNING TECHNIQUES

pruned_tree=DecisionTreeClassifier(max_depth=3,min_samples_split=10)
pruned_tree.fit(X_train,y_train)

pruned_pred=pruned_tree.predict(X_test)
pruned_accuracy = accuracy_score(y_test, pruned_pred)

print("Pruned Tree Accuracy:", pruned_accuracy)
print("Training Accuracy:",pruned_tree.score(X_train, y_train))
print("Tree Depth:", pruned_tree.get_depth())

plt.figure(figsize=(18,10))
plot_tree(pruned_tree,feature_names=X.columns,class_names=["Good", "Bad"],filled=True,rounded=True)
plt.show()

comparision=pd.DataFrame({
    'Model':['without Pruning','with Pruning'],
    'Training Accuracy':[model.score(X_train,y_train),pruned_tree.score(X_train,y_train)],
    'Testing Accuracy':[normal_accuracy,pruned_accuracy],
    'Tree Depth':[model.get_depth(),pruned_tree.get_depth()]})
print(comparision)

post_tree=DecisionTreeClassifier(ccp_alpha=0.01,random_state=42)
post_tree.fit(X_train,y_train)

post_pred_train=post_tree.predict(X_train)
post_pred=post_tree.predict(X_test)
print("Post-Pruned Accuracy:",accuracy_score(y_test,post_pred))
print("Tree Depth:",post_tree.get_depth())

plt.figure(figsize=(18,10))
plot_tree(post_tree,feature_names=X.columns,class_names=["Good", "Bad"],filled=True,rounded=True)
plt.show()


"""
-gini index and entropy are same in this
-information gain is .63
-accuracy during spliting is same for both the tree
-during overfitting accuracy changed to .7
-pre pruning there is no change in the tree
-post pruning tree become small.
"""