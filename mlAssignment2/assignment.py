# %% [markdown]
# ### ## BBM 409 - Programming Assignment 2
# 
# * You can add as many cells as you want in-between each question.
# * Please add comments to your code to explain your work.  
# 
# * Please be careful about the order of runs of cells. Doing the homework, it is likely that you will be running the cells in different orders, however, they will be evaluated in the order they appear. Hence, please try running the cells in this order before submission to make sure they work.    
# * Please refer to the homework text for any implementation detail. You should also carefully review the steps explained here.
# * This document is also your report. Show your work.

# %% [markdown]
# ##  Insert personal information (name, surname, student id)

# %% [markdown]
# Ömer Faruk Güler 2210356084

# %% [markdown]
# # 1. LOGISTIC REGRESSION TASK (40 points)

# %% [markdown]
# ### 1. Data Loading and Exploration

# %% [markdown]
# ##### Download the Bank Marketing dataset from https://drive.google.com/file/d/1t6QAtqfYLMhvv_XUnG4D_UsJcSwgF4an/view?usp=sharing  import other necessary libraries

# %%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

# %%
df=pd.read_csv("portuguese_bank_marketing_numeric_random_subsampled.csv", encoding="utf-8")

# %% [markdown]
# ### 2. calculate correlation between target variable 'y' and other features (5 points)

# %%
# Calculate correlations between 'y' and other features in descending order
correlations = df.corr()['y'].sort_values(ascending=False)

correlations

# %% [markdown]
# Correlation measures the linear relationship between variables, with values ranging from -1 to 1.
# 
# Duration has the strongest positive correlation with y, indicating it is likely the most influential feature for predicting y.

# %%
# Count the number of rows where "duration" is less than 80
duration_less_than_80 = (df['duration'] < 80).sum()

print(f"Number of <50 values in 'duration': {duration_less_than_80}")

# Filter rows where "duration" is less than 50 and get the corresponding 'y' values
y_values_when_duration_less_than_80 = df[df['duration'] < 80]['y'].value_counts()

# Print the result
print("Count of 'y' values when 'duration' is less than 30:")
print(y_values_when_duration_less_than_80)

# %% [markdown]
# **duration**: last contact duration, in seconds (numeric). This attribute highly affects the output target (e.g., if duration=0 then y=1, there is one sample when duration=0, the less duration the more probability of predicting y as 1.). Yet, the duration is not non before a call is performed. Also, after the end of the call y is obviously non. Thus, this input should be discarded if the intention is to have a realistic predictive model but I will not exlude it for getting more accurate model.

# %%
# Visualize feature correlations
fig, ax = plt.subplots(figsize=(10,10))  
sns.heatmap(df._get_numeric_data().astype(float).corr(),
            square=True, cmap='RdBu_r', linewidths=.5,
            annot=True, fmt='.2f').figure.tight_layout()
plt.show()

# %%
print("Dataset Info:")
df.info()

# %%
# Calculate the percentage of clients who subscribed
total_clients = len(df)
subscribed_clients = df[df['y'] == 1].shape[0]
subscription_percentage = (subscribed_clients / total_clients) * 100

# Print the result
print(f"Total Clients: {total_clients}")
print(f"Subscribed Clients: {subscribed_clients}")
print(f"Subscription to Term Deposit: {subscription_percentage:.2f}%")

# %%
# print out the campaigns that the largest number of customers participate in
df.groupby(['campaign'])['y'].count().reset_index().sort_values(by='y', ascending=False).iloc[:5]

# %%
print("\nSummary Statistics:")
df.describe()

# %% [markdown]
# All features have the same count of 10,578, meaning there are no missing values.
# The mean values for features like age (41.19), balance (1528.34), and duration (380.88) give an idea of the average client profile.
# Duration ranges from 0 to 4918 seconds, which can significantly influence outcomes.
# balance: With a high maximum (81,204) and negative minimum (-3,058), the distribution likely has significant outliers.

# %%

from scipy.stats import zscore

dataset2 = df.copy()

# Create a new column 'balance_outliers' to calculate z-scores for the 'balance' column
dataset2['balance_outliers'] = dataset2['balance']
dataset2['balance_outliers']= zscore(dataset2['balance_outliers'])

# Define a condition to identify outliers: z-scores greater than 3 or less than -3
condition1 = (dataset2['balance_outliers']>3) | (dataset2['balance_outliers']<-3 )
# Drop rows where the condition for outliers is met, creating a cleaned dataset (dataset3)
dataset3 = dataset2.drop(dataset2[condition1].index, axis = 0, inplace = False)
dataset4 = dataset3.drop('balance_outliers', axis=1)


# %%
# Change the unit of 'duration' from seconds to minutes
dataset4['duration'] = dataset4['duration'].apply(lambda n:n/60).round(2)

# %%
print("New data shape:", dataset4.shape)
print("Old data shape:", df.shape)

# %% [markdown]
# We have discarded balance outliers.

# %%
# Calculate the percentage of clients who subscribed
total_clients = len(dataset4)
subscribed_clients = dataset4[dataset4['y'] == 1].shape[0]
subscription_percentage = (subscribed_clients / total_clients) * 100

# Print the result
print(f"Total Clients: {total_clients}")
print(f"Subscribed Clients: {subscribed_clients}")
print(f"Subscription to Term Deposit: {subscription_percentage:.2f}%")

# %%
dataset4.describe()

# %%
# Calculate correlations between 'y' and other features in descending order
correlations = dataset4.corr()['y'].sort_values(ascending=False)

correlations

# %% [markdown]
# Importance of balance increased.

# %%
# Map y values from {1, 2} to {0, 1}
dataset4['y'] = dataset4['y'].map({1: 0, 2: 1})

# %%
dataset4.describe()

# %% [markdown]
# # 1.1 Implementing Logistic Regression with most correlated 2 features

# %% [markdown]
# ###  Choose the two most correlated features with target feature 'y'

# %%
X=dataset4[["duration", "poutcome"]]
y=dataset4['y']

# %% [markdown]
# ###  * Define your logistic regression model as class without using any built-in libraries
# ### * Define necessary functions such as sigmoid, fit, predict  (10 points)

# %%
class LogisticRegression:
    def __init__(self, learning_rate=0.01, iterations=1000):
        """
        Initialize Logistic Regression with learning rate and number of iterations
        """
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        """
        Sigmoid activation function
        :param z: wtx + b
        :return: Sigmoid output between 0 and 1
        """
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        """
        Fit the Logistic Regression model
        :param X: Feature matrix (n_samples, n_features)
        :param y: Target vector (n_samples,)
        """
        # Initialize weights and bias
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient Descent
        for _ in range(self.iterations):
            # Linear model
            linear_model = np.dot(X, self.weights) + self.bias
            # Sigmoid activation
            y_predicted = self.sigmoid(linear_model)

            # Compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X, threshold=0.5):
        """
        Predict class labels for input features
        :param X: Feature matrix (n_samples, n_features)
        :param threshold: Decision threshold (default=0.5)
        :return: Predicted class labels (0 or 1)
        """
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self.sigmoid(linear_model)
        return np.where(y_predicted >= threshold, 1, 0)


# %% [markdown]
# Split the dataset into a training set and a validation set (80% training and 20% validation).

# %%
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# %% [markdown]
# **Why Splitting is Essential for Generalization**
# 
# When a model is trained on the entire dataset, it may memorize the data rather than learning general patterns.
# Splitting ensures that the model is tested on unseen data (validation set), evaluating its ability to generalize.

# %% [markdown]
# Scale the features using StandardScaler

# %%
from sklearn.preprocessing import StandardScaler

# Initialize the scaler
scaler = StandardScaler()

# Fit the scaler on the training data and transform both train and test sets
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# %% [markdown]
# StandardScaler standardizes the features to have a mean of 0 and a standard deviation of 1. The scaler is fitted only on the training data to avoid data leakage, ensuring that information from the test set does not influence the training process.
# 

# %% [markdown]
# * Initialize and train the custom logistic regression model

# %%
# Initialize and train the custom Logistic Regression model
model = LogisticRegression(learning_rate=0.01, iterations=1000)

# Train the model using the training data
model.fit(X_train, y_train)

# Print the learned weights and bias
print("Learned weights:", model.weights)
print("Learned bias:", model.bias)


# %% [markdown]
# weights: Represents the contribution of each feature to the prediction.
# bias: Acts as a threshold or baseline in the model.

# %% [markdown]
# * Make predictions on the validation set

# %%
# Make predictions on the validation set
y_pred = model.predict(X_test)


# %% [markdown]
# ### Evaluate the model's performance, print classification report and confusion matrix  (5 points)

# %% [markdown]
# 

# %%
from sklearn.metrics import classification_report, confusion_matrix

# Generate and print the classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Generate and print the confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
# Visualize the confusion matrix as a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()


# %% [markdown]
# Logistic regression with the two most correlated features performs reasonably well, balancing precision and recall, with a slight bias towards identifying Class 0 (slightly better performance in identifying Class 0 samples (higher recall and F1-score), which suggests a subtle bias towards Class 0).

# %% [markdown]
# ### Print decision boundaries as in PA1 (5 points)

# %%
X_train = np.array(X_train)
y_train = np.array(y_train)

# %%
# Function to plot the decision boundary for Logistic Regression with zoomed axis
def plot_decision_boundary_zoomed(X, y, model, x_label='Feature 1', y_label='Feature 2'):
    w = model.weights  # Extract the weights from the model
    b = model.bias     # Extract the bias from the model

    # Plot the data points
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k')

    # Create a range of values for the decision boundary
    x_values = np.linspace(np.min(X[:, 0]), np.max(X[:, 0]), 100)
    y_values = -(w[0] * x_values + b) / w[1]  # Decision boundary equation for logistic regression

    # Plot the decision boundary
    plt.plot(x_values, y_values, 'k-', label='Decision Boundary')

    # Zoom in by adjusting the axis limits to the data's range
    plt.xlim(X[:, 0].min() - 1, X[:, 0].max() + 1)
    plt.ylim(X[:, 1].min() - 1, X[:, 1].max() + 1)

    # Labels and legend
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title('Logistic Regression Decision Boundary')
    plt.legend()
    plt.show()

# Plot the decision boundary using the scaled training data and trained Logistic Regression model
plot_decision_boundary_zoomed(X_train, y_train, model, x_label='Duration', y_label='Poutcome')


# %% [markdown]
# While the separation is clear for most of the data, points near the boundary are harder to classify, leading to possible misclassifications.

# %% [markdown]
# # 1.2 Implementing Logistic Regression using all features.

# %% [markdown]
# * Redefine input and target variables. In this experiment, you will use all input features in the dataset.

# %%
X = dataset4.drop(columns=['y'])
y = dataset4['y']

# %% [markdown]
# * Split the dataset into a training set and a validation set (80% training and 20% validation).

# %%
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# %% [markdown]
# * Scale the features using StandardScaler

# %%
# Fit the scaler on the training data and transform both train and test sets
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# %% [markdown]
# ### Initialize and train the custom logistic regression model.

# %%
# Initialize the custom Logistic Regression model
model = LogisticRegression(learning_rate=0.01, iterations=1000)

# Train the model using the training data
model.fit(X_train, y_train)

# Print the learned weights and bias for inspection
print("Learned weights:", model.weights)
print("Learned bias:", model.bias)


# %% [markdown]
# * Make predictions on the validation set

# %%
y_pred = model.predict(X_test)


# %% [markdown]
# ### Evaluate the model's performance, print classification report and confusion matrix  (5 points)

# %%
from sklearn.metrics import classification_report, confusion_matrix

# Generate and print the classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Generate and print the confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
# Visualize the confusion matrix as a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()



# %% [markdown]
# The Logistic Regression model with only two features has an accuracy of 77%, which is a decrease compared to when all the features were used at 80%. This indicates that reducing the feature set has negatively impacted the model's performance. When using all features, the model can capture more complex patterns in the data, leading to better performance across precision, recall, and F1-scores.
# 
# Logistic Regression is a simple and computationally efficient model.
# It performs reasonably well with balanced F1-scores for both classes.

# %% [markdown]
# ### After completing the SVM and logistic regression tasks, the best results of the experiments with the SVM and Logistic regression models will be compared in a table. (5 points)

# %%
from tabulate import tabulate

# Create the comparison data
data = {
    "Metric": ["Precision (Class 0)", "Precision (Class 1)", "Recall (Class 0)", "Recall (Class 1)",
               "F1-Score (Class 0)", "F1-Score (Class 1)", "Accuracy", "Macro Avg", "Weighted Avg"],
    "Logistic Regression using all features": [0.79, 0.80, 0.81, 0.78, 0.80, 0.79, 0.80, 0.80, 0.80],
    "SVM with GridSearchCV using all features": [0.86, 0.81, 0.80, 0.86, 0.83, 0.83, 0.83, 0.83, 0.83]
}

# Create a DataFrame
comparison_table = pd.DataFrame(data)

# Print the table using tabulate
print(tabulate(comparison_table, headers='keys', tablefmt='grid'))


# %% [markdown]
# The comparison shows that, for most metrics, the SVM algorithm coupled with GridSearchCV outperforms the Logistic Regression, recording higher accuracy, 83% versus 80%; better precision for Class 0, 0.86 versus 0.79; and a much better recall for Class 1, 0.86 versus 0.78. This indicates that SVM is more capable with true positives of the positive class while keeping a better balance between precision and recall, reflected in its higher F1-scores. Although Logistic Regression is computationally simpler and does a reasonably good job, SVM, due to its ability for tuning of hyperparameters, is a stronger model on this dataset.

# %% [markdown]
# # 2. Support Vector Machine Task  (30 points)

# %% [markdown]
# * Define your SVM model using sklearn

# %% [markdown]
# ## 2.1 implementing svm with grid search cv using all features (10 points)

# %% [markdown]
# * Define features and target variable, you will use all features of dataset in this task

# %%
X = dataset4.drop(columns=['y'])
y = dataset4['y']

# %% [markdown]
# * Split the dataset into a training set and a validation set (80% training and 20% validation).

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# %% [markdown]
# * Scale the features using StandardScaler

# %%
# Fit the scaler on the training data and transform both train and test sets
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# %% [markdown]
# #### Implement GridSearchCV  (5 points)

# %%
# Define the parameter grid for GridSearchCV
param_grid = {
    'C': [0.1, 1, 10, 100],
    'kernel': ['linear', 'rbf', 'poly'],
    'gamma': ['scale', 'auto']
}

# %% [markdown]
# * Initialize the SVM classifier

# %%
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

# Initialize the SVM classifier and GridSearchCV
grid_search = GridSearchCV(
    SVC(),
    param_grid,
    cv=5,  # 5-fold cross-validation
    scoring='accuracy',
    verbose=2,
    n_jobs=-1
)

# Train the SVM classifier with GridSearchCV
grid_search.fit(X_train, y_train)

# %% [markdown]
# * Train the SVM classifier with the best parameters found from grid search
# 

# %%
# Best parameters from GridSearchCV
best_params = grid_search.best_params_
print("Best Parameters:", best_params)
best_model = grid_search.best_estimator_

# %% [markdown]
# * Make predictions on the validation set using the best model
# 

# %%
# Evaluate the model on the validation set using the best model
y_pred = best_model.predict(X_test)

# %% [markdown]
# #### Evaluate the model's performance, print classification report and confusion matrix and best parameters found from GridSearchCV  (5 points)

# %%
# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
# Visualize the confusion matrix as a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()



# %% [markdown]
# The SVM gives better results with respect to all metrics, significantly improving recall for Class 1 by 0.86 and precision for Class 0 by 0.86.
# This indicates that SVM handles the separation of classes more effectively than Logistic Regression.

# %% [markdown]
# ## 2.2 implementing svm with most correlated 2 features (10 points)

# %% [markdown]
# #### Choose the two most correlated features with target feature 'y'

# %%
X=dataset4[["duration", "poutcome"]]
y=dataset4['y']

# %% [markdown]
# * Split the dataset into a training set and a validation set (80% training and 20% validation).

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# %% [markdown]
# * Scale the features using StandardScaler

# %%
# Fit the scaler on the training data and transform both train and test sets
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# %% [markdown]
# *  Initialize the SVM classifier, assign 'C' and 'kernel' parameters from the best hyperparameters you found from GridSearchCV

# %%
svm_model = SVC(C=10, kernel='rbf', gamma='auto' , random_state=42)

# %% [markdown]
# * Train the SVM classifier

# %%
svm_model.fit(X_train, y_train)

# %% [markdown]
# * Make predictions on the validation set

# %%
y_pred = svm_model.predict(X_test)

# %% [markdown]
# #### Evaluate the model's performance, print classification report and confusion matrix  (5 points)

# %%
# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
# Visualize the confusion matrix as a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()

# %% [markdown]
# The above figure presents the performance of an SVM model using only two most correlated features. Its accuracy is 79% compared to the models previously presented, which puts it slightly lower than the SVM using all features (83%) but higher than Logistic Regression using only two features (77%). Both classes' F1 scores result in a balanced performance; reasonable precision and recall are depicted in the value of 0.80 in Class 0 and 0.78 in Class 1. While the reduced feature set in the latter case has minimized its capability of capturing complicated relationship cases, especially in the case of Class 1, as reflected in the lower recall of 0.75 compared to the all-feature SVM with 0.86, the SVM still outperforms logistic regression when the feature sets are comparable.

# %% [markdown]
# ##### Visualize decision boundary and support vectors (5 points)

# %%

# Function to plot the decision boundary and support vectors
def plot_decision_boundary_and_support_vectors(X, y, model, x_label='Duration', y_label='Poutcome'):
    # Create a mesh grid for decision boundary
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                         np.arange(y_min, y_max, 0.01))
    
    # Predict class for each point in the grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Increase figure size for better visibility
    plt.figure(figsize=(12, 8))

    # Plot the decision boundary
    plt.contourf(xx, yy, Z, alpha=0.8, cmap='coolwarm')
    
    # Plot the data points with clear markers and colors
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k', s=30, label='Data Points')
    
    # Highlight the support vectors with unique style
    plt.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], s=100,
                facecolors='none', edgecolor='black', linewidth=1.5, label='Support Vectors')
    
    # Add labels, title, and legend
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title('SVM Decision Boundary with Support Vectors')
    plt.legend()
    plt.show()

# Visualize the decision boundary with support vectors
plot_decision_boundary_and_support_vectors(X_train, y_train, svm_model)


# %% [markdown]
# The decision boundary for the most highly correlated features demonstrates feature selection's power in SVM models. The model, using features that best relate to the target variable, is able to create better class separation and improve the overall performance of classification and generalize to new data.

# %% [markdown]
# ## 2.3 implementing svm with least correlated 2 features (10 points)

# %% [markdown]
# #### Choose the two least correlated features with target feature 'y'

# %%
X = dataset4[["month", "job"]]
y = dataset4['y']

# %% [markdown]
# * Split the dataset into a training set and a validation set (80% training and 20% validation).

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# %% [markdown]
# * Scale the features using StandardScaler

# %%
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# %% [markdown]
# *  Initialize the SVM classifier, assign 'C' and 'kernel' parameters from the best hyperparameters you found from GridSearchCV

# %%
svm_model = SVC(C=10, kernel='rbf', gamma='auto', random_state=42)

# %% [markdown]
# * Train the SVM classifier

# %%
svm_model.fit(X_train, y_train)

# %% [markdown]
# * Make predictions on the validation set

# %%
y_pred = svm_model.predict(X_test)

# %% [markdown]
# #### Evaluate the model's performance, print classification report and confusion matrix  (5 points)

# %%
# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
# Visualize the confusion matrix as a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()

# %% [markdown]
# This result emphasizes how important the selection of meaningful features is in machine learning models. The performance degradation suggests that the least correlated features are not informative enough, hence poor classification compared to using most correlated or all features. Feature selection based on either correlation or other importance metrics is essential to effective model construction.

# %% [markdown]
# ##### Visualize decision boundary and support vectors(5 points)

# %%
import numpy as np
import matplotlib.pyplot as plt

# Function to visualize the decision boundary and support vectors
def plot_decision_boundary_with_support_vectors(X, y, model, x_label='Feature 1', y_label='Feature 2'):
    # Create a mesh grid for plotting
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                         np.arange(y_min, y_max, 0.01))
    
    # Predict for each point in the grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot the decision boundary
    plt.contourf(xx, yy, Z, alpha=0.8, cmap='coolwarm')
    
    # Plot the data points
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k', label="Data Points")
    
    # Highlight the support vectors
    plt.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], s=100,
                facecolors='none', edgecolor='black', label="Support Vectors")
    
    # Labels and legend
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title('SVM Decision Boundary with Support Vectors')
    plt.legend()
    plt.show()

# Visualize decision boundary with support vectors
plot_decision_boundary_with_support_vectors(X_train, y_train, svm_model, x_label='Month', y_label='Job')


# %% [markdown]
# The decision boundary is very irregular, and there is considerable overlap between the red and blue regions. This would tend to indicate that the least correlated features are not informative enough for the SVM to effectively distinguish between classes.

# %% [markdown]
# # 3. Decision Tree Task (30 points)

# %% [markdown]
# * Define your decision tree model using sklearn. Also you should define other necessary modules for visualize the decision tree

# %% [markdown]
# ### Download the dataset from https://drive.google.com/file/d/1D3peA-TzIqJqZDDKTlK0GQ7Ya6FIemFv/view?usp=sharing

# %% [markdown]
# ### import other necessary libraries

# %%
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


df=pd.read_csv("weights_bmi_6classes_updated.csv", encoding="utf-8")
dataset = df.copy()

# %%
df.describe()

# %%
df.isnull().sum()

# %%
print(dataset['FLAG'].value_counts(dropna=False))

# %% [markdown]
# * Define features and target variable, you will use all features of dataset in this task

# %%
# Define the features and target for the classification task
features = ['UNIT_NUM', 'STUB_NAME_NUM', 'STUB_LABEL_NUM', 'YEAR_NUM', 
            'AGE_NUM', 'ESTIMATE', 'SE', 'FLAG']
target = 'BMI_CLASS'

# %%
X = dataset[features]
y = dataset[target]

# %% [markdown]
# * Split the dataset into a training set and a validation set (80% training and 20% validation).

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

X_train.shape, X_test.shape, y_train.shape, y_test.shape

# %% [markdown]
# * Initialize the Decision Tree classifier

# %%
# Create Pipeline (Scaling and Model)
pipeline = DecisionTreeClassifier(random_state=42)


# %%
# Hyperparameter tuning using GridSearchCV
param_grid = {
    'max_depth': [3, 5, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 5],
    'criterion': ['gini', 'entropy']
}



# %%
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy')

# %% [markdown]
# * Train the Decision Tree classifier

# %%
# Train the Model
grid_search.fit(X_train, y_train)

# Step 8: Evaluate the model
print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation Accuracy:", grid_search.best_score_)

# Use the best model for predictions
best_model = grid_search.best_estimator_

# %% [markdown]
# * Make predictions on the validation set

# %%
# Make predictions on the test set
y_pred = best_model.predict(X_test)

# %%
# Extract feature importances from the best model
importances = best_model.feature_importances_

# Create a DataFrame for better visualization
feature_importances = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

# Print the feature importances
print(feature_importances)

# %% [markdown]
# #### Evaluate the model's performance, print classification report and confusion matrix  (10 points)

# %%
# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(conf_matrix)
# Visualize the confusion matrix as a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()

# %% [markdown]
# The diagonal elements represent the correctly classified instances for each class.
# 
# Off-diagonal elements represent misclassifications (true class vs. predicted class).
# 
# Accuracy = (Sum of diagonal)/(Total samples) = (67 + 96 + 82 + 93 + 73 + 74)/Total
# 
# Class 2 has the highest performance
# 
# Class 1 struggles the most

# %% [markdown]
# #### Visualize the Decision Tree, show clearly class number, gini value etc.  (10 points)
# 

# %%
from sklearn.tree import plot_tree

# Visualize the Decision Tree
plt.figure(figsize=(20, 10))
plot_tree(best_model, feature_names=X.columns, class_names=[str(i) for i in sorted(y.unique())],
          filled=True, rounded=True, fontsize=10)
plt.title("Decision Tree Structure")
plt.show()

# %%
plt.figure(figsize=(20, 10))
plot_tree(best_model, feature_names=features, class_names=[str(c) for c in y.unique()],
          filled=True, rounded=True)
plt.title("Decision Tree Visualization")
plt.show()


# %% [markdown]
# Initially, I achieved a 74% accuracy using a basic Decision Tree model without hyperparameter tuning. However, I later implemented a different approach by introducing a param_grid to perform hyperparameter tuning using cross-validation. This approach introduced constraints like limiting tree depth and minimum samples per split or leaf, which reduced the model's complexity and likely helped in preventing overfitting. Although the accuracy dropped slightly to 71%, this trade-off might be beneficial for better generalization on unseen data. Ultimately, the new approach prioritizes a balance between accuracy and model robustness.

# %% [markdown]
# ### Explain briefly the question. What is the role of gini in decision tree? (10 points)

# %% [markdown]
# The Gini impurity is a metric used in Decision Trees to evaluate the quality of a split. It measures how "pure" a node is, meaning how well the data points in that node belong to a single class. The smaller the value of Gini impurity, the more homogeneous or similar the nodes are, and that is what a Decision Tree aims to achieve with every split. The Gini index is the probability of incorrectly classifying an element chosen at random in a set, whereas entropy is the amount of uncertainty or randomness in a set.
# 
# Gini is easier to compute and often used in practice.
# Entropy may have more theoretical relevance as it is rooted in information theory.
# 
# ![image.png](attachment:image.png)
# 
# C: The total number of classes.
# 
# Pi: The proportion of samples in class i in the node.

# %%
############## FOR ORIGINAL DATA ##############


# import pandas as pd
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import classification_report

# # Step 1: Load the dataset
# df = pd.read_csv("weights_bmi_6classes.csv", encoding="utf-8")
# dataset = df.copy()

# # Step 2: Define features and target
# features = ['UNIT_NUM', 'STUB_NAME_NUM', 'STUB_LABEL_NUM', 'YEAR_NUM', 
#             'AGE_NUM', 'ESTIMATE', 'SE', 'FLAG']  # Include FLAG
# target = 'PANEL_NUM'

# # Step 3: Handle missing values
# # Impute numeric columns with their mean
# imputer = SimpleImputer(strategy='mean')
# dataset[['SE', 'ESTIMATE']] = imputer.fit_transform(dataset[['SE', 'ESTIMATE']])

# # Fill missing values in FLAG with 'unknown'
# dataset['FLAG'] = dataset['FLAG'].fillna('unknown')

# # Step 4: Encode the FLAG column using Label Encoding
# label_encoder = LabelEncoder()
# dataset['FLAG'] = label_encoder.fit_transform(dataset['FLAG'])

# # Step 5: Define X (features) and y (target)
# X = dataset[features]
# y = dataset[target]

# # Step 6: Split the dataset
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# # Step 7: Create a pipeline for preprocessing and modeling
# pipeline = Pipeline([
#     ('scaler', StandardScaler()),  # Scale numeric features
#     ('classifier', DecisionTreeClassifier(random_state=42))  # Decision Tree model
# ])

# # Step 8: Hyperparameter tuning using GridSearchCV
# param_grid = {
#     'classifier__max_depth': [5, 10, 15],
#     'classifier__min_samples_split': [2, 5, 10],
#     'classifier__min_samples_leaf': [1, 2, 5],
#     'classifier__criterion': ['gini', 'entropy']
# }

# grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy')
# grid_search.fit(X_train, y_train)

# # Step 9: Evaluate the model
# print("Best Parameters:", grid_search.best_params_)
# print("Best Cross-Validation Accuracy:", grid_search.best_score_)

# # Use the best model for predictions
# best_model = grid_search.best_estimator_
# y_pred = best_model.predict(X_test)

# # Print classification report
# print("\nClassification Report:")
# print(classification_report(y_test, y_pred))

# # Step 10: Feature importance (optional for decision trees)
# final_tree = best_model.named_steps['classifier']
# feature_importances = pd.DataFrame({
#     'Feature': features,
#     'Importance': final_tree.feature_importances_
# }).sort_values(by='Importance', ascending=False)
# print("\nFeature Importances:")
# print(feature_importances)


# %%



