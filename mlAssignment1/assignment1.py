# %% [markdown]
# ## BBM 409 - Programming Assignment 1
# 
# * You can add as many cells as you want in-between each question.
# * Please add comments to your code to explain your work.  
# * Please add Markdown cells to answer the (non-coding) questions in the homework text. You can, however, refer to the outputs of code cells without adding them as images to the Markdown cell unless you are requested to do otherwise.
# * Please be careful about the order of runs of cells. Doing the homework, it is likely that you will be running the cells in different orders, however, they will be evaluated in the order they appear. Hence, please try running the cells in this order before submission to make sure they work.    
# * Please refer to the homework text for any implementation detail. Though you are somewhat expected to abide by the comments in the below cells, they are mainly just provided for guidance. That is, as long as you are not completely off this structure and your work pattern is understandable and traceable, it is fine. For instance, you do not have to implement a particular function within a cell just because the comment directs you to do so.
# * This document is also your report. Show your work.

# %% [markdown]
# ###  Insert personal information (Ömer Faruk, Güler, 2210356084)

# %% [markdown]
# ## Understanding Perceptron Learning Algorithm (100 points +5 points)

# %% [markdown]
# ## Overview of the Problem Statement
# 
# **Problem Statement**
# In this assignment we will implement and analyze the Perceptron Learning Algorithm as a binary classifier. We want to classify banknotes in either authentic or fake. Banknote Authentication Dataset contains four features variance, skewness, kurtosis, and entropy of banknote images. This task provides a practical means to understand one of the basic machine learning algorithms, the Perceptron, in terms of how it can be set up and used to classify using binary outcomes, as well as how it is visualized.
# 
# **Objectives and Scope**
# Implementation: The solution will implement from scratch the Perceptron Learning Algorithm, with emphasis on trying to understand the iterative process of updating weights employed by the algorithm to achieve linear separation among classes.
# 
# **Metrics of Evaluation:** Accuracy, precision, recall, and F1 score are some metrics that will be used for model performance evaluation. These metrics will allow insight into how well the trained model will generalize to new data and point out potential pitfalls of relying on accuracy for any model, most especially in binary classification contexts.
# 
# **Visualization of the Decision Boundary:** The task will also involve reducing the feature space to two dimensions to visualize the decision boundary (hyperplane) of the Perceptron, and observe how different features influence this boundary.
# 
# **Fisher's Linear Discriminant Projection:** Further, we will implement Fisher's Linear Discriminant for projection of data onto a 1D space in such a way that the separation between classes is maximized. This provides further insight into how class separation can be optimized through dimensionality reduction.
# 
# **Tasks**
# The different steps included in this assignment will be mentioned in detail below.
# 
# **Data Preparation:**
#  The dataset has to be loaded and preprocessed; this will include the proper splitting into a training set and a validation set. All decisions made regarding the preprocessing of normalization data will be clearly stated.
# 
# **Initial Setup:** Perceptron Initialize the weight vector and bias term with good values of the learning rate and number of epochs.
# 
# **Training the Perceptron:** The training loop will update the model weights in iterations based on a misclassified sample until the model finally learns to fit the data that is linearly separable. 
# 
# **Model Evaluation:** Implementing evaluation metrics such as accuracy, precision, recall, and F1 score.
# 
# **Visualization of the Decision Boundary:** Carrying out feature selection using the correlation analysis, which reduces the dimensionality, allows for the visualization of the Perceptron's decision boundary in a 2D feature space. 
# 
# **Fisher's LD Projection:** Projecting data onto a 1D axis using Fisher's LD and visualize the quality of class separation in this dimension compared to the separation in original feature space.
# 
# The structure of the assignment develops understanding of the Perceptron algorithm, touching on its implementation, testing and visualization, and the flexibility of the algorithm for a variety of different feature sets and configurations of data.

# %% [markdown]
# ### 1. Data Loading and Exploration (5 points)
# * Brief overview of the task.
# * Description of the dataset used for analysis.

# %% [markdown]
# ### Dataset Description
# The dataset used in this assignment is a binary classification dataset. This binary classification dataset identifies two classes based on some numeric features. Each entry will represent an instance along with a set of features explaining something. Now, here is a disintegrated view of the dataset components:
# 
# #### Features
# 
# The dataset contains four continuous numeric features:
# 
# **Variance:** The variance of the banknote image.
# **Skewness:** The skewness of the banknote image.
# **Curtosis:** The curtosis of the banknote image.
# **Entropy:** The entropy of the image.
# Features are statistical properties derived from the images, representing predictors to be used in this classification task. These represent variance, skewness, kurtosis, and randomness in image data, which may help in differentiating between the two classes.
# 
# **Target Variable**
# 
# The target variable is a binary label that identifies each instance with its respective class:
# 
# **Class 0:** One class representing the binary classification task. (authentic banknote) **Class 1:** The other class. (fake banknote)
# **Target Variable:** The output that all the classification models would try to predict using the four features. Preprocessing Steps Following are the preprocessing steps taken for the data preparation and refinement for the models training and analysis. 
# **Robust Scaling:**
# Robust scaling was performed for each feature. This type of scaling is based on a median and interquartile range; therefore, it is not that sensitive to outliers as standard scaling is. It puts the features onto a comparable scale, which is good for these algorithms that use distance or gradient calculations.
# 
# **Train-Test Split:**
# We split the data into a training and test set. In this way, one subset could be used to train models while performance on unseen data could be evaluated.
# 
# **Visualization Feature Selection:**
# Feature correlation analysis was done to study relationships between features. From this, less correlated pairs of features were selected to do 2D visualization of the decision boundary, which helps in visualizing how well certain feature combinations separate the two classes.

# %%
## Import necessary libraries## Import necessary libraries
import numpy as np
import pandas as pd

# %%
from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
banknote_authentication = fetch_ucirepo(id=267) 
  
# data (as pandas dataframes) 
# Features and target variables
X = banknote_authentication.data.features 
y = banknote_authentication.data.targets 
  
# metadata 
print(banknote_authentication.metadata) 
  
# variable information 
print(banknote_authentication.variables) 

# %%
## Read the regression data and transform it into a Numpy array collection.
## (See pandas and numpy functions)

data = pd.concat([X, y], axis=1)

X_array = X.to_numpy()
y_array = y.to_numpy()

print("X_array shape:", X_array.shape)
print("y_array shape:", y_array.shape)


# %%
## Explore the dataset (e.g., size, features, target variables, summary statistics).
## Check for any missing values and handle them if necessary.

print("Dataset Size:", data.shape)
print("Feature Names: ['variance', 'skewness', 'curtosis', 'entropy', 'class']")
print("First 5 rows of data:\n", data.head())

# Summary statistics
summary_statistics = data.describe()
print("\nSummary statistics:")
print(summary_statistics)

# Check for missing values
missing_values = data.isnull().sum()
print("\nMissing values in each column:\n", missing_values)

# %%
# Convert the DataFrame to a Numpy array
data_numpy=data.values

# %% [markdown]
# ### 2. Data Preprocessing (5 points)
# Explain the preprocessing steps taken and their rationale.

# %% [markdown]
# #### Feature Scaling Techniques:
# Feature scaling is important for many machine learning algorithms, especially those based on distance metrics (e.g., k-nearest neighbors, support vector machines) and gradient descent optimization (e.g., linear regression, logistic regression).
# 
# Some common feature scaling techniques include:
# 
# 1. **Standardization (Z-score normalization):** It scales the features to have a mean of 0 and a standard deviation of 1.
# 2. **Min-Max Scaling:** It scales the features to a fixed range, typically between 0 and 1.
# 3. **Robust Scaling:** It scales the features based on percentiles, making it robust to outliers.
# 
# You can use these scaled features for training your machine learning models.
# 
# Remember, the choice of feature selection and feature scaling techniques can significantly impact the performance of your models. It's essential to experiment and choose the techniques that work best for your specific dataset and machine learning tasks.

# %%
import matplotlib.pyplot as plt

# Plot histograms for each feature
data.iloc[:, :-1].hist(bins=20, figsize=(10, 8))  # Exclude target column
plt.suptitle("Feature Distributions")
plt.show()


# %% [markdown]
# 
# **Feature 0:** (variance) The distribution is approximately normal, centered around 0 to 2, with values spread between -6 and 6.
# 
# **Feature 1:** (skewness) The distribution has two distinct peaks (bimodal), with peaks around 0 and 4. The values span a broad range from -14 to around 13, with clusters of high density in these two areas, suggesting the feature might represent two subpopulations or distinct patterns in the data.
# 
# **Feature 2:** (curtosis) This feature is right-skewed, with most values close to zero and a long tail extending to higher values. The majority of data points fall between -5 and 10, with a sharp peak around zero, indicating that small values are common for this feature.
# 
# **Feature 3:** (entropy) This feature is left-skewed, with a high density of values clustered around 0 to 2. The distribution tails off toward the left, down to about -8, suggesting a few instances with lower values but a majority clustered on the higher end.

# %%
skewness = data.iloc[:, :-1].skew()
kurtosis = data.iloc[:, :-1].kurt()
print("Skewness:\n", skewness)
print("Kurtosis:\n", kurtosis)


# %% [markdown]
# 
# **Feature 2** (curtosis) has both positive skewness and high kurtosis, highlighting its right skew and tendency to have extreme values.
# 
# **Feature 3** (entropy) has negative skewness and moderate kurtosis, indicating its left skew and a slightly heavier tail.

# %%
data.iloc[:, :-1].boxplot(figsize=(10, 6))
plt.title("Feature Box Plots")
plt.show()


# %% [markdown]
# The box plots highlight:
# 
# **Feature 2** (curtosis) has a high concentration of upper outliers, consistent with its right-skewed, high-kurtosis distribution.
# 
# **Feature 3** (entropy) has a few lower outliers, confirming its left skew.
# 
# **Features 0 and 1** (variance and skewness) show more symmetrical distributions.

# %%
## Analyze the dataset and decide whether scaling is needed. 
## Explain your choices in a brief comment. 

# Curtosis has many high outliers and Entropy has left-skewed outliers, robust scaling would be the most suitable choice for handling these features.

from sklearn.preprocessing import RobustScaler

# Separate features and target
X = data_numpy[:, :-1]  # All columns except the last one (features)
y = data_numpy[:, -1]     # Last column (target)

# %% [markdown]
# **Standardization (Z-score normalization)** method performs well in cases where the features are approximately normally distributed.
# In our case, Feature 0 (variance) and Feature 1 (skewness) are closer to symmetrical with fewer outliers, making it better for standardization to work on those.
# However, Feature 2 and Feature 3 are substantially skewed and contain outliers, suggesting that scaling with this method is less effective.
# 
# **Min-Max Scaling** is useful when features ought to fall within a fixed range; this is applicable for algorithms sensitive to absolute magnitudes, such as neural networks.
# While this would scale all features into the same range, anomalies on Feature 2 and Feature 3 may skew that scaling. In these features, extreme values could push most of the data into a very small part of the 0-1 range in the scaled version of the data, lessening the usefulness of such scaling.
# 
# **Robust Scaling** is beneficial when outliers are present because it scales features based on the median and interquartile range.
# Feature 2 has many high outliers and Feature 3 has left-skewed outliers, **robust scaling would be the most suitable choice for handling these features.**

# %% [markdown]
# #### Training and Validation Split
# 1. Explain why it’s important to use the validation set to evaluate your model instead
# of relying solely on the training data. 
# 2. Discuss how evaluating the model on unseen
# data helps in assessing its generalization capability.

# %%
from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Print the shapes of the resulting sets
print("Shape of X_train:", X_train_scaled.shape)
print("Shape of X_test:", X_test_scaled.shape)
print("Shape of Y_train:", y_train.shape)
print("Shape of Y_test:", y_test.shape)

# %% [markdown]
# **1)** 
# When a model is evaluated only on training data, it’s prone to overfitting, meaning it may learn noise or specific patterns that only exist in the training set. Because it leads to high accuracy on the training data, with poor performance on new data since the model fails to generalize for examples which are not seen before.
# In particular, the validation set plays an important role in hyperparameter tuning and model selection. In these tasks, we may try many configurations and models. The validation set allows us to compare performance across different models and settings in an unbiased way.
# 
# **2)**
# Generalization refers to the model’s ability to perform well on new, unseen data, which is a key measure of a model’s success.
# By using a validation set (which the model hasn’t seen during training), we can better assess whether it has learned general patterns rather than memorizing specific examples from the training data. Unseen data evaluation provides a measure of robustness of the model regarding changes in data: If it generalizes well, small changes in the data distribution or, equivalently, different samples are handled well; this is a key ingredient for getting dependable performances when conditions change.

# %% [markdown]
# Splitting before scaling ensures the test set remains "unseen" by the model during training, preventing data leakage.
# It provides a realistic and unbiased evaluation of the model on the test data.
# The scaling transformation is consistent, as both the training and test sets are scaled according to the training set's statistics.

# %% [markdown]
# ### 3. Implementing Perceptron for Binary Classification (20 points)

# %% [markdown]
# Explain the reason behind the application of perceptron learning algorithm on this type of data.

# %%
## Implement Percepton Learning Algorithm

class Perceptron:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate  # controls how much to adjust the weights with each error
        self.epochs = epochs # number of times the algorithm will iterate over the entire dataset during training
        self.w = None
        self.b = 0

    def fit(self, X, y):
        # Initialize weights and bias
        self.w = np.zeros(X.shape[1]) # initialized to zeros with a length equal to the number of features in X
        self.b = 0

        # Training process
        for epoch in range(self.epochs):
            # for each sample
            for i in range(X.shape[0]):

                # Calculate the linear output
                linear_output = np.dot(X[i], self.w) + self.b

                # Apply the step function to get the predicted class
                if linear_output >= 0:
                    y_pred = 1
                else:
                    y_pred = 0

                # If the prediction is incorrect, apply the weight update rule
                error = y[i] - y_pred
                self.w += self.learning_rate * error * X[i]
                self.b += self.learning_rate * error

    def predict(self, X):
        linear_output = np.dot(X, self.w) + self.b
        # Apply the step function: classify as 1 if linear_output >= 0, else classify as 0
        predictions = np.where(linear_output >= 0, 1, 0)
        return predictions


# %% [markdown]
# **Perceptron Algorithm**
# 
# **Initialization:** Perceptron initializes weights and bias with some initial values, preferably to zero or small random values. These weights associate with every particular characteristic feature in the dataset, defining the orientation of the decision boundary.
# 
# Two very important hyperparameters set are the learning rate that controls the magnitude of adjustments in weights that it makes, and the number of epochs, which defines how many times it views the entire dataset. 
# 
# **Training Process:**
# This then iterates on the dataset for a number of epochs specified, where in one epoch, or one full pass over all training samples, each improves the model's decision boundary as it "learns" from each data point.
# 
# The algorithm calculates for each sample a linear output, a combination of input features, weights, and bias. This linear output helps the model find out on which side of the decision boundary the sample exists.
# 
# **Activation and Prediction:**
# The perceptron uses the step function as its means of activation. Being above a threshold-usually zero-means the algorithm predicts one class, and below it predicts the other class. This thresholding transforms a continuous linear output into a binary prediction.
# The step function is crucial, given that it allows the Perceptron to make discrete decisions and, therefore, classify each sample into one of two categories.
# 
# **Weight and Bias Updates:**
# In the case of a correct prediction, that is to say, it being the same as the true label, no update happens, but if this prediction goes wrong, the Perceptron will update its weights and bias.
# 
# The update shall be proportional to the error, that is, the difference between the true label and the prediction-actually scaled by the learning rate. This update shifts the decision boundary to reduce future errors for similar samples.
# By iteratively updating the weights and bias for several epochs, the Perceptron fine-tunes its decision boundary to minimize misclassifications in the training set.
# 
# **Convergence:**
# Ideally, the Perceptron will converge to a set of weights and bias which best separate classes when the data is linearly separable. In cases where the data is not linearly separable, the algorithm may oscillate or simply diverge-which is a major shortcoming of the algorithm.
# 
# **Scoring New Data:**
# Once trained, the perceptron will classify new samples by computing the linear output using weights and bias that have been learnt. Then the step function is applied to each sample, assigning it to a class based on which side of the decision boundary that sample falls.**

# %% [markdown]
# Discuss how the choice of learning rate and the number of epochs might affect the
# training process. What happens with a very small or very large learning rate?

# %% [markdown]
# ***1. Learning Rate:***
# The learning rate determines the size of the steps the model takes when adjusting weights during training.
# 
# **Very Small Learning Rate:**
# If the learning rate is small, weight updates happen in very tiny steps.
# It could probably lead to slower convergence and take more epochs to converge to an optimal solution or even it stops training before reaching it.
# 
# **Very Large Learning Rate:**
# The high learning rate leads to larger changes in the weights.
# This leads to the model oscillating around the optimum solution or, worst case, completely diverges and doesn't converge at all.
# 
# ***2. Number of Epochs***
# The number of epochs refers to the total number of passes the model makes through the entire training dataset.
# 
# **Too Few Epochs:**
# The model might stop training before the model learns properly from the data about the representation of the pattern; this results in underfitting.
# 
# **Too Many Epochs:**
# Overfitting might be observed especially when the training is for many epochs, where the model may learn particular patterns or noise from the training data on linearly separable data.

# %%
# Accuracy implementation

def accuracy(y_true, y_pred):
    correct_predictions = np.sum(y_true == y_pred)
    accuracy_score = correct_predictions / len(y_true)
    return accuracy_score * 100


# %% [markdown]
# #### Train the Perceptron

# %%
## Train the Perceptron model on the training set.

# Initialize Perceptron
perceptron = Perceptron()
# apply the trained Perceptron to the training set
perceptron.fit(X_train_scaled, y_train)
# Print the trained weights and bias
print("Trained Weights:", perceptron.w)
print("Trained Bias:", perceptron.b)


# %% [markdown]
# Higher weights magnitudes indicate greater influence on the classification, while lower values suggest lesser impact.
# 
# The bias shifts the decision boundary away from the origin, helping the Perceptron achieve better separation based on the data distribution.

# %% [markdown]
# #### Prediction on Training Data

# %%
# Predicting on the training data
y_train_pred = perceptron.predict(X_train_scaled)

# Calculate and print accuracy on the training set
accuracy_train = accuracy(y_train, y_train_pred)
print("Training Accuracy:", accuracy_train)

# %% [markdown]
# This high training accuracy indicates that the model has learned a decision boundary that separates the classes effectively on the training data.

# %% [markdown]
# ### 4. Evaluating Perceptron for Binary Classification (25 points)

# %% [markdown]
# #### Prediction on Validation Data

# %%
## Evaluate the model's performance on the test set by calculating accuracy.

# Predict on the test data
y_test_pred = perceptron.predict(X_test_scaled)

# Calculate accuracy on the test set
accuracy_test = accuracy(y_test, y_test_pred)
print("Testing Accuracy:", accuracy_test)


# %% [markdown]
# Answer the Guiding Questions:
# 1. What does accuracy tell us about the performance of the model?
# 2. Why is accuracy sometimes not enough, especially in cases where the data is imbal-
# anced? Explain a scenario where a high accuracy might be misleading.

# %% [markdown]
# **1)**
# Accuracy represents how the model has correctly made the ratio of predictions on the test set. The definition is the total correct predictions divided by the total number of predictions. Where data is relatively well-balanced, that is, similar numbers in each class, then accuracy will provide a reasonable estimate of how well the model generalizes to unseen data.
# 
# In this case, the testing accuracy of 98.55% indicates that the model correctly classified about 98.55% of the samples in the test set. Since the testing accuracy (98.55%) is close to the training accuracy (99.27%), it indicates that the model generalizes well. There isn’t a significant drop between training and testing accuracy, which suggests that the model is not overfitting or underfitting.
# 
# **2)**
# Balance between classes can be misleading when the data is highly imbalanced, with one class having a significantly larger number of instances than others. In such cases, it may have high accuracy but often simply by predicting the majority class, not really learning to identify the minority class effectively.
# 
# Example Scenario:
# 
# A medical diagnosis model for some rare disease, say, where only 1% of the patients in the dataset have the disease. This would result in 99% of the samples in the dataset being labeled "No Disease" and only 1% labeled "Disease." Then, the model can simply predict "No Disease" for every patient and would have 99% accuracy by correctly predicting 99% of cases. However, this model would never detect any real cases of the disease, which is critical in a medical diagnosis. For that reason, high accuracy in this case is misleading; it doesn't reflect the model's ability to detect the minority class, which is the main objective.

# %%
def calculate_metrics(y_true, y_pred):
    # Initialize counts
    true_positive = np.sum((y_true == 1) & (y_pred == 1))
    true_negative = np.sum((y_true == 0) & (y_pred == 0))
    false_positive = np.sum((y_true == 0) & (y_pred == 1))
    false_negative = np.sum((y_true == 1) & (y_pred == 0))
    
    # Calculate accuracy
    accuracy = (true_positive + true_negative) / len(y_true)
    
    # Calculate precision
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) != 0 else 0
    
    # Calculate recall
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) != 0 else 0
    
    # Calculate F1 score
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
    
    return accuracy, precision, recall, f1

# Calculate and print metrics for the test set
accuracy_test, precision_test, recall_test, f1_test = calculate_metrics(y_test, y_test_pred)
print(f"Test Set Metrics:\nAccuracy: {accuracy_test}\nPrecision: {precision_test}\nRecall: {recall_test}\nF1 Score: {f1_test}")

# Predict on the training data
y_pred_train = perceptron.predict(X_train_scaled)

# Calculate and print metrics on the training set
accuracy_train, precision_train, recall_train, f1_train = calculate_metrics(y_train, y_pred_train)


# Calculate and print metrics
accuracy_train, precision_train, recall_train, f1_train = calculate_metrics(y_train.flatten(), y_pred_train)
print("\nTraining Set Metrics:")
print(f"Training Accuracy: {accuracy_train}")
print(f"Training Precision: {precision_train}")
print(f"Training Recall: {recall_train}")
print(f"Training F1 Score: {f1_train}")

# %% [markdown]
# Answer the Guiding Questions:
# 1. In what types of problems is precision more important than recall? Give an example
# scenario where high precision is desirable but low recall might be acceptable.
# 2. In what cases is recall more critical? Discuss an example where missing true positives
# is more harmful than having false positives.
# 3. When is the F1 score a better measure than accuracy? Explain why balancing
# precision and recall is important in some contexts.
# 4. What are the limitations of using F1 score alone?

# %% [markdown]
# **1)** Precision is more important than recall in situations where it is costly to make false positives (a negative that is wrongly classified as positive). In such cases, it's desirable that the positive predictions be as accurate as possible, even if some true positives might missed.
# 
# **Example Scenario:**
# 
# For example, consider an email spam filter. In this case, precision is much more important: If the model incorrectly marks an email as spam when it is actually a legitimate email, you are missing some critical information. On the other hand, a low recall that lets a few spam emails through is much less problematic than marking important emails as spam, so it is better for the model to have high precision with lower recall.
# 
# **2)** Recall is more important than precision when missing the true positive cost is higher than having the false positives cost. Thus, as many positives as possible have to be captured, even at the risk of a false classification of negatives as positives.
# 
# **Example Scenario:**
# 
# An example is medical diagnostics for serious diseases like cancer. A missed true positive, in terms of failing to identify a patient with cancer, may turn out to be life-threatening due to delayed treatment. It would be more acceptable to have some kind of false positives, where healthy people are flagged for further testing, than to miss actual cases. Hence, high recall is crucial in this context even at the cost of lower precision.
# 
# 
# **3)** The F1 score is a better measure than accuracy in cases where the data is imbalanced, or when the consequences of both false positives and false negatives are high. Therefore, the F1 score balances precision and recall, providing a single metric that reflects the trade-off between the two. In a general sense, where both false positives and negatives come with heavy but different types of consequences, the balancing act that has to be carried out between precision and recall helps a model make sure its predictions come out right in as many situations as possible. This would maximize the effectiveness of a model by accounting for both kinds of potential errors and their specific impacts.
# 
# **4)** *No Distinction Between Error Types:* In F1 score, precision and recall get combined without differentiating between the impacts that come from false positives or false negatives. Where one kind of error is more critical, F1 may not tell truthfully about the model's suitability.
# 
# *Doesn’t Reflect Overall Performance:* The F1 score takes into account mainly the positive class and does not consider, in some cases, performance with regard to the negative class or, generally speaking, the balance of the dataset. This may lead to a biased evaluation, especially on highly imbalanced data.

# %% [markdown]
# ### 5. Visualization of the Hyperplane (40 + 5 points)
# 
# In this section, you will explore how the Perceptron Learning Algorithm forms the de-
# cision boundary (or hyperplane) that separates the two classes. To be able to do that
# you will reduce the feature space to two dimensions, train the Perceptron on the selected
# features, and visualize the hyperplane. The goal is to understand how the Perceptron
# changes the decision boundary as the data changes, and how it adapts based on the
# features used.

# %% [markdown]
# #### Step 1: Feature Selection Using Correlation Analysis (10 points)

# %% [markdown]
# 1. Correlation Analysis: One effective way to reduce the number of features is by
# analyzing the correlation between them. Highly correlated features may provide re-
# dundant information, so you can select two less correlated features for visualization.
# 2. Compute the correlation matrix: Analyze the relationship between the four features
# (variance, skewness, kurtosis, and entropy) to identify pairs of features with low
# correlation.

# %%
import matplotlib.pyplot as plt
import seaborn as sns

# Compute the correlation matrix
correlation_matrix = pd.DataFrame(data_numpy[:, :-1], columns=['variance', 'skewness', 'curtosis', 'entropy']).corr()

# Display the correlation matrix as a heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", square=True, cbar=True)
plt.title("Correlation Matrix of Features")
plt.show()


# %% [markdown]
# 3. Choose two features: Based on the correlation analysis, select two features that are
# least correlated (e.g., variance and skewness) to visualize the Perceptron’s decision
# boundary.

# %% [markdown]
# The correlation values range from -1 to 1:
# 
# **1 means perfect positive correlation.**
# 
# **-1 means perfect negative correlation.**
# 
# **0 means no correlation.**
# 
# The heatmap provides a visual summary of relationships between the features. This helps in Spotting any low or negative correlations, indicating that the features might be independent or inversely related.

# %%
# Select two features
# Select these features from the original feature set

# Split the selected features into training and validation sets

selected_features = ['variance', 'skewness']
selected_data = pd.DataFrame(data_numpy[:, :-1], columns=['variance', 'skewness', 'curtosis', 'entropy'])[selected_features].values
selected_target = data_numpy[:, -1]

# Split the selected features into training and testing sets
X_train_sel, X_test_sel, y_train_sel, y_test_sel = train_test_split(selected_data, selected_target, test_size=0.2, random_state=42)

# Apply scaling to the selected features
scaler_sel = RobustScaler()
X_train_sel_scaled = scaler_sel.fit_transform(X_train_sel)
X_test_sel_scaled = scaler_sel.transform(X_test_sel)

print("Selected features for visualization:", selected_features)


# %% [markdown]
# Selecting low-correlation features for training a Perceptron model is especially important since the Perceptron is sensitive to redundancy in the input features and to linear separability when it is used for training.
# 
# **1) Enhancing Linear Separability**
# The Perceptron algorithm tends to depend on a hyperplane to separate the classes. In the case of highly correlated features, similar information is provided, making it hard to find clear decision boundaries that distinguish between classes.
# Therefore, if features are lowly correlated, each independently contributes information that could help the Perceptron find a clear separation between classes.
# 
# 
# **2)Improving Model Convergence**
# The Perceptron does weight updates based on errors; with redundant features, these updates can start reinforcing certain directions disproportionately. This may lead to slower convergence or an inability to converge at all, especially in cases when the data is not perfectly linearly separable.
# The reason is that by selecting low-correlation features, we are simplifying the work for the Perceptron to converge to an optimal solution because the updates will reflect truly unique information rather than amplify redundant signals.

# %% [markdown]
# #### Step 2: Train the Perceptron on Selected Features (10 points)

# %% [markdown]
# 1. Retrain the Perceptron: After selecting two features, train the Perceptron using
# only these two features. Use the same training and evaluation process as before,
# but now the model will work in a two-dimensional feature space.

# %%
## Train the Perceptron model on the training set.


# Retrain the Perceptron model using the selected features

perceptron = Perceptron(learning_rate=0.01, epochs=1000)
perceptron.fit(X_train_sel_scaled, y_train_sel)
#perceptron.fit(X_train_sel, y_train_sel)

# Predict on the training data and calculate accuracy

y_train_pred_sel = perceptron.predict(X_train_sel_scaled)
#y_train_pred_sel = perceptron.predict(X_train_sel)
accuracy_train = accuracy(y_train_sel, y_train_pred_sel)

# Predicting on the training data
print("Training Accuracy:", accuracy_train)


# %% [markdown]
# Training Accuracy of 78.49%: This indicates that the Perceptron correctly classified around 78% of the training samples.
# An accuracy of 78% suggests that the Perceptron performs reasonably well but has some misclassified points.

# %% [markdown]
# 2. Visualize the decision boundary (hyperplane): Once the Perceptron is trained, plot
# the decision boundary (hyperplane) to see how the Perceptron separates the two
# classes in 2D.

# %%
# Function to plot the decision boundary
def plot_decision_boundary(X, y, model, x_label='Feature 1', y_label='Feature 2'):
    w, b = model  # Extract the weights and bias from the model

    # Plot the data points
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k')

    # Create a range of values for the decision boundary
    x_values = np.linspace(np.min(X[:, 0]), np.max(X[:, 0]), 100)
    y_values = -(w[0] * x_values + b) / w[1]  # Decision boundary equation
    
    # Plot the decision boundary
    plt.plot(x_values, y_values, 'k-', label='Decision Boundary')
    
    # Labels and legend
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title('Perceptron Decision Boundary')
    plt.legend()
    plt.show()

# Plot the decision boundary using the selected features and trained model
plot_decision_boundary(X_train_sel, y_train_sel, (perceptron.w, perceptron.b), x_label='Variance', y_label='Skewness')



# %% [markdown]
# **Interpretation of the Decision Boundary Plot**
# Each point represents a sample from the training set. Points in red correspond to one class (labeled as 0), while points in blue represent the other class (labeled as 1).
# 
# The black line represents the decision boundary learned by the Perceptron. The Perceptron aims to separate the two classes using a straight line, as it is a linear classifier.
# 
# Ideally, the line would clearly separate the red and blue points, with points of one class on one side and points of the other class on the opposite side.

# %% [markdown]
# #### Step 3: Experiment with Different Features (10 points)
# 
# After visualizing the decision boundary for one pair of features, try selecting different
# combinations of features (e.g., variance and entropy) and retrain the Perceptron. Compare
# how the hyperplane changes with different features. This helps in understanding how the
# Perceptron’s decision-making process adapts to different feature sets.
# 
# Answer the guiding
# questions:
# 1. How does the decision boundary change when you use different pairs of features?
# 2. Can you find a pair of features that leads to better separation between the two
# classes?

# %%
combinations = {
    'Variance and Entropy': [0, 3],
    'Variance and Curtosis': [0, 2],
    'Skewness and Entropy': [1, 3],
    'Curtosis and Entropy': [2,3]
}

# Loop over each combination
for combo_name, feature_indices in combinations.items():
    # Select the features based on indices
    selected_data = data_numpy[:, feature_indices]
    selected_target = data_numpy[:, -1]

    # Split the selected features into training and testing sets
    X_train_sel, X_test_sel, y_train_sel, y_test_sel = train_test_split(
        selected_data, selected_target, test_size=0.2, random_state=42)

    # Apply scaling to the selected features
    scaler_sel = RobustScaler()
    X_train_sel_scaled = scaler_sel.fit_transform(X_train_sel)
    X_test_sel_scaled = scaler_sel.transform(X_test_sel)

    # Retrain the Perceptron model using the selected features
    perceptron = Perceptron(learning_rate=0.01, epochs=1000)
    perceptron.fit(X_train_sel_scaled, y_train_sel)

    # Calculate and print accuracy for the training set
    y_train_pred_sel = perceptron.predict(X_train_sel_scaled)

    accuracy_train_sel = accuracy(y_train_sel, y_train_pred_sel)
    print(f"Training Accuracy for {combo_name}: {accuracy_train_sel:.2f}%")
    
    # Extract weights and bias for decision boundary
    w = perceptron.w
    b = perceptron.b

    # Plot the decision boundary
    feature_names = ['variance', 'skewness', 'curtosis', 'entropy']
    x_label = feature_names[feature_indices[0]]
    y_label = feature_names[feature_indices[1]]
    print(f"Decision Boundary for {combo_name}")
    
    #plot_decision_boundary(X_train_sel_scaled, y_train_sel, (w, b), x_label=x_label, y_label=y_label)
    plot_decision_boundary(X_train_sel, y_train_sel, (w, b), x_label=x_label, y_label=y_label)


# %% [markdown]
# **1) How does the decision boundary change when you use different pairs of features?** 
# The decision boundary created by the Perceptron depends on the relationship between the features used. When different pairs of features are selected, the model’s decision boundary adapts to the new feature space:
# 
# *Orientation and Position:* The boundary’s orientation (slope) and position change based on how each feature contributes to class separation.
# 
# **Variance and Entropy (77.30% accuracy):** The boundary manages to separate the classes somewhat, but there’s significant overlap between the red and blue points, indicating that these features do not fully separate the classes.
# 
# **Variance and Curtosis (84.05% accuracy):** This pair yields a relatively well-separated boundary, with a majority of red and blue points on opposite sides of the line. The increased accuracy suggests that Variance and Curtosis provide a better linear separation between the classes than some other feature pairs.
# 
# **Skewness and Entropy (50.77% accuracy):** There’s considerable overlap between classes, and the low accuracy reflects poor separation. This boundary is close to a random classifier, as the data points are not well-separated by these two features.
# 
# **Curtosis and Entropy (44.21% accuracy):** The accuracy is low, indicating that Curtosis and Entropy together are not effective for distinguishing between the classes in a linear manner.
# 
# **2) Can you find a pair of features that leads to better separation between the two classes?**
# Yes, based on the visual analysis:
# 
# Variance and Curtosis appears to be the best feature pair for separating the classes, as evidenced by the highest training accuracy (84.05%). The decision boundary with this pair effectively places most of the red points on one side and blue points on the other.
# 
# Variance and Curtosis (correlation = -0.38) might separate the classes better because the two features, when combined, form a clearer decision boundary.
# The negative correlation means that as Variance increases, Curtosis generally decreases. This specific relationship may position the classes more distinctly in the feature space, allowing the Perceptron to find a linear boundary that separates them better. Although Variance and Skewness have a lower absolute correlation (0.26), they may not place the classes as distinctly in the feature space.
# 
# Correlation alone does not determine classification performance. It’s more about how well the feature pair can separate the classes when visualized together. The effectiveness of a feature pair for linear classification is a combination of both the separation they create and the complementary information they capture about the classes.

# %% [markdown]
# #### Bonus Step 4: Incrementally Add Data (+ 5 points)

# %% [markdown]
# 1. Visualizing Incremental Learning: Another experiment to help understand the behavior of the Perceptron is to add data incrementally. Start with a small portion of
# the dataset and progressively add more data points to train the Perceptron.

# %%
# Function to incrementally train and visualize decision boundary
def incremental_learning_visualization(X_train, y_train, model, increments=5, x_label='Feature 1', y_label='Feature 2'):
    # Determine the size of each increment
    increment_size = len(X_train) // increments

    for i in range(1, increments + 1):
        # Select a subset of the training data
        X_subset = X_train[:i * increment_size]
        y_subset = y_train[:i * increment_size]

        # Retrain the model on the subset
        model.fit(X_subset, y_subset)

        # Extract weights and bias for the decision boundary
        w = model.w
        b = model.b

        # Plot the decision boundary
        print(f"Increment {i}: Using {len(X_subset)} data points")
        plot_decision_boundary(X_subset, y_subset, (w, b), x_label=x_label, y_label=y_label)

selected_features = ['variance', 'curtosis']
selected_data = pd.DataFrame(data_numpy[:, :-1], columns=['variance', 'skewness', 'curtosis', 'entropy'])[selected_features].values
selected_target = data_numpy[:, -1]

# Split the selected features into training and testing sets
X_train_sel, X_test_sel, y_train_sel, y_test_sel = train_test_split(selected_data, selected_target, test_size=0.2, random_state=42)

# Apply scaling to the selected features
scaler_sel = RobustScaler()
X_train_sel_scaled = scaler_sel.fit_transform(X_train_sel)
X_test_sel_scaled = scaler_sel.transform(X_test_sel)

# Initialize the Perceptron model
perceptron = Perceptron(learning_rate=0.01, epochs=10)


# %% [markdown]
# 2. Observe how the decision boundary shifts: As you add more data, observe how the
# hyperplane shifts and adapts to new points. This will help you understand how the
# Perceptron continuously adjusts the boundary to separate the classes.

# %%
# Visualize incremental learning
incremental_learning_visualization(X_train_sel_scaled, y_train_sel, perceptron, increments=5, x_label='Variance', y_label='Curtosis')

# %% [markdown]
# **1. How Does the Decision Boundary Evolve as More Data Is Added?**
# In practice, with fewer data points involved, the decision boundary is often unstable and may not represent an accurate separation between classes. As more data is introduced, the decision boundary starts to become representative of the underlying distribution of data. The Perceptron accommodates the new points in refining the boundary for a potentially better classification without errors.
# **Early Stages :**
#  With 219 data points, the decision boundary does not look far from alignment, but there is still significant overlap between classes. The Perceptron is only partially able to separate the red and blue classes - some red points lie on the "blue" side of the boundary, and vice-versa. At this stage, the boundary reflects the initial distribution quite strongly and is not fully representative of the whole dataset.
# 
# **Middle Stages :**
#  As we reach 657 data points, the decision boundary starts to better separate the classes, showing an improved fit with a slight reduction in misclassified points. However, since the data has overlapping classes, the boundary can’t perfectly separate all points. The model is adapting and refining its boundary to better fit the larger data distribution.
# 
# **Later Stages :** With 1095 data points, the decision boundary makes an even further move in order to cover all of the training data distribution. In such a way, the boundary is getting more representative because it describes the general direction of class separation. However, it is obvious that since the classes are overlapped, the Perceptron cannot achieve the perfect separation, and some of the red and blue points remain on the opposite sides of the line. This boundary has converged-it will not change very much even if many more points are included.
# 
# **2. Does the Perceptron Find a Stable Boundary After a Certain Number of Data Points?**
# Yes, by Increment 5-1095 data points, the Perceptron seems to converge and settle on a reasonably stable boundary. The boundary has adapted most toward the general distribution of the classes in the feature space, and it undergoes minimal shifts compared to earlier increments. This would be indicative that the model has learned the most representative boundary it can get based on features variance and Curtosis and the nature of the dataset.
# 
# **3. How Sensitive Is the Model to the Order in Which Data Points Are Introduced?**
# The initial increments show a decision boundary that adjusts noticeably as more data is added. In our dataset, where classes are not linearly separable, this sensitivity is particularly visible in the early stages, where the boundary may be influenced by the initial subset of points.
# By Increment 5, with over 1,000 data points, the decision boundary has largely stabilized. This implies that a single data point has less and less influence on the model as it sees more and more of the overall distribution. If the order of presentation in the initial data were changed, then the boundary may converge through some different path, often settling down to some slightly different final position.

# %% [markdown]
# #### Step 5: Analyzing the Hyperplane (5 points)
# 
# After running the experiments, analyze the hyperplane’s behavior across different feature
# sets and data inputs. Reflect on how the Perceptron algorithm adapts to the data and how
# different feature combinations lead to different decision boundaries. Anwer the guiding
# questions:
# 1. Why does the hyperplane change with different features or data points?
# 2. How does the decision boundary relate to the linearly separable nature of the data?

# %% [markdown]
# **1)**
# The Perceptron model learns a linear boundary based on the features it has been trained on. Changing features represents a change in different dimensions in the feature space, hence changing the perspective of the model looking at the data; thus, the decision boundary will adjust to newer dimensional relationships and separations caused by these features.
# Different pairs of features capture different relationships between the classes. Some might make the classes more separable, and others might show overlap between classes. Changing the feature often results in another boundary which represents the different structure of classes in that particular feature space. The hyperplane adjusts to the best separation it can find in that particular feature space.
# 
# Perceptron performs an update of weights on misclassifications. This perceptron revises its weights in such a way that if newer data is presented, it would misclassify fewer points, especially when the data is provided in batches. During the first few iterations, in which little information regarding the true distribution is obtained, the decision boundary is mostly a function of the initial subset of data. With each increase, the Perceptron sees an enlarged and more representative fraction of the dataset with which to fine tune the boundary. On a linearly separable dataset, after enough points had been presented, the boundary would stabilize. The model may continue updating its weights to best match those points as more data gets added, especially if there are points which were underrepresented previously.
# 
# **2)** 
# The decision boundary reflects the linear separability of the data in a specific feature space. The Perceptron should find a separating hyperplane that works for linearly separable data. However:
# 
# **Linearly Separable Data:** If the data happens to be linearly separable in the selected feature space, then after sufficient training, the perceptron converges to a stable decision boundary and is consistent even upon addition of more data points. The final boundary would show little or no intersection between the classes, hence clearly distinguishing them in 2D space.
# 
# **Non-Linearly Separable Data:** In cases where the data is not linearly separable, the boundary will not be easy to find by the Perceptron. This will continue to readjust with every increase in data and probably will never converge perfectly.
# 
# **Our Data (Not Perfectly Linearly Separable):**
# ndeed, in our data there is a class overlap: around the boundary, red and blue points are mixed. That means the data is not perfectly linearly separable, so the Perceptron can't find a hyperplane fully separating the classes without errors.
# In this case, the decision boundary thus represents a sort of optimal compromise: it positions itself in such a place to minimize the errors but is not able to completely separate all points. In fact, this turns out to be a boundary that keeps slightly shifting as more data keeps coming in, especially in places where the classes are overlapping.
# 
# Certain feature combinations may create a distribution in which classes appear more linearly separable, resulting in a clearer boundary. In contrast, feature combinations with significant overlap between classes will make it difficult for the Perceptron to find a stable hyperplane, leading to a boundary with more errors.

# %% [markdown]
# #### Step 6: Fisher’s Linear Discriminant Projection (10 points)
# 
# In this step, you will implement Fisher’s Linear Discriminant (LD) to project the
# dataset onto a 1D space and visualize the distribution of the two classes in the projected
# space using a histogram. The goal of Fisher’s LD is to find the direction in the feature
# space that maximizes the separation between two classes while minimizing the variance
# within each class. This technique projects the data onto a single dimension where the
# separation between the classes is optimized.

# %%
# Function to compute Fisher's Linear Discriminant projection direction
def fisher_ld_projection(X, y):
    """Compute Fisher's Linear Discriminant projection direction."""
    
    # Separate the data into two classes based on the labels
    X_class_0 = X[y == 0]
    X_class_1 = X[y == 1]
    
    # Calculate the mean vectors for each class
    mean_0 = np.mean(X_class_0, axis=0)
    mean_1 = np.mean(X_class_1, axis=0)
    
    # Compute the within-class scatter matrix for both classes
    S_w = np.cov(X_class_0, rowvar=False) + np.cov(X_class_1, rowvar=False)
    
    # Calculate the between-class scatter (difference of the means)
    mean_diff = (mean_1 - mean_0).reshape(-1, 1)
    
    # Compute the projection direction using Fisher's formula: w = S_w^-1 * (mean_1 - mean_0)
    w = np.linalg.inv(S_w).dot(mean_diff)
    
    # Normalize the direction vector to get a unit vector
    w = w / np.linalg.norm(w)
    
    return w.ravel()  # Return as a 1D vector


def project_data(X, direction):
    """Project data onto the Fisher LD direction."""
    return np.dot(X, direction)


# %% [markdown]
# **Fisher's Linear Discriminant Projection**
# 
# The goal of Fisher's Linear Discriminant is to find a projection direction that maximizes the separation between two classes in a dataset onto a single dimension. The following are the major steps usually involved in the projection of Fisher's Linear Discriminant:
# 
# **Class Separation:**
# 
# Split the data into two classes depending on their labels. This is a very important step since Fisher's LD works based on the comparison between the distributions of classes.
# 
# **Class Means:**
# 
# Calculate the mean vector of each class. The mean vectors express the central tendency for each class in the feature space and play an important role in finding the direction in such a way that it maximizes the distance between the two classes. 
# 
# **Within-Class Scatter Matrix:**
# 
# It depicts the spread/ variance that is contained in each class. It will be the addition of covariance matrices for the two classes. High within-class spread means higher overlap, and hence, the aim needs to be minimization of the within-class variance for making clear the separation.
# 
# **Between-Class Scatter:**
# 
# Now, compute the class means difference, which gives the direction that maximizes the separation between the classes: Fisher's LD then searches for a direction such that this between-class scatter is maximum compared with the within-class scatter. 
# 
# **Projection Direction (Fisher's Criterion):**
# 
#  Calculate the optimum projection direction using Fisher's criterion: w = Sw^−1 × (mean 1 − mean 0 ). One can see here that the formula involves an inverse of the within-class scatter matrix to scale the mean difference so as to highlight separation and reduce the overlap.
# This vector gives the direction onto which the data has to be projected such that the classes will be maximally separated.
# 
# **Normalizing Projection Direction:**
# 
# Normalize the direction vector such that it has a unit length. This normalization step is imperative for a uniform scale when the projections will be done.
# 
# **Data Projection onto Fisher LD Direction**
# Now that the direction is determined, project each data point onto this 1D line by taking the dot product of each sample with the direction vector. This projection summarizes all information from multiple features into a single dimension, often enhancing class separability in the process.

# %% [markdown]
# While not mandatory, it can be highly instructive to visualize the projection direction computed by Fisher’s LD in the original 2D feature space. This will help you understand how the data is being projected onto a 1D space and why this direction is optimal for class separation.

# %%
# Plot the 2D data with the projection direction

# Hint: You can use plt.scatter() to plot the 2D data with its features
# You can find the mean of the entire dataset for placing the direction vector
# Hint: You can use plt.quiver() method to visualize the direction vector 
# Do not forget to scale the direction vector to visualize it properly
# scale = 4 # Adjust this to control the length of the direction line


# Compute the Fisher LD direction
direction = fisher_ld_projection(X_train_sel_scaled, y_train_sel)

# Calculate the mean of the entire dataset to position the direction vector
mean_point = np.mean(X_train_sel_scaled, axis=0)

# Scale the direction vector for better visualization
scale = 1
direction_scaled = direction / np.linalg.norm(direction) * scale  # Normalize and scale the direction

# Plot the 2D data with the projection direction
plt.figure(figsize=(10, 6))

# Scatter plot of the two classes
plt.scatter(X_train_sel_scaled[y_train_sel == 0, 0], X_train_sel_scaled[y_train_sel == 0, 1], 
            color='blue', label='Class 0', alpha=0.5)
plt.scatter(X_train_sel_scaled[y_train_sel == 1, 0], X_train_sel_scaled[y_train_sel == 1, 1], 
            color='red', label='Class 1', alpha=0.5)

# Plot the Fisher LD direction vector
plt.quiver(mean_point[0], mean_point[1], direction_scaled[0], direction_scaled[1], 
           angles='xy', scale_units='xy', scale=1, color='black', width=0.005, label='Fisher LD Direction')

# Labels and legend
plt.xlabel('Variance')
plt.ylabel('Curtosis')
plt.title('2D Data with Fisher Linear Discriminant Projection Direction')
plt.legend()
plt.grid(True)
plt.show()


# %% [markdown]
# The black arrow represents the Fisher Linear Discriminant (FLD) direction, which is the optimal projection direction for separating the two classes.
# 
# The mean point of the dataset is used as the starting point of the arrow, giving a central reference for the direction.
# 
# The direction of the arrow indicates the optimal axis along which to project the data for maximum class separation. If we were to project each data point onto this line, we would achieve the best possible 1D separation of the classes given this pair of features. 
# 
# By projecting the data along this direction, the Fisher LD method attempts to place the two classes as far apart as possible on a single axis, which could potentially improve linear separability in a 1D space. The Fisher direction focuses on maximizing the distance between class means along the direction of projection.

# %% [markdown]
# Plot a histogram showing the distribution of the
# projected data for each class in the 1D space. The histogram will help you visualize
# how well the two classes are separated by the Fisher’s LD projection.

# %%
# Plot the histogram of the projected data

# Project the data onto the Fisher LD direction
projected_data = project_data(X_train_sel_scaled, direction)

# Plot histogram of the projected data for each class
plt.figure(figsize=(10, 6))

# Histogram for Class 0
plt.hist(projected_data[y_train_sel == 0], bins=30, alpha=0.5, label='Class 0', color='blue')

# Histogram for Class 1
plt.hist(projected_data[y_train_sel == 1], bins=30, alpha=0.5, label='Class 1', color='red')

# Labeling the plot
plt.xlabel('Projected Data (Fisher LD)')
plt.ylabel('Frequency')
plt.title('Distribution of Projected Data for Each Class')
plt.legend()
plt.grid(True)
plt.show()


# %% [markdown]
# Answer the guiding questions:
# 1. How well does Fisher’s LD separate the two classes in the 1D projected space?
# 2. Compare the separation of the two classes in the original 2D space (used in the
# Perceptron) versus the 1D Fisher’s LD projection. What do you observe about the
# class distributions in these spaces?

# %% [markdown]
# **1)**
# Fisher's LD gives a fairly good separation between the two classes in the 1D projected space as it can be viewed from the following histogram:
# 
# It is clear, in fact, that Fisher's Linear Discriminant succeeded in increasing the separation between Class 0 and Class 1 in the 1D projected space. As might be seen from the histogram, there are sharp peaks for each class. Actually, that supports the fact that the projection direction chosen by FLD maximizes the distance between the means of the two classes and thereby increases their separability as compared to the original feature space. Despite effective separation, there is some leakage in one class with respect to the other, especially around the central region near zero. This indicates some overlap and hence suggests that the classes are not perfectly linearly separable in 1D. The algorithm has projected the data along the Fisher LD direction and has identified an axis that best discriminates between the two classes.
# 
# **2)**
# **Original 2D Space:**
# In the original 2D space (using features like Variance and Curtosis), the classes show clear clustering tendencies, but there is significant overlap between them.
# The perceptron decision boundary indeed gives a line that tries to segregate the classes, but it cannot provide complete separation because the data is not perfectly linearly separable. Points from both the classes are intermingled near the boundary, indicating that clean linear separation is not possible with the 2D feature space.
# 
# **1D Fisher’s LD Projection:**
# This is indicative of a better separation in the 1D projected space using Fisher's LD than is present in the original 2D space, where class distributions are more spread out from each other.
# The projection positions the two classes along an axis in the FLD direction where, in this direction, the distance between their means is maximized. For 1D projections, this would result in better clusters than those that are easily classified from overlapping distributions exhibited in 2D.
# However, the overlap of the central region shows that even in the case of FLD, for which the projection is optimized, classes are not completely separable due to their intrinsic overlap.
# 

# %% [markdown]
# ## Model Experiments Reflection
# 
# In my experiments with the Perceptron and Fisher's Linear Discriminant, some strengths and weaknesses of both models and also some implementation challenges could be identified.
# 
# **Strengths of the Models**
# 
# **Perceptron:**
# 
#  Perceptron model was able to locate a good linear decision boundary and generalised well from the training data. As I have trained the model incrementally, I could observe how the decision boundary evolved, and I got insight into the learning process for the model.
# 
# **Fisher's LD:**
# 
#  FLD did a very good job in mapping the data to a 1D space in such a way that maximized class separation. As such, it could be helpful in dimensionality reduction and visualization. It clearly separated classes in 1D, and classification is simplified.
# 
# ### Limitation of Models
# 
# **Perceptron:** 
# 
# In the case of nonlinear separable data, perceptron miserably fails. This leads to misclassification for the overlapping areas. Moreover, convergence is highly affected by learning rate and initialization.
# 
# **Fisher's LD:**
# 
#  FLD In 1D, FLD assumed linear separability. Since the separation boundary was complex between classes, there was some leakage of classes. Further, this classifier depends on the class distribution, and therefore it cannot be used when the dataset is imbalanced
# 
# **Challenges Overcome**
# 
# **Data Scaling and Preprocessing:**
# 
# Data scaling was indispensable in most experiments mainly to avoid many problems such as data leakage. Splitting before scaling was one of the key issues so that biased evaluation of the test set would not occur, and it had to be implemented in a consistent manner to allow for unbiased model evaluation.
# 
# **Class reversal is not possible in FLD:**
# In the implementation of FLD, the class reversal problem was that sometimes the direction of projection changed, resulting in the classes switching places in 1D space. This related to the sign of the FLD projection vector and the order of the differences of means. It needed careful monitoring of the direction of projection to keep the trend in class separation consistent.


