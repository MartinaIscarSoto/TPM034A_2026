# %% [markdown]
# # TPM034A Machine Learning for socio-technical systems 
# ## `Lab session 02: Artificial Neural Networks`
# 
# **Delft University of Technology**<br>
# **Q2 2026**<br>
# **Instructor:** Sander van Cranenburgh & Francisco Garrido Valenzuela<br>

# %% [markdown]
# ### `Instructions`
# 
# **Lab sessions aim to:**<br>
# * Show and reinforce how models and ideas presented in class are used in practice.<br>
# * Help you gather hands-on machine learning skills.<br>
# 
# **Lab sessions are:**<br>
# * Learning environments where you work with Jupyter notebooks and where you can get support from TAs and fellow students.<br> 
# * Not graded and do not have to be submitted. 

# %% [markdown]
# ### `Use of AI tools`
# 
# AI tools, such as ChatGPT and GitHub Copilot, are powerful tools to assist with programming. Moreover, in your future careers, you will work in a world where such tools are widely available. As such, we encourage you to learn to use AI tools effectively.
# 
# However, remember that the **primary objective of lab sessions is not to finish it, but to learn from it and develop your skills**. AI tools can help you achieve this, but they can also undermine your learning if you rely on them too heavily, see this recent [article](../../Assets/chatbots-and-thinking-english.pdf). Being able to instruct an AI tool to solve a problem is not the same as understanding how to solve it yourself. Understanding requires some effort and friction. You should therefore remain actively involved in conceptualising problems, structuring analyses, interpreting results, and critically evaluating AI-generated solutions.
# 
# > ⚠️ **Important:** We recommend using AI tools carefully, particularly because you will **NOT** have access to them during the *practical exam* (as internet access will be restricted). Therefore, at all times, make sure you understand what you are doing, not just that your code works.

# %% [markdown]
# ### `Google Colab workspace set-up`
# 
# Uncomment the following cells code lines if you are running this notebook on Colab

# %%
#!git clone https://github.com/TPM034A/TPM034A_2026
#!pip install -r TPM034A_2026/requirements.txt
#!mv "/content/TPM034A_2026/Lab_sessions/lab_session_02/data" /content/data

# %% [markdown]
# ### `Application: Mode choice prediction` <br>
# In this lab session, we will use ANN to predict mode-choice behaviour. In transportation, policy-makers often estimate the potential change in mode-choice behaviour resulting from a proposed policy, such as fuel levies, subsidization of public transport, or speed limits. Additionally, they use it for planning transport infrastructure. Based on travel demand forecast e.g. roads are widened or new train connections are built. Traditionally, mode choice predictions are based on classic econometric tools. Recently, the high prediction performance of ML methods appeals to researchers to use ML for predicting choice behaviour too. In this lab session, you will develop ANNs to predict mode behaviour and assess its performance.<br>
# 
# 
# **Learning objectives**. After completing the following exercises you will be able to: <br>
# 1. `Prepare data` for training
# 2. Train `MultiLayerPerceptron` (MLP) - a particular type of artifical neural network - for a classification task<br>
# 3. `Tune` the `hyperparameters` to improve the model performance<br>
# 4. `Assess the performance` of competing models based on various performance measures, including confusion matrices, and Precision, Recall and Matthew's coefficient<br>
# 
# #### `Organisation`
# This lab session comprises **`6`** parts:
# 1. Preparing (choice) data for training Artificial Neural Networks
# 2. Training a MultiLayerPerceptron (MLP) neural network
# 3. Using Early stopping to avoid overfitting
# 4. Using k-fold cross validation to evaluate generalisation performance
# 5. Tuning hyperparameters
# 6. Evaluating performance of trained models
# 
# and comprises **`7`** `exercises`.

# %%
# Import required Python packages and modules
import pandas as pd
import sklearn as sk
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import random

# Import selected functions and classes from Python packages
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import ConfusionMatrixDisplay, log_loss, matthews_corrcoef, make_scorer, classification_report, confusion_matrix
from matplotlib.ticker import FixedLocator


# Setting
pd.set_option('display.max_columns', None)

# %%
# Fix the seed numbers for reproducibility
np.random.seed(42)
random.seed(42)

# %% [markdown]
# #### 1. Preparing (choice) data for training Artificial Neural Networks<br>
# To prepare the data set, we will:<br>
# - 1.1 **Load** the data set<br>
# - 1.2 **Inspect** and **Clean** the data set<br>
# - 1.3 **Discover and visualise** the data <br>

# %% [markdown]
# ##### 1.1. Load the choice data<br>

# %%
# Load mode choice data into a pandas DataFrame
data_folder = Path('data')
df = pd.read_csv(data_folder/'swissmetro.dat', sep = '\t')

# %% [markdown]
# ##### 1.2 Inspect and clean the data<br>
# Before starting to analyse your data, make sure you understand what features are in your data.<br>
# Therefore, it is `highly recommended` to look at the description of the data set. [Click here](data/CS_SwissmetroDescription.pdf) to open the pdf.

# %%
# Inspect the range and distribution statistics 
df.describe()

# %%
# Inspect the data types in the df
df.info()

# %%
# Data cleaning

# Only keep data for purposes 'Commute" and "Business"
df.drop(df[(df.PURPOSE != 1) & (df.PURPOSE != 3)].index, inplace=True) 

# Drop rows with unknown choices (CHOICE == 0)
df.drop(df[df.CHOICE == 0].index, inplace=True) 

# In case of missing values, we replace them with 0
df.fillna(0, inplace = True) 

# %% [markdown]
# ##### 1.3 Discovering and visualising the data<br>
# Before starting to analyse your data with models, it is advisable to start with some **descriptive analyses**.<br>
# Therefore, we first look at the distribution and correlations of key features in the data.

# %% [markdown]
# ### <span style="color:skyblue">Exercise 1: Is the data set (im)balanced?</span> 
# `A` Create a histogram showing how often TRAIN, SM and CAR are chosen. Do not forget to add labels to the columns<br>
# `B` Interpret the the histogram. Is the data set imbalanced? <br>

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# ANSWERS

#A
label_map = {1: "1 - TRAIN", 2: "2 - SM", 3: "3 - CAR"}

ax = sns.countplot(
    data=df, x="CHOICE", order=[1, 2, 3], color="steelblue"  # Un solo color sobrio
)

ax.set_xticklabels([label_map[i] for i in [1, 2, 3]])
ax.set_title("Count of CHOICE")
ax.set_xlabel("CHOICE")
ax.set_ylabel("Count")

for container in ax.containers:
  ax.bar_label(container, padding=3)

plt.tight_layout()
plt.show()

# %%
# B) We see that the target variable is not well balanced. SM is much more often chosen than TRAIN or CAR.

# %%
#SOLUTION 
fig, axes = plt.subplots(1, 1, figsize=(8, 4))
axes = sns.countplot(x = "CHOICE", data = df)
ylabels = ['Train', 'SM', 'Car']
axes.xaxis.set_major_locator(FixedLocator([0, 1, 2]))
axes.set_xticklabels(ylabels)
plt.show()

# %% [markdown]
# ### <span style="color:skyblue">Exercise 2: Explore correlations between features</span> 
# `A` Create a heatmap to identify what features particularly correlate with the **CHOICE**<br>
# `B` Identify the features that strongly correlate (corr >0.9) (if any). Do they make sense? <br>
# Hint: to do so you will need the description of the features [Click here](https://github.com/TPM34A/Q2_2022/blob/main/Lab_sessions/lab_session_02/data/CS_SwissmetroDescription.pdf) to open the pdf.

# %% [markdown]
# Because CHOICE is stored as integers (1, 2, 3), Python and Pandas don't automatically know it's a category. If you treat it like a normal number, weird things happen:

# %%
# heatmap of correlations
# Create plot
f, axes = plt.subplots(figsize=(18,15))
plt.tight_layout()

# Since choice is categorical, we one-hot encode them (a.k.a dummy encoding)
dff = df.copy()
dff['CHOICE1'] = dff['CHOICE'] == 1
dff['CHOICE2'] = dff['CHOICE'] == 2
dff['CHOICE3'] = dff['CHOICE'] == 3

# Compute correlation matrix
corr = dff.corr()

# Create upper triangular matrix to mask the upper triangular part of the heatmap
corr_mask = np.triu(np.ones_like(corr, dtype=bool))

# Generate a custom diverging colormap (because it looks better)
corr_cmap = sns.diverging_palette(230, 20, as_cmap=True)

# Plot the heatmap
sns.heatmap(corr, mask = corr_mask, cmap=corr_cmap, annot=True,fmt=".2f",annot_kws={"size": 8},square = True, linewidths=.5, ax = axes)

# Show plot
plt.show()

# %%
# B) In general we seen that travel cost and travel times strongly correlate, within and across modes. This makes perfect sense.
# GA negatively correlates with SM_CO and TRAIN_CO. This is by design, as we set costs to zero for concession card holders
# TICKET correlates negatively with TRAIN and SM costs. TICKET is a categorical variable, with various forms of discount. 

# %% [markdown]
# #### 2. Training a MultiLayerPerceptron (MLP)
# To train an MLP (or any other sorts of artifical neural networks) we must take the following steps:<br>
# - 2.1 **Splitting** the data in a training and test data set<br>
# - 2.2 **Scaling** the features<br>
# - 2.3 **Creating the model object**<br>
# - 2.4 **Training** the model on the train data<br>
# - 2.5 **Evaluating** the performance on the test data

# %% [markdown]
# ##### 2.1 Splitting the data in a train set and a test set<br>
# Training ML models always involves a **train** and a **test** data set. The train set is used to update the weights of the model. That test set is used to evaluate the **generalisation performance** of the model.

# %%
# Create the list of features that we want to use in the model
features = ['PURPOSE', 'FIRST', 
            'TICKET', 'WHO', 'LUGGAGE', 'AGE', 
            'MALE', 'INCOME', 'GA', 'ORIGIN', 
            'DEST', 'TRAIN_TT', 'TRAIN_CO', 
            'TRAIN_HE', 'SM_TT', 'SM_CO', 
            'SM_HE', 'SM_SEATS', 'CAR_TT', 'CAR_CO',
            'TRAIN_AV', 'SM_AV', 'CAR_AV']
X = df.loc[:,features]

# Create the target
Y = df['CHOICE']

# %%
# Split the data using sk-learn's `train_test_split` function
# Note that we use 60% for training and 40% for testing
# Note that we set the random_state, in order to replicate results later (do not change) 
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, random_state = 42, test_size = 0.4)

# %% [markdown]
# ##### 2.1 Scaling the features<br>
# To efficiently train ANNs it strongly recommended to **scale** (a.k.a. normalise) the features. There are several ways to scale your data. A commonly used scaler of `sk-learn` is called 'StandardScaler'. This scaler normalises the variance and shift the location of the distribution to zero, see https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html

# %%
# Initiate scaler object & fit to data
scaler = StandardScaler()  
scaler.fit(X_train)  

# Create new dataframe X_scaled containg the scaled features
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# %% [markdown]
# ##### 2.3 Creating the model object<br>
# A MultiLayerPerceptron (MLP) is a fully-connected feed-forward neural network. We create the MLP using `sk-learn's` MLPClassifier function. 

# %%
# Create 'plain vanilla' MLP object
# Declare the number of layers and nodes per layer
# layers = (a,b) means two layer with a nodes in the 1st hidden layer and b nodes in the 2nd hidden layer
layers = (10,10)

# Define MLP architecture, optimiser and hyperparameters:
# We use Adam optimiser
# We use the learning rate to 0.001
# We use L2 regularisation of 0.1
# We use a batch size of 250 observations
# We use tanhg activation (transfer function)
# We set the max number of epochs to 2000
mlp = MLPClassifier(hidden_layer_sizes = layers, solver='adam', learning_rate_init = 0.001, alpha=0.1, batch_size=250, activation = 'tanh', max_iter = 2000) 

# %% [markdown]
# ##### 2.4 Training the model<br>
# To train the MLP we use the '.fit' function.  

# %%
# Train the MLP using the train data.
mlp.fit(X_train_scaled, Y_train)

# %%
# It is good practice to look at the learning curve, to see how much the model has improved from the initial point,
# and how is has evolved over epochs.
fig, ax = plt.subplots(figsize = (16,8))
plt.plot(mlp.loss_curve_)
ax.set_xlabel('Epoch')
ax.set_ylabel('Cross entropy loss')
ax.grid(True,linewidth = 0.5)
ax.set_ylim(0.0,1.2)
ax.set_xlim(0,mlp.n_iter_)
ax.set_title(f'Cross entropy loss on the TRAINING DATA. \nBest CE = {mlp.loss_:4.3f}')
# The plot illustrates that the training stops when the training loss does no longer improve more that a given tolerance (e.g. 1e-6), or reaches max_iter

# %% [markdown]
# ##### 2.5 Evaluating the model performance<br>
# To evaluate the generalisation performance of our MLP, we look at the accuracy and cross-entropy on the train and test data sets.

# %%
# Let's create a function that returns the accuracy and the cross entropy, for the train and test data sets
def calculate_acc_ce(mlp,X_train,Y_train,X_test, Y_test):
    
    def calculate_acc(mlp,X,Y):
        accuracy = mlp.score(X,Y)
        return accuracy

    def calculate_ce(mlp,X,Y):
        # Compute cross entropy
        # Use the model object to predict probabilities per class
        prob = mlp.predict_proba(X)

        # Multiply the probabilities with Y (0/1 array), and sum along the row axis to obtain the predicted probability of the target
        Y_dummy = pd.get_dummies(Y).to_numpy()
        prob_chosen = np.sum(prob*Y_dummy,axis=1)    
        
        # Take the logarithm
        log_prob_chosen = np.log(prob_chosen)

        # Compute the cross entropy
        cross_entropy = -np.sum(log_prob_chosen)/len(Y)
        return cross_entropy

    # Compute the accuracy
    acc_train = calculate_acc(mlp,X_train,Y_train)
    acc_test  = calculate_acc(mlp,X_test,Y_test)

    # Apply cross entropy function
    ce_train = calculate_ce(mlp,X_train,Y_train)
    ce_test = calculate_ce(mlp,X_test,Y_test)
    return acc_train, acc_test, ce_train, ce_test 

# %%
# Apply our evaluation function
accuracy_train, accuracy_test, cross_entropy_train, cross_entropy_test = calculate_acc_ce(mlp,X_train_scaled,Y_train,X_test_scaled, Y_test)

# Print the results
print('\t\t Train set\t Test set')
print(f'Accuracy\t {accuracy_train:0.3f}\t\t {accuracy_test:0.3f}')
print(f'Cross entropy\t {cross_entropy_train:0.3f}\t\t {cross_entropy_test:0.3f}')

# %% [markdown]
# ### <span style="color:skyblue">Exercise 3: Does using more nodes improve the model performance?</span> 
# `A` Calculate the number of weights consumed by the current MLP with 10 hidden nodes in 2 hidden layer. <br>
# `B` Retrain your model several times with {10,30,60,90} nodes. Report the cross-entropy performance on the train and test data sets.<br>
# `C` Does increasing the number of nodes lead to a lower cross-entropy on the train and or test set? What is happening?<br>
# `D` Suppose you would have many more choice observations from this survey. Would that enable you to develop a much better model with a cross-entropy performance of say <0.10 (on the test set)? Explain your answer. <br>

# %%
#A
weights_only = sum(w.size for w in mlp.coefs_)
biases_only = sum(b.size for b in mlp.intercepts_)
total_params = weights_only + biases_only

print(f"Weights only:       {weights_only}")  # 10*features; Weight = (23 * 10 + 10 * 10 + 10 * 3) 
print(f"Biases only:        {biases_only}")  # 23; Bias = 10 + 10 + 3
print(f"Total parameters:   {total_params}")  # Weight + Bias

# %%
#B
node_counts = [10, 30, 60, 90]
results = []

for n in node_counts:
  # Keep 2 hidden layers with n nodes each: (10, 10), (30, 30), (60, 60), (90, 90)
  mlp = MLPClassifier(
      hidden_layer_sizes=(n, n),
      solver="adam",
      learning_rate_init=0.001,
      alpha=0.1,
      batch_size=250,
      activation="tanh",
      max_iter=2000,
      random_state=42,  # Ensures reproducible comparisons across runs
  )
  mlp.fit(X_train_scaled, Y_train)

  # Cross-entropy requires predicted class probabilities, not hard class labels
  train_probs = mlp.predict_proba(X_train_scaled)
  test_probs = mlp.predict_proba(X_test_scaled)

  train_ce = log_loss(Y_train, train_probs)
  test_ce = log_loss(Y_test, test_probs)

  # Optional: also track accuracy and parameter count for context
  # train_acc = accuracy_score(Y_train, mlp.predict(X_train_scaled))
  # test_acc = accuracy_score(Y_test, mlp.predict(X_test_scaled))
  
  n_weights = sum(w.size for w in mlp.coefs_)

  results.append({
      "Hidden Layers": f"({n}, {n})",
      "Weights": n_weights,
      "Train Cross-Entropy": round(train_ce, 4),
      "Test Cross-Entropy": round(test_ce, 4),
      # "Train Acc": round(train_acc, 4),
      # "Test Acc": round(test_acc, 4),
  })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# %%
# C On the training set the cross entropy goes down. On the test set is does not. Actually the performance gets worse
# D No probably not. There is irreducible error in choice data. Human choice behaviour is to some extent random

# %% [markdown]
# #### 3. Using Early stopping to avoid overfitting
# Early stopping refers to a technique that stops the training of the network when the performance on the test data set no longer improves. Thereby, early stopping avoids the model to overfit the data. It essentially stops the training before the model can overfit.  

# %%
# Note this is the same 'plain vanilla' MLP, but now we set early_stopping = True
# A validation_fraction is added. This fraction is the proportion of training data to set aside as validation set for early stopping. This data set is used to determine when to stop. 
# The training stops when the performance on the validation data set does not improve for n_iter_no_change in a row
# The validation data set is a subset of the training data set.
# We use the MLP with 10 nodes and two hidden layer again.
layers = (10,10)
n_iter_no_change = 10
mlp_early_st = MLPClassifier(hidden_layer_sizes = layers, solver='adam', learning_rate_init = 0.001, alpha=0.1, batch_size=250, activation = 'tanh', max_iter = 2000, early_stopping=True, n_iter_no_change = n_iter_no_change,validation_fraction = 0.25) 

# Train the MLP using the train data
mlp_early_st.fit(X_train_scaled, Y_train)

# %%
# It is good practice to look at the learning curve, to see how much the model has improved from the initial point,
# and how is has evolved over epochs.
# The learning curve plot also illustrates well what early stopping does.
fig, ax = plt.subplots(figsize = (16,8))
plt.plot(mlp.loss_curve_,label=f'MLP with {mlp.hidden_layer_sizes} hidden nodes, WITHOUT early stopping')
plt.plot(mlp_early_st.loss_curve_,label=f'MLP with {mlp_early_st.hidden_layer_sizes} hidden nodes, WITH early stopping')
ax.set_xlabel('Epoch')
ax.set_ylabel('Cross entropy loss')
ax.grid(True,linewidth = 0.5)
ax.set_ylim(0.0,1.2)
ax.set_xlim(0,mlp.n_iter_)
ax.set_title('Effect of early stopping')
ax.legend()
plt.show()

# %%
# Let's evaluate the performance of the MLP with early stopping using our evaluation function
accuracy_train_early_st, accuracy_test_early_st, cross_entropy_train_early_st, cross_entropy_test_early_st = calculate_acc_ce(mlp_early_st,X_train_scaled,Y_train,X_test_scaled, Y_test)

# Report results
print('\t\t Train set\t Test set')
print(f'Accuracy\t {accuracy_train_early_st:0.3f}\t\t {accuracy_test_early_st:0.3f}')
print(f'Cross entropy\t {cross_entropy_train_early_st:0.3f}\t\t {cross_entropy_test_early_st:0.3f}')

# %% [markdown]
# ### <span style="color:skyblue">Exercise 4: Can we overfit with early stopping?</span> 
# `A` Did early stopping reduced overfitting? How can you see this from the results?<br>
# `B` Try if early stoppping also helps to avoid overfitting when using more nodes, e.g. 90 nodes

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# ANSWERS

# A Yes, it works very well in voiding overfitting. This can be seen by the comparively small gap between the cross entropy on the train and test data sets
# B Yes, even with 90 nodes, the gap in the cross entropy between the train and the test data sets stays small

# %%
layers = (90,90)
n_iter_no_change = 10
mlp_early_st = MLPClassifier(hidden_layer_sizes = layers, solver='adam', learning_rate_init = 0.001, alpha=0.1, batch_size=250, activation = 'tanh', max_iter = 2000, early_stopping=True, n_iter_no_change = n_iter_no_change,validation_fraction = 0.25) 

# Train the MLP using the train data
mlp_early_st.fit(X_train_scaled, Y_train)

# %%
# It is good practice to look at the learning curve, to see how much the model has improved from the initial point,
# and how is has evolved over epochs.
# The learning curve plot also illustrates well what early stopping does.
fig, ax = plt.subplots(figsize = (16,8))
plt.plot(mlp.loss_curve_,label=f'MLP with {mlp.hidden_layer_sizes} hidden nodes, WITHOUT early stopping')
plt.plot(mlp_early_st.loss_curve_,label=f'MLP with {mlp_early_st.hidden_layer_sizes} hidden nodes, WITH early stopping')
ax.set_xlabel('Epoch')
ax.set_ylabel('Cross entropy loss')
ax.grid(True,linewidth = 0.5)
ax.set_ylim(0.0,1.2)
ax.set_xlim(0,mlp.n_iter_)
ax.set_title('Effect of early stopping')
ax.legend()
plt.show()

# %%
# Let's evaluate the performance of the MLP with early stopping using our evaluation function
accuracy_train_early_st, accuracy_test_early_st, cross_entropy_train_early_st, cross_entropy_test_early_st = calculate_acc_ce(mlp_early_st,X_train_scaled,Y_train,X_test_scaled, Y_test)

# Report results
print('\t\t Train set\t Test set')
print(f'Accuracy\t {accuracy_train_early_st:0.3f}\t\t {accuracy_test_early_st:0.3f}')
print(f'Cross entropy\t {cross_entropy_train_early_st:0.3f}\t\t {cross_entropy_test_early_st:0.3f}')

# %% [markdown]
# #### 4. Using k-fold cross validation to evaluate generalisation performance
# k-fold cross validation is commonly used to more accurately **evaluate the generalisation performance** of a given network. It improves a simple train-test split approach in that it systematically cuts the data set in k pieces. k-fold cross validation is especially crucial when tuning hyperparameters (as we will see later).

# %%
# Create MLP object (plain vanilla MLP without early stopping)
layers = (10,10)
mlp_cv = MLPClassifier(hidden_layer_sizes = layers, solver='adam', learning_rate_init = 0.001, alpha=0.1, batch_size=250, activation = 'tanh', max_iter = 2000) 

# Create scoring function
# It is necessary to create a scoring function when working with cross_validate of sk-learn
# We set `greater_is_better` to `False` as we are minimising cross entropy loss
logloss = make_scorer(log_loss, greater_is_better = False, response_method='predict_proba')

# Apply cross_validate, using e.g. 5 folds
# Since we use cross-validation training takes n_folds times longer than using a train-test split
n_folds = 5
cv_results = cross_validate(mlp_cv,X_train_scaled,Y_train,cv = n_folds, scoring=logloss,return_train_score=True)

# %%
# Plot the train and test performance in a bar plot, for each fold
fig, ax = plt.subplots(figsize=(10, 6))
x_axis = np.arange(n_folds)
ax.bar(x_axis + -0.125, -cv_results['train_score'], color = 'b', width = 0.25,label = 'Train data set')
ax.bar(x_axis +  0.125, -cv_results['test_score'], color = 'g', width = 0.25,label = 'Validation split')
ax.set_xlabel('fold #')
ax.set_ylabel('cross entropy')
ax.grid()
ax.legend()
ax.set_title(f'Cross entropy on train and validation split per fold\nAvg train CE: {np.mean(-cv_results["train_score"]):.3f}, Avg val CE: {np.mean(-cv_results["test_score"]):.3f}')
plt.show()

# %% [markdown]
# $\color{red}{\text{Hence, this cross validation analysis supports the finding that a plain vanilla MLP (i.e. without early stopping) overfits the data considerably}}$

# %% [markdown]
# #### 5. Tuning hyperparameter
# When training MLPs (and most other ML models) there are several parameters we can **'tune'** (optimise) to improve the model's performance. The process of doing this is called **hyperparameter tuning**. Hyperparameter tuning can be done manually, but that is unwieldy. The `GridSearchCV` function in `sk-learn` automates the hyperparameter tuning process. When tuning the hyperparameters, it is mandatory to use a k-fold cross validation approach. Otherwise, there is a risk of overfitting on the test set *because* the parameters can be tweaked until the estimator performs optimally on the test data set.

# %%
# Create MLP object (plain vanilla MLP)
mlp_gs = MLPClassifier(activation = 'tanh', solver='adam', batch_size=250, max_iter=4000)

# Define the hyperparameter search space
# 'hidden_layer_sizes' defines the number of nodes and layers
# 'alpha' governs the L2 regularisation
# 'learning_rate_init' governs the learning rate.
hyperparameter_space = {
    'hidden_layer_sizes': [(5),(5,5),(10,10),(20,20)],
    'alpha': [1,1e-2,1e-4],
    'learning_rate_init': [0.01,0.001,0.0001]}

# Create scoring function
logloss = make_scorer(log_loss, greater_is_better = False, response_method='predict_proba')

# Create the grid_search object, with using the MLP classifier
folds = 5 # Number of cross validation splits
mlp_gridsearch = GridSearchCV(mlp_gs, hyperparameter_space, n_jobs=-1, cv=folds,scoring = logloss)

# %%
# if the model RF_gridsearch.pickle does not exist, conduct the gridsearch, else load the grid_search object
if not Path('Lab_sessions/lab_session_02/data/mlp_gridsearch.pickle').exists():
    
    # Execute the training/gridsearch
    # Note that this is computationally expensive! 
    # It may take up to 5 minutes, since 3 x 3 x 3 = 27 models need to be trained, each with 5 folds (=135)
    print('Starting gridsearch, this may take several minutes...')
    mlp_gridsearch.fit(X_train_scaled, Y_train)

    # Save the trained grid_search object
    with open('data/mlp_gridsearch.pickle', 'wb') as f:
        pickle.dump(mlp_gridsearch, f)
else:
    # Load the trained grid_search object
    with open('data/mlp_gridsearch.pickle', 'rb') as f:
        mlp_gridsearch = pickle.load(f)

# Print the best parameters
print('Best parameters:')
print(f'Tuned hyperparameters:\n{mlp_gridsearch.best_params_}')
print(f'Best cross entropy loss:\t{(-mlp_gridsearch.best_score_):0.3f}')

# %% [markdown]
# Visualise the hyperparameter tuning results

# %%
# Collect results into a new pandas dataframe
df_gridsearch = pd.DataFrame.from_dict(mlp_gridsearch.cv_results_)
    
# Add new column with a label for the hyperparameter combinations
df_gridsearch['gs_combinations'] = 'L2 = '+ df_gridsearch['param_alpha'].astype('str') + '; Learning_rate = '+ df_gridsearch['param_learning_rate_init'].astype('str') + '; Layers = ' + df_gridsearch['param_hidden_layer_sizes'].astype('str')
df_gridsearch = df_gridsearch.sort_values('rank_test_score')

# Visualise deviation in performance across hyper parameter settings
plt.figure(figsize = (16,6))
ax = sns.barplot(x = df_gridsearch.gs_combinations,y=-df_gridsearch.mean_test_score,palette="Blues_d", hue=df_gridsearch.gs_combinations, legend = False)
plt.xticks(rotation=90)
plt.xlabel('Hyperparameter combinations')
plt.ylabel('Cross entropy loss\n(lower is better)')
plt.title('MLP Classifier: Cross entropy loss for different hyperparameter combinations')
plt.show()

# %% [markdown]
# ### <span style="color:skyblue">Exercise 5:  Hyperparameter tuning</span> 
# `A` What hyperparameter turns out to be particularly impactful on the model performance?<br>
# `B` Can you think of reasons why this could be the case?
# 

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# ANSWERS
# A The L2 regurlarisation turns out to be very important. The top X best performing models all have alpha = 1
# B The data are comparatively small, relatively to the number of weights in the network. 
# Therefore, we not to strongly penalise the weights in the model to avoid it from capturing quirks in the data

# %% [markdown]
# **(Re)Training the model with optimised hyperparameters**<br> 
# After completing hypertuning, you know the optimal hyperparameters. <br>
# Therefore, after hypertuning we always retrain the model using the optimised hyperparameters, and do not have to keep splits of the data apart for evaluation.

# %%
# Create a new mlp object using the optimised hyperparameters, just using the train/test split
layers = mlp_gridsearch.best_params_['hidden_layer_sizes']
lr = mlp_gridsearch.best_params_['learning_rate_init']
alpha = mlp_gridsearch.best_params_['alpha']
mlp_gs = MLPClassifier(hidden_layer_sizes = layers, solver='adam', learning_rate_init = lr, alpha=alpha, batch_size=250, activation = 'tanh', max_iter = 2000) 

# Train the model
mlp_gs.fit(X_train_scaled,Y_train)

# %%
# Let's also evaluate performance of the hypertuned model using our evaluation function
accuracy_train_gs, accuracy_test_gs, cross_entropy_train_gs, cross_entropy_test_gs = calculate_acc_ce(mlp_gs,X_train_scaled,Y_train,X_test_scaled, Y_test)

# Report results
print('\t\t Train set\t Test set')
print(f'Accuracy\t {accuracy_train_gs:0.3f}\t\t {accuracy_test_gs:0.3f}')
print(f'Cross entropy\t {cross_entropy_train_gs:0.3f}\t\t {cross_entropy_test_gs:0.3f}')

# %% [markdown]
# #### 6. Evaluating and comparing performances across trained models
# 
# To evaluate the performance of a wide range is metrics are available, beyond generalisation performance.<br>
# Here, we look at:<br>
# i. Confusion matrix<br>
# ii. Precision and Recall<br>
# iii. Matthew's correlation coefficient

# %% [markdown]
# **i) Confusion matrix**<br>
# Confusion matrices shows counts from predicted and actual outcomes. The counts on the diagonal are correctly classified outcomes (the model predictions and the ground truth are the same). The counts on the off-diagonal elements are the misclassified outcomes. Hence, the best classifier will have a confusion matrix with only diagonal elements and the rest of the elements set to zero.

# %%
# Predict the choices for the test data set, using the MLP trained with early stopping and MLP with hyperparameters tuned
Y_pred_early_st  = mlp_early_st.predict(X_test_scaled)  # 0/1 predictions of MLP trained with early stopping
Y_pred_gs = mlp_gs.predict(X_test_scaled)                      # 0/1 predictions of MLP with hyperparameters tuned

# Show the confusion matrices, to compare the hyperparameter tuned network with the early stopping network
fig, ax = plt.subplots(2,2,figsize = (16,12))
plt.tight_layout(pad=7)
ylabels = ['Train', 'SM', 'Car']

# Confusion matrix for MLP with early stopping
cm_early_st = confusion_matrix(Y_test, Y_pred_early_st,normalize=None).T
cm_early_st_norm = confusion_matrix(Y_test, Y_pred_early_st,normalize='true').T
ConfusionMatrixDisplay(confusion_matrix=cm_early_st, display_labels=ylabels).plot(ax=ax[0,0])
ConfusionMatrixDisplay(confusion_matrix=cm_early_st_norm, display_labels=ylabels).plot(ax=ax[1,0])

# Confusion matrix for MLP with hyperparameter tuning
cm_gs = confusion_matrix(Y_test,Y_pred_gs).T
cm_gs_norm = confusion_matrix(Y_test,Y_pred_gs,normalize='true').T
ConfusionMatrixDisplay(confusion_matrix=cm_gs, display_labels=ylabels).plot(ax=ax[0,1])
ConfusionMatrixDisplay(confusion_matrix=cm_gs_norm, display_labels=ylabels).plot(ax=ax[1,1])

# Set titles
ax[0,0].set_title('Trained with early stopping (raw counts)',fontsize=14,fontweight='bold')
ax[1,0].set_title('Trained with early stopping (normalised)',fontsize=14,fontweight='bold')
ax[0,1].set_title('Hyperparameter tuned (raw counts)',fontsize=14,fontweight='bold')
ax[1,1].set_title('Hyperparameter tuned (normalised)',fontsize=14,fontweight='bold')
for i in range(2):
    for j in range(2):
        ax[i,j].set_xlabel('True label',fontsize=14,fontweight='bold')
        ax[i,j].set_ylabel('Predicted label',fontsize=14,fontweight='bold')
        ax[i,j].xaxis.set_label_position('top')
        ax[i,j].xaxis.tick_top()


# %%
vmax_raw = max(cm_early_st.max(), cm_gs.max())             # for raw counts
vmax_norm = max(cm_early_st_norm.max(), cm_gs_norm.max())  # for normalised
print(vmax_raw, vmax_norm)

# %% [markdown]
# ### <span style="color:skyblue">Exercise 6:  Model accuracy</span> 
# Accuracy is defined as the true positives over the total number of cases.<br>
# `A` Manually compute the prediction accuracy of the model with early stopping and the model with hyperparameter tuning<br>
# `B` For which class (Train/SM/Car) does the hyperparameter tuning improves the prediction accuracy most?<br>

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# ANSWERS
correct_predictions_early = cm_early_st[0, 0] + cm_early_st[1, 1] + cm_early_st[2, 2]
total_predictions_early = cm_early_st.sum()
acc_from_cm_early = correct_predictions_early / total_predictions_early

correct_predictions = cm_gs[0, 0] + cm_gs[1, 1] + cm_gs[2, 2]
total_predictions = cm_gs.sum()
acc_from_cm = correct_predictions / total_predictions

Accuracy = { 
    'early_stopping': acc_from_cm_early,
    'with_hypertuning': acc_from_cm
    }

Accuracy

# %%
# B Delta per class 
# TRAIN: 0.37 --> 0.53 = 0.16
# SM:    0.86 --> 0.84 = -0.02
# CAR:   0.47 --> 0.59 = 0.12
# Prediction accuracy improves most for class TRAIN

total_predictions = (cm_gs[0, 0] +cm_gs[1, 0]+cm_gs[2, 0])
acc_train =(cm_gs[0, 0]-cm_early_st[0, 0]) / total_predictions
total_predictions_sm =cm_gs[0, 1] +cm_gs[1, 1]+cm_gs[2, 1]
acc_sm = (cm_gs[1, 1]-cm_early_st[1, 1]) / total_predictions_sm

total_predictions_car = (cm_gs[0, 2] +cm_gs[1, 2]+cm_gs[2, 2])
acc_car = (cm_gs[2, 2]-cm_early_st[2, 2]) / total_predictions_car

print(f"{acc_train},{acc_sm}, {acc_car}")


# %%
#Hyperparameter tuning improves prediction accuracy the most for class train

# %% [markdown]
# **ii) Precision and Recall**<br>
# Looking at the confusion matrices, the improvements in prediction accuracy due to the hyperparameter tuning may not seem very impressive. However, one should keep in mind that 0/1 predictions are sensitive to class imbalances, which are present in these data. Moreover, accuracy can be a misleading metric for imbalanced data sets. A naive model that would simply always predict "SM" will already do quite good.
# 
# To assess the model performance in more depth, we thus must look at the predictions at the level of the classes.<br> 
# Next, we compute Precision and Recall.<br>
# * **Precision** Tells you what fraction of predictions for a given class are actually of that class.<br>
# * **Recall** Tells what fraction of all observations belonging to a given class are correctly predicted as such by the model. Recall is also known as True Positive Rate (TPR), Sensitivity, Probability of Detection. <br>

# %%
# To calculate the precision and recal score we conveniently use sk-learn's 'classification_report' functionality
print('Classification report for plain vanilla MLP with early stopping\n',classification_report(Y_test,Y_pred_early_st, target_names= ylabels))
print('\nClassification report for plain vanilla MLP with hyperparameters tuned\n',classification_report(Y_test,Y_pred_gs, target_names= ylabels))

# %% [markdown]
# **iii) Matthew's correlation coefficient**<br>
# Another commonly used metric to evaluate the prediction performance while accounting for imbalances in the data set is  Matthew's correlation coefficient. Matthew's Correlation Coefficient (MCC) is generally regarded as being one of the best measures to describe the confusion matrix of true and false positives and negatives by a **single number**, even if the classes are of very different sizes. The MCC is in essence a correlation coefficient value between -1 and +1. A coefficient of +1 represents a perfect prediction, 0 an average random prediction and -1 an inverse prediction.

# %%
# Taking into account the imbalances of the data
print(f'Matthews correlation coefficient for plain Vanilla MLP with early stopping:\t {matthews_corrcoef(Y_test, Y_pred_early_st):4.3f}')
print(f'Matthews correlation coefficient for plain Vanilla MLP with hypertuning:\t {matthews_corrcoef(Y_test, Y_pred_gs):4.3f}')

# %% [markdown]
# ### <span style="color:skyblue">Exercise 7:  Model precision, recall, and Matthew's correlation coefficent</span> 
# `A` Compare and interpret the results from the classifications reports between the early stopping and hypertuned model.<br>
# `B` Compare and interpret the results from Matthew's correlation coefficient between the early stopping and hypertuned model.

# %% [markdown]
# A The results from the classification report for the MLP with early stopping we can be interpreted as follows:`<br>
# * The Precision is lowest for class Train and Car. This means that relative many predictions for Train and Car by the model are wrong.`<br>
# * Also the Recall is comparatively low for Train and Car. This means that the model relatively often fails to predict Car and Train cases as such.`
# * Comparing the two classifications reports, we can conclude that the MLP with the tuned hyperparameters does considerably better in terms of overall accuracy, but more importantly in terms of the precision and recall Car and Train.`
# 
# B Matthew's coefficient support the notion that the MLP with the tuned hyperparameters performs considerably better than the MLP with early stopping.`


