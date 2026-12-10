# %% [markdown]
# # TPM034A Machine Learning for socio-technical systems
# ## `Lab session 05: Explainable AI of a classification model for appliance usage prediction`
# 
# **Delft University of Technology**<br>
# **Q2 2026**<br>
# **Instructor:** Giacomo Marangoni <br>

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
#!mv "/content/TPM034A_2026/Lab_sessions/lab_session_05/data" /content/data

# %% [markdown]
# ### `Application: Explainable AI of a classification model for appliance usage prediction` <br>
# In Lab 04 we learned **how explanations work**: intrinsic vs post-hoc, and **global** explanations of what a model learned overall. In this lab we add **local** explanations of single predictions, and ask the harder question: **when can explanations be trusted and used?**
# 
# We predict whether a household will use the **television** at a given hour of the next 24 hours, with a Random Forest classifier (black box) and an Explainable Boosting Machine classifier (glass box). Then we:
# 
# 1. check whether the models are **worth explaining** at all (baselines, accuracy);
# 2. compare **three explanations of the same prediction** (EBM, LIME, SHAP) and find out why they disagree;
# 3. test whether explanations are **reproducible**;
# 4. use XAI to **audit** a model that learned the wrong thing;
# 5. look for **counterfactuals**: the smallest input changes that would reverse a prediction, and whether they are actionable;
# 6. reflect on **who needs which explanation**, and on when a black box is worth it.
# 
# **Learning objectives**. After completing the following exercises you will be able to: <br>
# 1. Evaluate a classifier against baselines, with accuracy, before explaining it<br>
# 2. Produce local explanations (EBM contributions, LIME, SHAP waterfall), contrast them with global ones, and diagnose why methods disagree<br>
# 3. Measure the stability of an explanation<br>
# 4. Use XAI to detect data leakage, find counterfactuals and judge their actionability<br>
# 5. Reflect on who needs which explanation, on when a black box with post-hoc explanations is worth it, and on the practical and ethical implications of predicting household behavior<br>
# 
# **Data for this lab**<br>
# 1. `data/devices.pkl`: A pickle file with a pandas.DataFrame of Wh hourly energy consumption by appliance within a household of the REFIT dataset, over a period of about two years.
# 2. `data/weather.pkl`: A pickle file with a pandas.DataFrame of hourly weather observed at East Midlands Airport, about 11 km from the household (source: [Meteostat](https://meteostat.net), station EGNX0, licence CC BY-NC 4.0): `temp` is air temperature (°C), `dwpt` is dew point (°C, related to moisture), `rhum` is relative humidity (%), `wdir` is wind direction (degrees), `wspd` is wind speed (km/h).
# 3. `data/price.pkl`: A pickle file with a pandas.Series with electricity day-ahead prices in GBP/MWh.

# %% [markdown]
# #### `Organisation`
# This lab session comprises **`7`** parts:
# 1. **Preparing the data**<br>
#     1.1. Loading and cleaning the data<br>
#     1.2. Building the features (given)<br>
#     1.3. Splitting the data in time<br>
# 2. **Is the model worth explaining?**
# 3. **Three explanations for the same prediction**
# 4. **Can we reproduce an explanation?**
# 5. **Can XAI detect a model that learned the wrong thing?**
# 6. **Which input changes could reverse a prediction?**
# 7. **Reflection**
# 
# and comprises **`8`** `exercises`.

# %%
# Import required Python packages and modules
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

# Import selected functions and classes from Python packages
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from interpret import show, set_visualize_provider
from interpret.glassbox import ExplainableBoostingClassifier
from interpret.provider import InlineProvider

# Render InterpretML's interactive dashboards inline in the notebook (JupyterLab, VS Code, Colab)
set_visualize_provider(InlineProvider())

# %% [markdown]
# ### **1. Preparing the data**
# To prepare the data set, we will:<br>
# - 1.1 **Load** and **clean** the appliance, weather and price data (given)<br>
# - 1.2 **Build** the features to predict television usage (given)<br>
# - 1.3 **Split** the data in time into a train and a test period (given)<br>

# %% [markdown]
# #### 1.1. Loading and cleaning the data
# 
# The data loading and cleaning steps are given.

# %%
devices = pd.read_pickle('data/devices.pkl')
weather = pd.read_pickle('data/weather.pkl')
price = pd.read_pickle('data/price.pkl')

devices_list = ['Toaster', 'Fridge-Freezer', 'Freezer',
       'Tumble Dryer', 'Dishwasher', 'Washing Machine', 'Television',
       'Microwave', 'Kettle']
devices['Load'] = devices[devices_list].sum(axis=1)  # total household load

df = devices.join([weather, price])
df = df.dropna()  # drops two long gaps in the data: 2014-01-24 to 2014-03-06 and 2015-03-31 to 2015-05-19
df.head()

# %% [markdown]
# A quick look at the data: for each appliance, the fraction of days on which it is used (consumption > 1 Wh) at each hour, over one year. Which appliances follow a daily routine? We will model the **Television**.

# %%
usage = (df.loc['2014-03-10':'2015-03-09', devices_list] > 1).astype(int)
usage.groupby(usage.index.hour).mean().plot(figsize=(8, 4), xlabel='hour', ylabel='fraction of days in use')

# %% [markdown]
# #### 1.2. Building the features
# 
# We build a DataFrame `df3` with one row per hour and the following columns:
# - `Usage` (target): 1 if the television consumed > 1 Wh in that hour, 0 otherwise
# - `hour` (int), `weekday` (int)
# - the weather variables and `price`
# - `Usage 24h before`: 1 if the television was used at the same hour the day before
# - `Activity 24h before`: 1 if any appliance was used at the same hour the day before
# - `Usage yesterday`: 1 if the television was used at least 1 hour during the whole day before (usage grouped by date, maximum, shifted by one day, then forward-filled to every hour)
# 
# We predict the **next 24 hours**, so every feature must be known 24 hours in advance: this is why the usage features are lagged by 24 hours. The appliance columns and the household `Load` are dropped. We come back to this in Part 5.

# %%
appliance = 'Television'
df3 = df.join(
    (df[appliance] > 1).groupby(df.index.date).max().shift()
    .reindex(df.index, method='ffill').rename('Usage yesterday')
).dropna()
df3['Usage yesterday'] = df3['Usage yesterday'].astype(int)
df3['hour'] = df3.index.hour.astype(int)
df3['weekday'] = df3.index.weekday.astype(int)
df3['Usage'] = (df3[appliance] > 1).astype(int)
df3['Activity 24h before'] = (df3[devices_list].max(axis=1) > 1).shift(24)
df3['Usage 24h before'] = df3['Usage'].shift(24)
df3 = df3.drop(['Load'] + devices_list, axis=1).dropna()
df3['Activity 24h before'] = df3['Activity 24h before'].astype(int)
df3['Usage 24h before'] = df3['Usage 24h before'].astype(int)
df3.head(28)

# %% [markdown]
# #### 1.3. Splitting the data in time
# 
# We split the data in time: one year for training, the following months for testing, and one **focus day** for plots and local explanations.

# %%
tgt = 'Usage'
train_period = slice('2014-03-10', '2015-03-09')
test_period = slice('2015-03-10', '2015-06-02')
focus_day = '2015-03-10'

X_train = df3.loc[train_period, df3.columns != tgt]
y_train = df3.loc[train_period, tgt]
X_test = df3.loc[test_period, df3.columns != tgt]
y_test = df3.loc[test_period, tgt]
print(X_train.shape, X_test.shape)

# %% [markdown]
# ### **2. Is the model worth explaining?**
# 
# Explaining a model only makes sense once we know it predicts adequately. A beautiful explanation of a useless model is still useless.

# %% [markdown]
# #### <span style="color:skyblue">Exercise 1: Baselines and predictive performance</span>
# `A` Class balance and a naive baseline.
# - What fraction of hours have the TV on, in the train and in the test set? What accuracy would "always off" reach?
# - What accuracy does the "persistence" baseline reach, which predicts that the TV is on if it was on 24 hours before (`Usage 24h before`)?
# 
# `B` Train a Random Forest and an EBM classifier, and compare their predictive performance.
# - Use `RandomForestClassifier(random_state=0)` and `ExplainableBoostingClassifier(interactions=0, random_state=42)` (from `interpret.glassbox`).
# - Compute their accuracy on the test set.
# - Is either model clearly better than the other, and than persistence? Are they worth explaining?

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# A
# 43-47% of hours with the TV on: fairly balanced, so "always off" reaches ~53% accuracy.
# Persistence reaches ~72%: a strong, free baseline.
print(y_train.mean(), y_test.mean())
accuracy_score(y_test, X_test['Usage 24h before'])

# %%
# B
# Both reach ~75-76% accuracy: practically tied, so the glass box costs nothing here. Only 3-4 points above persistence:
# much of the signal is "the household has habits". Worth explaining, since both beat the baselines. But expect the
# explanations to mostly show habits (hour, usage the day before), and treat the small contributions of weather and
# price with caution.
model_rf = RandomForestClassifier(random_state=0).fit(X_train, y_train)
model_ebm = ExplainableBoostingClassifier(interactions=0, random_state=42).fit(X_train, y_train)
print(accuracy_score(y_test, model_rf.predict(X_test)), accuracy_score(y_test, model_ebm.predict(X_test)))

# %% [markdown]
# ### **3. Three explanations for the same prediction**
# 
# A **global** explanation describes what the model learned overall; a **local** explanation says why it made one particular prediction. We now explain the 14:00 and 20:00 predictions of the focus day (`X_local`) in three ways:
# - the **EBM**'s own contributions (glass box: exact, explains the EBM);
# - **LIME** applied to the RF (post hoc: a local linear approximation of the RF);
# - **SHAP** applied to the RF (post hoc: Shapley-value attribution relative to a background dataset).
# 
# The next cell also defines `predict_fn`, the RF probability that LIME and SHAP query, and a helper `top3(scores, names)` that returns the 3 features with the largest absolute scores.

# %%
hours = pd.to_datetime([f'{focus_day} 14:00', f'{focus_day} 20:00'])
X_local = X_test.loc[hours]
y_local = y_test.loc[hours]

def predict_fn(X):
    """RF probability of TV on (class 1), as a function of the inputs: what LIME and SHAP query."""
    return model_rf.predict_proba(pd.DataFrame(X, columns=X_train.columns))[:, 1]

def top3(scores, names):
    """Names of the 3 features with the largest absolute scores, to compare explanations."""
    return list(pd.Series(scores, index=names).abs().sort_values(ascending=False).index[:3])

X_local

# %% [markdown]
# #### <span style="color:skyblue">Exercise 2: Explaining the EBM</span>
# Note: for a classifier, EBM contributions are on the **log-odds** scale, not in probability points. A contribution of +1 multiplies the odds by e ≈ 2.7.<br>
# 
# `A` What has the EBM learned overall? Use `show(model_ebm.explain_global())`. Which terms matter most, and what does the shape of `hour` look like?<br>
# 
# `B` Explain the 14:00 and 20:00 predictions with the EBM: `show(model_ebm.explain_local(X_local, y_local))`. What are the main positive and negative contributions at each hour? Does any term matter much more, or much less, for these predictions than on average (compare with `A`)?

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# A
# hour dominates: low at night, rising during the day, peak in the evening (~17-21h), sharp drop after 22h.
# Then Usage 24h before, Usage yesterday and rhum (relative humidity).
show(model_ebm.explain_global())

# %%
# B
# 14:00: hour (+1.0) pushes up; rhum (-0.87) and Usage 24h before = 0 (-0.26) push down: p = 0.39.
# 20:00: hour (+1.8) dominates, then Usage 24h before = 1 (+0.35) and rhum (-0.31): p = 0.78.
# Local != global: rhum is only 4th globally (mean |contribution| 0.20) but is -0.87 at 14:00, more than 4x its average.
# (rhum is suspicious: 46% at 14:00 is drier than ~99% of training hours, and humidity follows the daily cycle.)
show(model_ebm.explain_local(X_local, y_local))

# %% [markdown]
# #### <span style="color:skyblue">Exercise 3: Explaining the RF with LIME</span>
# The `lime` package implements the recipe from the lecture. The cell below defines a simplified version, `mini_lime(predict_fn, x, X_train, n_samples=5000, kernel_width=None, seed=0)`, so you can see exactly what it does:
# 1. **perturbs** the observation `x`: `n_samples` points around it, with Gaussian noise scaled by each feature's standard deviation;
# 2. **asks the black box** for the predictions `predict_fn(Z)` of the perturbed points;
# 3. **weights** each point by its proximity to `x`: the closer to `x` (standardized distance), the larger its weight (exponential kernel of width `kernel_width`);
# 4. **fits a weighted linear model** (`Ridge`) of the predictions on the standardized features;
# 5. returns its coefficients as a `pd.Series`: the change in predicted probability for a +1 std change of each feature, *locally*. `coefs.attrs['fidelity']` stores the weighted $R^2$ of the surrogate: its local **fidelity**.
# 
# Apply `mini_lime` to the RF (`predict_fn` above) at 14:00 and 20:00. Which features have the largest coefficients?

# %%
def mini_lime(predict_fn, x, X_train, n_samples=5000, kernel_width=None, seed=0):
    """Local linear surrogate of predict_fn around observation x (a pd.Series)."""
    rng = np.random.default_rng(seed)
    scale = X_train.std().values
    # 1. perturb around x, with noise scaled to each feature's spread
    Z = x.values + rng.normal(size=(n_samples, len(x))) * scale
    # 2. ask the black box
    y_Z = predict_fn(pd.DataFrame(Z, columns=X_train.columns))
    # 3. weight by proximity to x (standardized distance, exponential kernel)
    Z_std = (Z - x.values) / scale
    if kernel_width is None:
        kernel_width = 0.75 * np.sqrt(len(x))
    weights = np.exp(-(Z_std ** 2).sum(axis=1) / kernel_width ** 2)
    # 4. fit a weighted linear model on standardized features, so coefficients are comparable
    surrogate = Ridge(alpha=1.0).fit(Z_std, y_Z, sample_weight=weights)
    # 5. coefficients = local explanation; R^2 = local fidelity of the surrogate
    coefs = pd.Series(surrogate.coef_, index=X_train.columns)
    coefs.attrs['fidelity'] = surrogate.score(Z_std, y_Z, sample_weight=weights)
    return coefs

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# 14:00: hour (+0.05), then price and Usage 24h before. 20:00: Usage 24h before (+0.03) and hour, now *negative* (Exercise 4).
lime_14 = mini_lime(predict_fn, X_local.iloc[0], X_train)
lime_20 = mini_lime(predict_fn, X_local.iloc[1], X_train)
pd.DataFrame({'14:00': lime_14, '20:00': lime_20})

# %% [markdown]
# #### <span style="color:skyblue">Exercise 4: Explaining with SHAP</span>
# Explain the same two predictions with Kernel SHAP, and compare the three explanations.
# - Use `shap.KernelExplainer(predict_fn, background)`, with a background of 100 training observations (`shap.sample(X_train, 100, random_state=0)`), and plot the 20:00 explanation with `shap.plots.waterfall`. Kernel SHAP is *model-agnostic*: like LIME, it only queries `predict_fn`.
# - Check that the base value plus the SHAP values gives the RF probability (`.base_values`, `.values`, `predict_fn(X_local)`).
# - Build a table with the top-3 features (use `top3`) of each method at 20:00: EBM contributions (`model_ebm.eval_terms(X_local)`), mini-LIME coefficients, Kernel SHAP values (`.values`).
# - Where do they disagree? Is it due to the **model** (EBM vs RF) or to the **method** (LIME vs SHAP)? Why does LIME give `hour` a *negative* coefficient at 20:00 while SHAP gives it the largest positive value?

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
background = shap.sample(X_train, 100, random_state=0)
explainer_kernel = shap.KernelExplainer(predict_fn, background)
shap_values_kernel = explainer_kernel(X_local)
shap.plots.waterfall(shap_values_kernel[1])
shap_values_kernel.base_values + shap_values_kernel.values.sum(axis=1), predict_fn(X_local)  # 0.44, 0.80 both

# %%
# - EBM and Kernel SHAP rank hour first; mini-LIME gives it a *negative* coefficient. LIME and SHAP explain the same RF,
#   so this is a method difference: SHAP measures how much hour = 20 moves the prediction away from the average
#   (20:00 is the peak: a lot); LIME measures the local slope around 20:00 (usage drops sharply after 22h: negative).
# - Differences between the EBM and the RF columns can also come from the models (and the scales: log-odds vs probability).
pd.DataFrame({
    'EBM': top3(model_ebm.eval_terms(X_local)[1], model_ebm.term_names_),
    'mini-LIME': top3(lime_20, X_train.columns),
    'Kernel SHAP': top3(shap_values_kernel.values[1], X_train.columns),
})

# %% [markdown]
# **Note: SHAP values of a classifier.** Above, SHAP explains `predict_fn`, which already returns the probability of one class (TV on), so you get one SHAP value per feature. If you instead give `shap.Explainer` the classifier itself (e.g. `shap.Explainer(model_rf, background)`), it explains the predicted probability of every class at once and returns one set of SHAP values per class, in the order of `model_rf.classes_` (here `[0, 1]`). Index the last dimension to keep the class you want, e.g. `shap_values[:, :, 1]` for class 1 (TV on), and plot as usual (`shap.plots.waterfall`, `shap.plots.beeswarm`, ...). With more than two classes, use the position of the class in `classes_`: the same column you would take from `predict_proba`.

# %% [markdown]
# **Note: Tree SHAP.** Kernel SHAP works with any model, but it is slow and approximate. For tree models (decision trees, random forests, gradient boosting), `shap.Explainer(model_rf, background)` picks **Tree SHAP**, which exploits the tree structure: with the same background it gives the same (interventional) SHAP values as Kernel SHAP, computed exactly and much faster. Without a background, `shap.Explainer(model_rf)` computes *path-dependent* Tree SHAP, which gives different values (Lab 04, Exercise 7D). Because it is given the model rather than `predict_fn`, Tree SHAP returns one set of SHAP values per class (see the previous note).

# %% [markdown]
# ### **4. Can we reproduce an explanation?**

# %% [markdown]
# #### <span style="color:skyblue">Exercise 5: Stability of explanations</span>
# `A` Stability of LIME. Run `mini_lime` for the 20:00 prediction with 5 different seeds and print the top-3 features of each run. Optional: repeat with a narrower kernel (`kernel_width=1.0`).<br>
# 
# `B` Stability of Kernel SHAP. Recompute the Kernel SHAP explanation of the 20:00 prediction with 4 different backgrounds: 20 and 100 observations, each with `random_state` 0 and 1, and print the top-3 features. The prediction stayed identical, but did its explanation? How much confidence should we place in an explanation, and what would you report alongside it?<br>

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# A
# hour and Usage 24h before are always in the top 3, but the third feature changes with the seed (weekday or price).
# (With kernel_width=1.0 the fit is noisier: only hour stays in the top 3 in every run.)
for seed in range(5):
    print(top3(mini_lime(predict_fn, X_local.iloc[1], X_train, seed=seed), X_train.columns))

# %%
# B
# hour and Usage 24h before stay on top, but the third feature changes with the background: SHAP values are defined
# *relative to the background*. Trust the robust part (top-2), not the exact numbers; report the method, the
# background and the variability over repeated runs, as for any estimate.
for n, seed in [(20, 0), (20, 1), (100, 0), (100, 1)]:
    sv = shap.KernelExplainer(predict_fn, shap.sample(X_train, n, random_state=seed))(X_local.iloc[[1]])
    print(n, seed, top3(sv.values[0], X_train.columns))

# %% [markdown]
# ### **5. Can XAI detect a model that learned the wrong thing?**

# %% [markdown]
# #### <span style="color:skyblue">Exercise 6: A simple improvement?</span>
# A colleague suggests a "simple improvement": add the total household load at the same hour (`df['Load']`) as a feature.<br>
# 
# `A` First, look at the features we already use. We predict the **next 24 hours**: for each feature in `X_train`, when would its value be known in practice?<br>
# 
# `B` Add the colleague's feature to `X_train` and `X_test` (call it `Household load`), retrain the EBM, and compare its test accuracy with the EBM of Exercise 1B. Inspect the global explanation of the new model. What does it rely on? Would you adopt the new model?<br>
# 
# `C` Ask the question of `A` about `Household load`. What does `Load` contain? Is the improvement real? Did XAI make the model trustworthy, or did it help discover why it is untrustworthy?<br>

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# A
# - hour, weekday, price (day-ahead): known in advance. Usage/Activity 24h before: lagged, known.
# - Usage yesterday: known for a forecast made at midnight; with a rolling forecast (e.g. at 08:00) part of
#   "yesterday" is still in the future: a subtle leak.
# - weather: here *observations*; in practice only a forecast is known, so the test scores are somewhat optimistic.

# %%
# B
X_train_leak = X_train.join(df['Load'].rename('Household load'))
X_test_leak = X_test.join(df['Load'].rename('Household load'))
model_ebm_leak = ExplainableBoostingClassifier(interactions=0, random_state=42).fit(X_train_leak, y_train)
print(accuracy_score(y_test, model_ebm.predict(X_test)), accuracy_score(y_test, model_ebm_leak.predict(X_test_leak)))
show(model_ebm_leak.explain_global())

# %%
# B, C
# Accuracy jumps from ~0.76 to ~0.87 and Household load becomes by far the most important term. It is leakage: Load is
# the sum of all appliances *including the TV* at the same hour, unknown 24 hours in advance. The metrics cannot catch
# it (the leak is in the test set too); the explanation can, if we ask whether it makes sense. XAI did not make the
# model trustworthy, it helped discover why it is not (as with the 0 degC artefact in Lab 04).

# %% [markdown]
# ### **6. Which input changes could reverse a prediction?**
# 
# A **counterfactual** explanation answers the question: what is the smallest change to the input that would have **reversed** the prediction? For example: "the loan would have been approved if the applicant's income had been €5,000 higher".<br>
# The helper `counterfactual(model, x, feature, grid)` in the next cell changes one feature of one observation `x` (a one-row DataFrame) to each value of `grid`, keeping the other features fixed. It returns the value closest to the current one that moves the predicted probability to the other side of 0.5, together with the new probability, or `None` if no value in `grid` reverses the prediction.

# %%
def counterfactual(model, x, feature, grid):
    """Value of `grid` closest to x[feature] that moves the predicted probability of the one-row DataFrame `x`
    to the other side of 0.5, with that probability; None if no value in `grid` does."""
    Z = pd.concat([x] * len(grid))
    Z[feature] = grid
    p = model.predict_proba(Z)[:, 1]
    flips = (p >= 0.5) != (model.predict_proba(x)[0, 1] >= 0.5)
    if not flips.any():
        return None
    i = np.argmin(np.where(flips, np.abs(grid - x[feature].iloc[0]), np.inf))
    return grid[i].item(), p[i].round(2).item()

# %% [markdown]
# #### <span style="color:skyblue">Exercise 7: Counterfactuals</span>
# `A` Look for counterfactuals of the EBM's 20:00 prediction on the focus day (TV on, p = 0.78). With `counterfactual`, find the closest value that reverses the prediction when `price` ranges from 20 to 80 GBP/MWh, `temp` from 0 to 25 °C and `hour` from 0 to 23. Which features can reverse the prediction on their own? Repeat for 14:00 (TV off, p = 0.39).<br>
# 
# `B` Classify the features as **actionable** (and by whom?), **mutable but not actionable**, or **immutable**. Is a mathematically valid counterfactual necessarily a useful recommendation?<br>
# 
# `C` In the data, TV usage is much more frequent when prices are high (compute the usage rate by price quartile). Does the EBM's price effect show the same? To check, set the price of all test hours to a low and a high value (e.g. 32 and 50 GBP/MWh) in a copy of `X_test`, and compare the EBM's average predicted probability. Would lowering electricity prices make this household watch less TV? Hint: look at the mean price by hour.<br>

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# A
# Only the hour reverses either prediction: 20:00 -> 22:00 (p = 0.44; any hour before 12:00 would too), 14:00 -> 17:00
# (p = 0.51). Price and temperature move the probability (14:00: up to 0.49 at high prices) but never across 0.5.
for x in [X_local.iloc[[1]], X_local.iloc[[0]]]:  # 20:00, then 14:00
    print(counterfactual(model_ebm, x, 'price', np.linspace(20, 80, 13)),
          counterfactual(model_ebm, x, 'temp', np.linspace(0, 25, 11)),
          counterfactual(model_ebm, x, 'hour', np.arange(24)))

# %%
# B, C
# - Actionable: price, but by the retailer, not the resident (and only with a dynamic tariff). Mutable but not
#   actionable: weather. Immutable: hour, yesterday's behavior ("off if it were 22:00" is valid but useless).
# - Usage rises from ~0.21 to ~0.59 across price quartiles, but not in the EBM: with the price of all test hours set
#   to 32 or 50 GBP/MWh, its average predicted probability is 0.43 vs 0.41 (tiny, and slightly lower at the high
#   price). The association is confounded by the time of day: in the evening people are home, so this household
#   watches TV and national demand peaks, which pushes up the day-ahead price. Price and demand also affect each
#   other, so the raw association cannot show the effect of price on usage. Whether price could affect this household
#   at all depends on its tariff, which we don't know: with a fixed tariff it never sees the price; with a dynamic one,
#   economics predicts that lower prices raise consumption. So neither the data nor the model gives any reason to
#   expect that lower prices would make this household watch less TV.
print(y_train.groupby(pd.qcut(X_train['price'], 4)).mean())
print(model_ebm.predict_proba(X_test.assign(price=32))[:, 1].mean())  # low price
print(model_ebm.predict_proba(X_test.assign(price=50))[:, 1].mean())  # high price
X_train.groupby('hour')['price'].mean().plot.bar(ylabel='mean price')

# %% [markdown]
# **Note: editing an interpretable model** (for those interested). Because an EBM is a sum of terms, it can be edited after training, which is not possible with a Random Forest. If, as `C` suggests, the `price` term is only a proxy for the time of day, you could remove it or constrain it. InterpretML's EBMs offer methods to remove terms or features (`remove_terms`, `remove_features`), to force a term to be monotonic (`monotonize`) and to rescale terms (`scale`). Edit a copy (`copy.deepcopy(model_ebm)`, from Python's `copy` module), so the original model stays intact, and compare the performance before and after. Removing a term is not the same as retraining without the feature: the other terms keep what they absorbed alongside it. See the [`ExplainableBoostingClassifier` documentation](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html).

# %% [markdown]
# ### **7. Reflection**

# %% [markdown]
# #### <span style="color:skyblue">Exercise 8: Who needs which explanation, and at what cost?</span>
# `A` Consider four stakeholders of an XAI-informed appliance-usage model:
# 
# | Stakeholder | Possible use |
# |---|---|
# | Household resident | Understanding and reducing their own consumption |
# | Energy retailer | Designing dynamic tariffs or demand-response offers |
# | Grid operator | Forecasting and managing peak demand |
# | Landlord or insurer | Inferring occupancy and lifestyle |
# 
# Choose **two** of them. For each: what kind of explanation would they need (global/local, model/data, level of detail)? Which uses are legitimate? What could be inferred indirectly from smart-meter data, and what are the privacy implications?<br>
# 
# `B` Accuracy vs interpretability. In this lab the glass-box EBM performed as well as the black-box Random Forest (in Lab 04 it took an EBM with interactions to get close). What strategies could you use to improve the accuracy of predicting TV usage, and what would they cost in interpretability? When is it worth using a black box plus post-hoc explanations rather than an interpretable model?<br>

# %%
# CODE YOUR ANSWERS HERE (Use as many cells as you need)
# A (any two)
# - Resident: local, simple explanations of their own predictions and actionable counterfactuals; legitimate with consent.
# - Retailer: global patterns of flexibility across customers; legitimate if aggregated, risk of price discrimination.
# - Grid operator: aggregate, global explanations of peaks; rarely needs household-level detail.
# - Landlord/insurer: occupancy, routines, even health can be inferred from appliance usage: a strong privacy risk.
# The same model and explanation can be harmless or harmful depending on who uses it, and for what.

# %%
# B
# More features, tuning, more complex models (gradient boosting, neural nets) or EBM interactions may add accuracy,
# but the explanations become post hoc: approximations of the model that can disagree (Part 3) and vary between runs
# (Part 4). A black box is worth it only if both hold: (1) it is clearly more accurate than the best interpretable model
# (not here: the EBM is as accurate as the RF), and (2) the user can live with approximate explanations, e.g. a grid
# operator forecasting peaks needs good predictions more than exact reasons. When a decision about a household must be
# justified or contested (e.g. who gets a tariff offer), the explanation is more important: use an interpretable model.

# %%



