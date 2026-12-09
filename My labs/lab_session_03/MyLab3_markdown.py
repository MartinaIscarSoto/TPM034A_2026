# %% [markdown]
# # TPM034A Machine Learning for socio-technical systems 
# ## `Lab session 03: Predicting visual attractiveness with semantic segmentation`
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
#!mv "/content/TPM034A_2026/Lab_sessions/lab_session_03/data" /content/data

# %% [markdown]
# ### `Application: Predicting perceived visual neighbourhood attractiveness with semantic urban features` <br>
# 
# In this lab session, we explore how computer vision and machine learning can be combined to understand the **perceived visual attractiveness (livability) of neighbourhoods** in Rotterdam. 
# 
# Understanding what makes an urban environment visually attractive is essential for socio-technical decision-making. Municipalities need to identify which neighbourhoods require revitalization, urban planners aim to optimise the allocation of green spaces, and researchers study how street aesthetics influence residential location choice, public health, and house prices.
# 
# In this lab session, we adopt an **explainable socio-technical approach**: we use **Semantic Segmentation**, specifically, a state-of-the-art **Mask2Former (Swin-Large)** vision model (see [this paper](https://arxiv.org/abs/2112.01527)) trained on the [**ADE20K** dataset](https://doi.org/10.1007/s11263-018-1140-0) , which classifies every pixel of a street-level image into one of **150 semantic categories** (e.g. buildings, trees, sky, roads, water, cars, grass, fences, and many more).
# 
# By computing the pixel proportion (%) of each category, we transform raw images into **tangible, policy-relevant urban metrics**. However, many of the 150 ADE20K categories are not relevant for outdoor urban scenes (e.g. bed, sofa, oven). A key task in this lab is to **select the subset of categories** most appropriate for urban analysis. This is a practical exercise in feature engineering and domain-driven decision-making.
# 
# `In this lab session, we aim to develop and compare multiple ML models (Linear Regression, Random Forest, and Multilayer Perceptrons) that map semantic urban composition to visual attractiveness levels, and critically reflect on the socio-technical interpretability of our models.`

# %% [markdown]
# **Where do the true labels come from?**<br>
# 
# Since we use supervised learning, we need to have data containing the true labels. But where do the true labels for visual attractiveness come from? The true labels come from a computer vision model that is trained on data from a so-called discrete choice experiment. In this experiment, people were placed in the hypothetical situation that they had to move to a different neighbourhood and were given two options. The visual attractiveness is learned from their choices. 
#  
# See the figure below for an example of one such choice task. More information about the survey and the model can be found in [this paper](https://www.sciencedirect.com/science/article/pii/S0965856424003483).
# 
# <div>
# <center><img src="assets/survey_snapshot.png" width="500"/></center>
# </div>

# %% [markdown]
# **Why do we need another model to (re)do the mapping?**<br>
# 
# The mapping from image to visual attractiveness indeed already comes from a model. Therefore, one may wonder why do we need another model? Applying complex deep learning computer vision models directly to raw images is computationally expensive and requires dedicated GPU infrastructure. Moreover, image embeddings, interal representation of the images inside the Computer vision model are uninterpretable for city planners. 
# 
# Having a fast, interpretable proxy model based on semantic percentages allows researchers and municipalities to easily simulate interventions (e.g. *What happens to perceived attractiveness if we convert 15% of asphalt road into roadside vegetation?*). For instance, building a city-wide map about visual attractiveness like the one below for Delft requires processing over 400,000 images.
# 
# <div>
# <center><img src="assets/visual_attractiveness_Delft.png" width="500"/></center>
# </div>

# %% [markdown]
# **Data for this lab**<br>
# 
# In this lab session you will work with four datasets:
# 
# 1. `data/image_tabular/image_metadata.csv`: A table CSV file with image metadata (e.g., year, month, latitude, longitude, hexagon ID, and visual attractiveness score) of Rotterdam street view images.
# 2. `data/image_tabular/image_segmentation.csv`: A table CSV file containing the pixel proportions (%) of **150 ADE20K semantic categories** for each image, extracted using a Mask2Former (Swin-Large) model.
# 3. `data/geo/hexagons.gpkg`: A geospatial dataset of Rotterdam partitioned into spatial hexagons.
# 4. `data/images`: A folder with sample street view images from Rotterdam.
# 
# The first three tabular and geospatial files are already located in the `data` folder. The `images` sample folder can be downloaded automatically using the script below. We use a representative subset of 1,000 images (around 140 MB) for visual inspections.

# %%
## IMPORTANT: You have to be on the TUDelft network (eduroam) or under eduVPN to run this script
download_full_dataset = False

from assets import image_downloader as imd
imd.download_images(download_full_dataset)

# %% [markdown]
# **Learning objectives**. After completing the following exercises you will be able to: <br>
# 1. Work with **semantic segmentation** data and understand how pixel-level classifications translate into urban morphology metrics.
# 2. Apply **feature engineering** by selecting relevant urban classes from a large-scale (150-class) semantic vocabulary.
# 3. Formulate and verify domain hypotheses connecting urban physical features (e.g., tree canopy, building density, water bodies) to perceived attractiveness.
# 4. Train, tune, and evaluate multiple ML models, including `Multiple Linear Regression`, `Random Forest`, and `Multi-Layer Perceptron (MLP)`.
# 5. Contrast the interpretability of linear models and tree-based feature importances against black-box representations.
# 6. Critically reflect on the socio-technical limitations of visual-only predictive models for public policy and municipal planning.

# %% [markdown]
# #### `Organisation`
# This lab session comprises **`3`** parts:
# 
# 1. **Loading and exploring the urban data**<br>
#     1.1. Reading the metadata and geospatial data<br>
#     1.2. Exploring the image metadata and target distribution<br>
#     1.3. Exploring the geospatial distribution of attractiveness<br>
#     1.4. Visual inspection of images and attractiveness levels<br>
# 
# 2. **Semantic Segmentation: From Pixels to Urban Features**<br>
#     2.1. Understanding the ADE20K segmentation model (150 classes)<br>
#     2.2. Feature engineering: selecting relevant urban classes<br>
#     2.3. Exploring distributions and correlations of the selected features<br>
# 
# 3. **Training multiple models: Regression model, Random forest and Multilayer perceptron (MLP)**<br>
#     3.1. Preparing the dataset (standardisation and train/test split)<br>
#     3.2. Linear multiple regression model (baseline & coefficients)<br>
#     3.3. Random Forest (hyperparameter tuning & feature importances)<br>
#     3.4. Multilayer Perceptron (MLP) & GridSearch optimization<br>
#     3.5. Model comparison, prediction behavior, and socio-technical reflections<br>

# %%
# Basic libraries
import numpy as np
import pandas as pd
import geopandas as gpd
import warnings

# Suppress deprecation and unpickling version warnings for a clean educational notebook
warnings.filterwarnings('ignore', category=FutureWarning)
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings('ignore', category=InconsistentVersionWarning)
except ImportError:
    pass

# ML tools
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, make_scorer

# Models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

# Visualization libraries
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator
from branca.element import Figure

# Other libraries
from pathlib import Path
from shapely.geometry import Point
from PIL import Image
import pickle

# %% [markdown]
# #### **1. Loading and exploring the data**
# ##### 1.1. Reading the metadata and geospatial data
# 
# Before constructing predictive models, we explore our datasets. First, we load the image metadata (*data/image_tabular/image_metadata.csv*) which contains geographic and temporal information along with the target attractiveness scores, and the geospatial dataset (*data/geo/hexagons.gpkg*) which defines the spatial analysis units in Rotterdam.

# %%
# Data folder path
data = Path('data')

# Read datasets
img_metadata = pd.read_csv(data/'image_tabular'/'image_metadata.csv')
hexagons = gpd.read_file(data/'geo'/'hexagons.gpkg')

# %%
# Verify geographic coordinate system / projection
print(f"Hexagons CRS: {hexagons.crs}")

# %% [markdown]
# ##### 1.2. Exploring the image metadata
# 
# The `img_metadata` DataFrame contains metadata for street view images in Rotterdam. Let's inspect the first rows:

# %%
img_metadata.head(5)

# %% [markdown]
# The dataset contains:
# * `img_id`: Unique identifier of the image.
# * `img_path`: File name of the image.
# * `year` & `month`: Date when the street-level photograph was captured.
# * `lat` & `lng`: Geographic coordinates (WGS84).
# * `hex_id`: Spatial hexagon unit where the image is situated.
# * `attractiveness`: Visual attractiveness score estimated from the discrete choice experiment.
# * `in_folder`: Binary flag indicating whether the image is included in the 1,000-image sample folder.
# 
# Let's look at the summary statistics of `img_metadata`:

# %%
img_metadata.describe()

# %%
# Histogram of the attractiveness at image level
fig, ax = plt.subplots(figsize=(7, 3.5))
sns.histplot(img_metadata['attractiveness'], kde=True, ax=ax, color='steelblue')
ax.set_title('Distribution of Perceived Visual Attractiveness')
ax.set_xlabel('Attractiveness Score')
ax.set_ylabel('Count')
plt.show()

# %% [markdown]
# Notice that the visual attractiveness score is roughly bell-shaped, centered near 0 with standard deviation around 1. Most scores range between -3 and +3.
# 
# ##### 1.3. Exploring the geospatial distribution of attractiveness
# 
# To understand spatial patterns across Rotterdam, we can aggregate image scores to the hexagon level. We define a helper function to convert tabular coordinates to the Dutch spatial reference system (Amersfoort / RD New, EPSG:28992):

# %%
def dataframe_to_geodataframe_nl(original_dataframe, latitud_column_name, longitude_column_name):
    '''
    Converts a DataFrame into a GeoDataFrame using latitude and longitude columns (EPSG:4326),
    and transforms the CRS to EPSG:28992 (Rijksdriehoekstelsel, the projection used in the Netherlands).
    '''
    original_dataframe['geometry'] = original_dataframe.apply(
        lambda x: Point(x[longitude_column_name], x[latitud_column_name]), axis=1
    )
    geodataframe = gpd.GeoDataFrame(original_dataframe, geometry='geometry', crs=4326)
    return geodataframe.to_crs(28992)

# %% [markdown]
# ### <span style="color:skyblue">Exercise 1: Explore the geospatial distribution of attractiveness</span> 
# `A` Compute the average attractiveness *per hexagon* (`hex_id`) using `.groupby()`.<br>
# `B` Merge these average attractiveness scores with the `hexagons` GeoDataFrame on the column `hex_id`.<br>
# `C` Visualise the average attractiveness of each neighbourhood using the `.explore()` method of GeoPandas.<br>
# `D` Do you observe distinct spatial patterns in Rotterdam? (Hint: compare green suburban areas, parks, waterways, city center, and industrial/harbor zones).

# %%
# ADD HERE YOUR ANSWER TO EXERCISE 1

# A) Average attractiveness per hexagon
hex_attr = (
    img_metadata
    .groupby('hex_id', as_index=False)['attractiveness']
    .mean()
    .rename(columns={'attractiveness': 'mean_attractiveness'}) #cambe omitted
)
# B) Merge with hexagon geometries
hex_map = hexagons.merge(hex_attr, on='hex_id', how='left')
# hexagons_attrac = pd.merge(hexagons, hex_avg_attrac, on='hex_id', how='left')

print(f"Hexagons total: {len(hexagons)} | with images: {hex_map['mean_attractiveness'].notna().sum()}")

# C) Interactive map
hex_map.explore(
    column='mean_attractiveness',
    cmap='RdYlGn',          # red = low, green = high
    legend=True,
    tooltip=['hex_id', 'mean_attractiveness'],
    tiles='CartoDB positron',
    # style_kwds={'weight': 0.3, 'fillOpacity': 0.75}
)

# %%
# D. Reflection:
# Visual attractiveness exhibits marked spatial clustering across Rotterdam:
# - High attractiveness scores cluster around historic canals, green residential districts (e.g. Kralingen), and urban parks.
# - Low attractiveness scores are prominent in heavy industrial areas, highway corridors, port logistics zones.

# %% [markdown]
# ##### 1.4. Visual inspection of images and attractiveness
# 
# Let's inspect sample images to understand visually what high and low attractiveness scores correspond to.

# %%
# Visual inspection of sample images
visual_images = img_metadata.loc[img_metadata['in_folder'] == 1].copy()

# Sample and display one image
rnd_img = visual_images.sample(1, random_state=42).iloc[0]
img_file_path = data/'images'/rnd_img['img_path']

if img_file_path.exists():
    fig, ax = plt.subplots(figsize=(6, 3.5))
    im = Image.open(img_file_path)
    ax.imshow(im)
    ax.set_title(f"Image: {rnd_img['img_path']} | Attractiveness: {rnd_img['attractiveness']:.2f}")
    ax.axis('off')
    plt.show()
else:
    print(f"Sample image {rnd_img['img_path']} not found locally. Run image downloader above.")

# %% [markdown]
# We can also inspect the extreme ends of the distribution: what do the **least attractive** vs. the **most attractive** street scenes in Rotterdam look like?

# %%
# Display top 3 and bottom 3 attractive images
lowest_attr = visual_images.sort_values(by='attractiveness', ascending=True).head(3)
highest_attr = visual_images.sort_values(by='attractiveness', ascending=False).head(3)

fig, axes = plt.subplots(2, 3, figsize=(15, 6))

for i, (_, row) in enumerate(lowest_attr.iterrows()):
    p = data/'images'/row['img_path']
    if p.exists():
        axes[0, i].imshow(Image.open(p))
    axes[0, i].set_title(f"Low: {row['attractiveness']:.2f}")
    axes[0, i].axis('off')

for i, (_, row) in enumerate(highest_attr.iterrows()):
    p = data/'images'/row['img_path']
    if p.exists():
        axes[1, i].imshow(Image.open(p))
    axes[1, i].set_title(f"High: {row['attractiveness']:.2f}")
    axes[1, i].axis('off')

axes[0, 0].set_ylabel("Lowest Attractiveness", fontsize=12, labelpad=20)
axes[1, 0].set_ylabel("Highest Attractiveness", fontsize=12, labelpad=20)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Visual observation:**
# Notice the striking physical differences between the top and bottom rows:
# * **High attractiveness:** Characterized by mature trees, lush greenery, open skies, pedestrian walkways, and well-maintained architecture.
# * **Low attractiveness:** Dominated by roads, concrete barrier walls, brick infrastructure.
# 
# This visual intuition provides the exact motivation for **Semantic Segmentation**!

# %% [markdown]
# #### **2. Semantic Segmentation: From Pixels to Urban Features**
# ##### 2.1. Understanding the segmentation model
# 
# Until now, we have visually inspected the images. But how do we quantitatively feed street images into machine learning models?
# 
# Instead of relying on abstract latent vectors (such as CNN feature embeddings where individual dimensions lack human meaning), we use **Semantic Segmentation**. Semantic segmentation is a computer vision task where a neural network assigns a categorical class label to **every single pixel** in an image.
# 
# In this lab, the images have been pre-processed using **Mask2Former (Swin-Large)**, a state-of-the-art architecture trained on the **ADE20K** dataset. ADE20K is a large-scale scene understanding benchmark that covers **150 semantic categories** — from common urban elements (buildings, trees, roads, sky) to indoor objects (beds, sofas, ovens) and rare classes (arcade machines, pool tables).
# 
# For each image, the surface share of each category is calculated as:
# $$\text{Class Percentage (\%)} = \frac{\text{Number of pixels belonging to class } c}{\text{Total pixels in image}} \times 100$$
# 
# Let's load the pre-extracted segmentation dataset:

# %%
# Load the ADE20K semantic segmentation dataset (150 classes)
segmentation = pd.read_csv(data/'image_tabular'/'image_segmentation.csv')
print(f"Shape: {segmentation.shape} ({segmentation.shape[1] - 1} semantic classes + img_id)")
segmentation.head(3)

# %% [markdown]
# As you can see, there are **150 columns** representing the pixel coverage (%) for each ADE20K class. However, many of these classes are not relevant for outdoor urban street-level analysis. Let's explore which categories are actually present in our Rotterdam images:

# %%
# Average pixel coverage per class across all images
class_means = segmentation.drop(columns=['img_id']).mean().sort_values(ascending=False)

# How many classes have meaningful presence?
print(f"Classes with avg > 1%:   {(class_means > 1).sum()}")
print(f"Classes with avg > 0.1%: {(class_means > 0.1).sum()}")
print(f"Classes with avg < 0.01%: {(class_means < 0.01).sum()}")

# Bar chart: Top 25 most present classes
fig, ax = plt.subplots(figsize=(12, 4.5))
top_classes = class_means.head(25)
sns.barplot(x=top_classes.index, y=top_classes.values, ax=ax, hue=top_classes.index, palette='mako', legend=False)
ax.set_title('Top 25 ADE20K Classes by Average Pixel Coverage in Rotterdam SVIs')
ax.set_ylabel('Mean Area (%)')
ax.set_xlabel('Semantic Class')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# %% [markdown]
# Notice that:
# * Street scenes in Rotterdam are dominated by a handful of classes: `building`, `sky`, `tree`, `road`, `grass`, `sidewalk`, `car`, and `plant`.
# * Over **100 classes** have an average coverage below 0.01% — they are practically absent from outdoor urban imagery.
# * Many ADE20K categories are clearly **indoor** (e.g. `bed`, `sofa`, `bathtub`, `oven`, `refrigerator`) or irrelevant for street-level urban analysis (e.g. `pool table`, `arcade machine`).
# 
# **This raises an important question in applied machine learning:** Should we use all 150 features as inputs to our models, or should we apply **domain knowledge** to select a relevant subset?
# 
# ##### 2.2. Feature engineering: selecting relevant urban classes
# 
# In many real-world ML applications, the raw feature space contains noise, irrelevant variables, or redundancies. **Feature selection** — the process of identifying and retaining only the most informative and domain-appropriate variables — is a critical step that can improve model interpretability, reduce overfitting, and make results actionable for stakeholders (in our case, urban planners).
# 
# For this lab, you need to examine the 150 ADE20K classes and select a subset of **outdoor urban classes** that you believe are relevant for predicting neighbourhood attractiveness.

# %% [markdown]
# ### <span style="color:skyblue">Exercise 2: Feature selection — choosing relevant urban classes</span>
# `A` Examine the 150 ADE20K classes. How many have a mean pixel coverage above 0.1%? List the top 20 classes by average presence.<br>
# `B` Using your domain knowledge about urban environments, select a subset of approximately **12 to 18 classes** that you consider relevant for outdoor urban attractiveness prediction. Group them into intuitive categories (e.g. vegetation, water, built environment, infrastructure, vehicles).<br>
# `C` Justify why you excluded specific high-presence classes (if any) and why you included low-presence classes (if any).<br>
# `D` Create a filtered DataFrame `seg_selected` containing only `img_id` and your selected columns.

# %%
# ADD HERE YOUR ANSWER TO EXERCISE 2
#A)
relevant_stats = class_means[class_means > 0.1]
print(f"Classes with mean > 0.1%: {len(relevant_stats)}")
print("\nTop 20 classes by average presence:")
print(relevant_stats.head(20).round(3))


# %%
#B)
selected_by_group = {
    'vegetation':     ['tree', 'grass', 'plant'],
    'water':          ['water','lake','river'],
    'built_env':      ['building', 'house', 'wall', 'fence', 'bridge'],
    'infrastructure': ['road', 'sidewalk'],
    'vehicles':       ['car'],
    'open_space':     ['sky'],
    'people':         ['person'],
}

selected_classes = [c for group in selected_by_group.values() for c in group]

print(f"Selected {len(selected_classes)} urban classes:")
for cls in selected_classes:
    avg = class_means.get(cls, 0)
    print(f"  {cls:15s}: avg = {avg:.3f}%")

# %%
# C. Justification:
# - EXCLUDED high-presence classes: 'ceiling' (avg 0.24%) appears due to model artefacts on bridge underpasses, 
#   not a meaningful urban category. 'floor' is an indoor class misapplied to pavement.
# - INCLUDED low-presence classes: 'water', 'lake', 'river' (combined avg ~0.9%) are included because 
#   Rotterdam is a water-rich city and canals are a distinctive element of Dutch urban character and livability.
#   'person' (avg 0.09%) captures pedestrian activity, a known correlate of walkability.

# D. Create filtered DataFrame
seg_selected = segmentation[['img_id'] + selected_classes].copy()
print(f"Filtered shape: {seg_selected.shape}")
seg_selected.head(5)

# %% [markdown]
# ##### 2.3. Exploring the selected features
# 
# Now that we have our curated feature set, let's explore the distributions and their relationship with attractiveness.

# %%
# Summary statistics of selected features (this variable you should define it)
seg_selected.describe()

# %%
# Average presence of selected classes
selected_means = seg_selected.drop(columns=['img_id']).mean().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 4))
sns.barplot(x=selected_means.index, y=selected_means.values, ax=ax, hue=selected_means.index, palette='mako', legend=False)
ax.set_title('Average Pixel Coverage: Selected Urban Classes')
ax.set_ylabel('Mean Area (%)')
ax.set_xlabel('Semantic Class')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# %% [markdown]
# ### <span style="color:skyblue">Exercise 3: Analyzing correlations and formulating urban planning hypotheses</span>
# `A` Merge the selected segmentation features with the image metadata (`attractiveness`) using `img_id`.<br>
# `B` Compute and display the correlation matrix (heatmap) between the selected semantic classes and visual `attractiveness`.<br>
# `C` Which 3 urban elements have the strongest **positive** correlation with attractiveness? Which have the strongest **negative** correlation?<br>
# `D` **Policy Hypothesis:** Based on these correlations, if the Rotterdam city council wants to improve perceived neighbourhood attractiveness, what physical interventions does this data suggest?

# %%
# ADD HERE YOUR ANSWER TO EXERCISE 3

#A
seg_meta = pd.merge(
    seg_selected,
    img_metadata[['img_id', 'attractiveness']],
    on='img_id'
)
print(seg_meta.shape)   # rows should match the number of images

# %%
#B 
corr = seg_meta.drop(columns=['img_id']).corr()
# Mask upper triangle for clarity
mask = np.triu(np.ones_like(corr, dtype=bool))


fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, mask = mask, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            vmin=-1, vmax=1, linewidths=0.3, ax=ax)
ax.set_title('Correlation Heatmap: selected semantic classes vs. attractiveness')
plt.tight_layout()
plt.show()

# %% [markdown]
# C)
# The three with the strongest positive correlation are:
# * Tree
# * Grass
# * Plant
# 
# The three with the strongest negative correlation are:
# * building
# * road
# * car

# %%
attr_corr = corr['attractiveness'].drop('attractiveness').sort_values(ascending=False)

print("Top 3 positive:")
print(attr_corr.head(3).round(3))
print("\nTop 3 negative:")
print(attr_corr.tail(3).round(3))

attr_corr.plot(kind='bar', figsize=(10, 4), color='steelblue')
plt.axhline(0, color='gray', linestyle='--')
plt.title('Correlation with attractiveness')
plt.tight_layout()
plt.show()

# %% [markdown]
# D) Based on this correlations based on attractivenes, if Rotterdam want to improve its urban attractiveness it should plant more trees, grass or plants. Take care of its green spaces, as well as build less buildings (stick to houses)

# %%
# D. Reference discussion:
# Positive: 'tree' (+0.53), 'grass' (+0.46), 'plant' (+0.29) — vegetation dominates.
# Water classes 'water' (+0.24) and 'lake' (+0.19) also contribute positively.
# Negative: 'building' (-0.49), 'car' (-0.29), 'road' (-0.26) have strong negative associations.
# Urban policy hypothesis: Prioritize urban greening (tree planting, pocket parks), preserve waterways/canals,
# reduce wide asphalt surfaces and on-street parking, and manage building density near residential areas.

# %% [markdown]
# #### **3. Training multiple models: Regression model, Random forest and Multilayer perceptron (MLP) for predicting attractiveness**<br>
# 
# In machine learning for socio-technical systems, researchers rarely rely on a single model. Different algorithm families possess distinct inductive biases:
# 1. **Multiple Linear Regression (Benchmark):** Highly interpretable, assumes linear additive relationships.
# 2. **Random Forest (RF):** Non-linear ensemble model, captures complex feature thresholds and interactions without parametric assumptions.
# 3. **Multilayer Perceptron (MLP):** Universal function approximator, capable of learning smooth non-linear manifolds.
# 
# Comparing these models allows us to evaluate whether non-linear complexity provides tangible predictive gains over a transparent linear baseline.
# 
# ##### 3.1. Preparing the dataset
# 
# We merge the selected segmentation features with the target variable `attractiveness`, standardize the features, and split the data into training (80%) and testing (20%) sets.

# %%
# Merging selected segmentation with metadata
df = pd.merge(img_metadata[['img_id', 'attractiveness']], seg_selected, on='img_id').copy()

# Define features and target
feature_cols = selected_classes
predict = 'attractiveness'

# Standardize features and target
scaler = StandardScaler()
df[feature_cols + [predict]] = scaler.fit_transform(df[feature_cols + [predict]])

# Split dataset into train and test sets
X_train, X_test, Y_train, Y_test = train_test_split(
    df[feature_cols], df[predict], test_size=0.2, random_state=44
)

print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")
print(f"Features used: {len(feature_cols)} → {feature_cols}")

# %% [markdown]
# We define a standardized performance evaluation function computing **Mean Squared Error (MSE)**, **Mean Absolute Error (MAE)**, and **R² Score**:

# %%
def eval_regression_perf(model, X_train, X_test, Y_train, Y_test):
    '''
    Evaluates regression model performance on train and test sets.
    '''
    Y_pred_train = model.predict(X_train)
    Y_pred_test = model.predict(X_test)

    def perfs(Y, Y_pred):
        mse = mean_squared_error(Y, Y_pred)
        mae = mean_absolute_error(Y, Y_pred)
        r2 = r2_score(Y, Y_pred)
        return mse, mae, r2

    mse_train, mae_train, r2_train = perfs(Y_train, Y_pred_train)
    mse_test, mae_test, r2_test = perfs(Y_test, Y_pred_test)
        
    print('Performance')
    print(f'Mean Squared  Error Train | Test: \t{mse_train:>7.4f}\t|  {mse_test:>7.4f}')
    print(f'Mean Absolute Error Train | Test: \t{mae_train:>7.4f}\t|  {mae_test:>7.4f}')
    print(f'R2                  Train | Test: \t{r2_train:>7.4f}\t|  {r2_test:>7.4f}\n')

# %% [markdown]
# ##### 3.2. Linear multiple regression model
# 
# We train an ordinary least squares (OLS) multiple linear regression model as our baseline:

# %%
# Create and train multiple linear regression
regr = LinearRegression(fit_intercept=True)
regr.fit(X_train, Y_train)

# Evaluate performance
eval_regression_perf(regr, X_train, X_test, Y_train, Y_test)

# Extract and visualize regression coefficients
regr_coefs = pd.DataFrame(index=feature_cols, data=regr.coef_, columns=['Coefficient'])
regr_coefs.sort_values(by='Coefficient', ascending=False).plot(kind='bar', figsize=(10, 4), color='steelblue')
plt.title('Standardized Linear Regression Coefficients')
plt.ylabel('Coefficient Value')
plt.axhline(0, color='gray', linestyle='--')
plt.tight_layout()
plt.show()

# %% [markdown]
# ### <span style="color:skyblue">Exercise 4: Interpreting the Linear Baseline</span>
# `A` Inspect the regression coefficients. Which urban features contribute most positively to predicted attractiveness, and which have the strongest negative coefficients?<br>
# `B` Does any coefficient sign surprise you when compared to the simple correlations from Exercise 3? (Hint: consider multicollinearity between urban classes like roads, sidewalks, and buildings).<br>
# `C` What is the key socio-technical advantage of having named semantic features in this linear model compared to training the same regression on abstract CNN embeddings (`feat_01`... `feat_64`)?

# %% [markdown]
# A)
# 
# * Strongest positive: tree (~0.46), then sky (~0.25), grass (~0.22) and plant (~0.20). water (~0.09) and house (~0.07) are weakly positive.
# * Strongest negative: road (~-0.20), car (~-0.13) and fence (~-0.10). signboard (~-0.07) is weaker.
# * Near zero: person, building, streetlight, pole, wall, bridge, sidewalk.
# 
# The pattern is vegetation and openness on the positive side, and car-oriented infrastructure on the negative side.

# %%
# B
# In simple bivariate correlation, some classes appear weak due to co-occurrence.
# In multiple regression, coefficients measure the ceteris paribus effect.

compare = pd.DataFrame({
    'correlation': df_corr.drop(columns=['img_id']).corr()['attractiveness'].drop('attractiveness'),
    'coefficient': pd.Series(regr.coef_, index=feature_cols)
}).round(3)

compare['sign_flip'] = np.sign(compare['correlation']) != np.sign(compare['coefficient'])
print(compare.sort_values('coefficient', ascending=False))


# %% [markdown]
# | Feature | Correlation → Coefficient | What happened |
# |---|---|---|
# | `building` | -0.508 → -0.006 | The biggest change. Alone it is the second strongest negative correlate, but in the model it contributes almost nothing. |
# | `sky` | 0.138 → 0.247 | The coefficient is *larger* than the correlation. |
# | `grass` | 0.440 → 0.218 | Halved. |
# | `sidewalk` | -0.167 → -0.030 | Mostly absorbed. |
# | `car` | -0.293 → -0.127 | Roughly halved. |
# | `tree` | 0.551 → 0.459 | Stays strong, so it carries real independent signal. |

# %% [markdown]
# Part C: advantage of named semantic features
# 
# Think about what a planner can do with each:
# 
# With semantic features, a coefficient reads as "trees matter, roads hurt". That is an actionable statement, and you can run what-if scenarios such as converting 15% of road to vegetation.
# With CNN embeddings (feat_01...feat_64), a coefficient on feat_17 has no human meaning, so you can't say what to change in the street.

# %%
# C: A linear model on semantic classes provides actionable, direct policy levers.
# A planner can state: 'For every 1 SD increase in street vegetation, attractiveness rises by ~0.5 SDs'.
# With abstract embeddings, coefficients have zero physical meaning.

# %% [markdown]
# ##### 3.3. Random Forest (RF)
# 
# Next, we evaluate a non-linear ensemble model: `RandomForestRegressor`. We tune the maximum tree depth (`max_depth`) and the maximum leaf nodes (`max_leaf_nodes`) via 5-fold cross-validation.

# %%
# Create RF regressor
rf_gs = RandomForestRegressor(n_estimators=100, criterion="squared_error", random_state=5)

# Hyperparameter search space
hyperparameter_space = {
    'max_depth': [5, 10, 20],
    'max_leaf_nodes': [20, 50, 100]
}

scorer = make_scorer(mean_squared_error, greater_is_better=False)
rf_gridsearch = GridSearchCV(rf_gs, hyperparameter_space, n_jobs=-1, cv=5, scoring=scorer, return_train_score=True)

# %%
# Train or load cached gridsearch
pickle_file = Path('RF_gridsearch_v2.pickle')

if not pickle_file.exists():
    print("Fitting Random Forest GridSearch (this may take 1-2 minutes)...")
    rf_gridsearch.fit(X_train, Y_train)
    with open(pickle_file, 'wb') as f:
        pickle.dump(rf_gridsearch, f)
else:
    print("Loading pre-trained Random Forest GridSearch...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(pickle_file, 'rb') as f:
            rf_gridsearch = pickle.load(f)

print(f'Best Parameters: {rf_gridsearch.best_params_}')
print(f'Best CV MSE: {(-rf_gridsearch.best_score_):.4f}')

# %%
# Train optimal Random Forest model
best_depth = rf_gridsearch.best_params_['max_depth']
best_leaves = rf_gridsearch.best_params_['max_leaf_nodes']

rf = RandomForestRegressor(
    n_estimators=100, max_depth=best_depth, max_leaf_nodes=best_leaves,
    random_state=42, n_jobs=-1
)
rf.fit(X_train, Y_train)

# Evaluate Random Forest
eval_regression_perf(rf, X_train, X_test, Y_train, Y_test)

# %% [markdown]
# Let's examine which features are found to be most important by the Random Forest model:

# %%
# Plot Random Forest Feature Importances
feat_importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
sns.barplot(x=feat_importances.values, y=feat_importances.index, ax=ax, hue=feat_importances.index, palette='viridis', legend=False)
ax.set_title('Random Forest Feature Importances (Gini Impurity Reduction)')
ax.set_xlabel('Relative Importance')
plt.tight_layout()
plt.show()

print("Top 5 Most Important Features in Random Forest:")
print(feat_importances.head(5))

# %% [markdown]
# Notice how `tree`, `building`, and `grass` dominate the tree splits, together accounting for a substantial majority of the predictive power of the Random Forest.

# %% [markdown]
# #### 3.4 Multilayer Perceptron (MLP)
# 
# Now we apply a neural network: `MLPRegressor`. Neural networks can approximate complex multi-dimensional non-linear functions.

# %% [markdown]
# ### <span style="color:skyblue">Exercise 5: Apply GridSearch now using MLP to predict the attractiveness</span>
# `A` Define an MLP Regressor and perform a grid search over:
# * `hidden_layer_sizes`: e.g. `[(20,), (30, 15), (20, 20)]`
# * Regularisation parameter `alpha`: e.g. `[0.01, 0.1, 1.0]`
# * Initial learning rate `learning_rate_init`: e.g. `[0.01, 0.001]`<br>
# `B` Train the optimal MLP model and evaluate its performance on train and test data using `eval_regression_perf`.

# %%
# ADD HERE YOUR ANSWER TO EXERCISE 5
#A
# Base MLP
mlp_gs = MLPRegressor(
    activation='tanh',
    solver='adam',
    max_iter=1000,
    batch_size=64,
    # early_stopping=True,      # stops when validation score stops improving
    # validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=1
)

# Hyperparameter search space (from the exercise)
mlp_space = {
    'hidden_layer_sizes': [(20,), (30, 15), (20, 20)],
    'alpha': [0.01, 0.1, 1.0],
    'learning_rate_init': [0.01, 0.001]
}

scorer = make_scorer(mean_squared_error, greater_is_better=False)

mlp_gridsearch = GridSearchCV(
    mlp_gs, 
    mlp_space,
    n_jobs=-1, 
    cv=5, scoring=scorer, 
    return_train_score=True
)

mlp_pickle = Path('mlp_gridsearch_v2.pickle')

if not mlp_pickle.exists():
    print("Fitting MLP GridSearch...")
    mlp_gridsearch.fit(X_train, Y_train)
    with open(mlp_pickle, 'wb') as f:
        pickle.dump(mlp_gridsearch, f)
else:
    print("Loading pre-trained MLP GridSearch...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(mlp_pickle, 'rb') as f:
            mlp_gridsearch = pickle.load(f)

print(f"Best parameters: {mlp_gridsearch.best_params_}")
print(f"Best CV MSE: {-mlp_gridsearch.best_score_:.4f}")


# %%
#B
best_mlp = MLPRegressor(
    activation='relu',
    solver='adam',
    max_iter=1000,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42,
    **mlp_gridsearch.best_params_
)
best_mlp.fit(X_train, Y_train)

eval_regression_perf(best_mlp, X_train, X_test, Y_train, Y_test)

# %% [markdown]
# #### **3.5 Comparing and reflecting on the model performances and their outcomes**
# 
# In socio-technical decision analysis, evaluating multiple model families allows researchers to cross-verify findings (the "wisdom of crowds" principle). When diverse algorithms yield concordant patterns, we gain confidence in our empirical conclusions.
# 
# Let's pull together the test-set predictions of all 3 models in scatter plots:

# %%
# Scatter plots: True versus Predicted Attractiveness on Test Data
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5), sharex=True, sharey=True)

ax[0].scatter(Y_test, regr.predict(X_test), marker='.', s=35, alpha=0.4, c='#ff7f0e',
              label=f'Linear Reg | R2 = {regr.score(X_test, Y_test):.3f}')
ax[1].scatter(Y_test, rf.predict(X_test), marker='.', s=35, alpha=0.4, c='#2ca02c',
              label=f'Random Forest | R2 = {rf.score(X_test, Y_test):.3f}')
ax[2].scatter(Y_test, best_mlp.predict(X_test), marker='.', s=35, alpha=0.4, c='#d62728',
              label=f'MLP | R2 = {best_mlp.score(X_test, Y_test):.3f}')

for i in range(3):
    ax[i].plot([-3.5, 3.5], [-3.5, 3.5], 'k--', alpha=0.6, label='Ideal (y=x)')
    ax[i].set_xlabel('True Attractiveness (Standardized)')
    ax[i].set_ylabel('Predicted Attractiveness')
    ax[i].set_xlim(-3.5, 3.5)
    ax[i].set_ylim(-3.5, 3.5)
    ax[i].legend(loc='upper left')
    ax[i].grid(True, linestyle=':', alpha=0.6)

ax[0].set_title('Linear Regression')
ax[1].set_title('Random Forest')
ax[2].set_title('Multilayer Perceptron (MLP)')
plt.tight_layout()
plt.show()

# %% [markdown]
# ### <span style="color:skyblue">Exercise 6: Comparison of predictions and socio-technical reflection</span>
# `A` What differences do you observe between the predictions across the three ML models?<br>
# `B` Notice how predictions tend to flatten slightly at the extreme ends. Why do regression models exhibit this "regression to the mean" behavior?<br>
# `C` Based on the comparative performance, training complexity, and interpretability, which model would you recommend for municipal urban planners in Rotterdam? Explain your reasoning.<br>
# `D` What did we gain in terms of socio-technical explainability by using semantic segmentation proportions instead of black-box image embeddings?<br>
# `E` **Critical Reflection:** Suppose a municipal council proposes allocating public funding for neighborhood revitalization solely based on an automated semantic segmentation model. What are the key ethical, technical, and socio-technical risks of this automated decision system?

# %% [markdown]
# #### Part A: differences between the three models (from your plots)
# 
# Linear regression: the cloud is a smooth diagonal ellipse, and the predictions stay mostly within about -1.5 to +2. It has a few outliers well below the diagonal (predicted around -2.5 to -3 for true values near -2).
# Random Forest: this is the most distinctive one. Predictions are clipped to a floor near -1.2 and a ceiling near +1.7, which produces visible flat edges at the top and bottom. This comes from the max_leaf_nodes limit, since each leaf predicts an average of training targets and no leaf averages to an extreme value. It also shows horizontal banding from the discrete leaf values.
# MLP: it has the tightest cloud and follows the diagonal best, including a bit more reach at the extremes (predictions up to about +2.3). That matches its higher R².

# %% [markdown]
# #### Part B: regression to the mean
# 
# All three models flatten at the ends, because:
# 
# The features don't contain the whole signal. Segmentation proportions miss things such as building condition, architecture style, light and colour. The model can't predict extremes it has no information about.
# Under uncertainty, MSE rewards cautious predictions. When a feature pattern is associated with a range of outcomes, the prediction that minimizes squared error is the conditional average, which is pulled toward the centre. Extreme values are rare, so extreme predictions are risky.
# Regularization (alpha in the MLP, leaf limits in the RF) shrinks predictions further.
# 
# A useful fact: for a well-calibrated regression, the spread of predictions is smaller than the spread of the truth by a factor related to R². The KDE plot at the end of the notebook shows this directly, with the predicted distributions narrower than the true one.

# %% [markdown]
# #### Part C: Model Recommendation & Trade-offs
# 
# There is no single right answer, but here are the trade-offs based on the results:
# 
# | Model | Test $R^2$ | Interpretability | Notes |
# | --- | --- | --- | --- |
# | **Linear** | `0.591` | High (named coefficients) | Simple, but misses non-linearity |
# | **Random Forest** | `0.598` | Medium (importances, no direction) | Clipped predictions, no real gain over linear |
# | **MLP** | `0.646` | Low | Best accuracy, needs tuning |
# 
# The Random Forest barely beats the linear model (`+0.007` $R^2$) and suffers from clipped predictions, making it hard to justify here. The real choice is between the **linear model** and the **MLP**:
# 
# * **Scenario modeling & planning:** For planners who want to simulate *"what if we convert road to vegetation"*, interpretability carries high value, and a `0.055` $R^2$ gap may be an acceptable trade-off.
# * **City-wide mapping accuracy:** If predictive accuracy for city-wide mapping is the top priority, the **MLP** wins.
# * **Dual-model approach:** Pick one and defend it—or consider using the **MLP for prediction** and the **linear model for communicating drivers**.
# 

# %% [markdown]
# #### Part D: explainability gained. 
# Inputs are human-readable ("tree 25%, road 30%"), so you can explain predictions, run scenario analysis and communicate with non-technical stakeholders. Embeddings give you none of that.
# 
# #### Part E: risks of funding allocation based only on this model. Here are the angles to cover:
# 
# * Technical: R² is about 0.65, so roughly a third of the variance is unexplained, and individual hexagon scores will be noisy. Segmentation errors propagate. Street-view images are snapshots, with seasonal effects (trees in leaf or bare) and varying capture dates.
# * Ethical and fairness: a model that scores "attractive" through greenery may systematically direct funds away (or toward) certain neighbourhoods, and attractiveness is not need. Lack of visual appeal isn't the same as deprivation. Perceptions come from a specific survey population, which may not represent residents of those areas.
# * Socio-technical: it only measures the visual dimension and ignores safety, social cohesion, services and what residents themselves want. It risks gentrification (revitalizing "ugly" areas can displace residents). Feedback loops can arise, where funding improves the visual features and reinforces the score. There is also a lack of accountability and participation if a score replaces deliberation.

# %%
# A: Differences across models:
# - The MLP achieves the highest R2 (0.645) and a tighter diagonal cloud, capturing extreme values better.
# - Random Forest (R2 = 0.600) shows noticeable horizontal bands/stripes, which is typical of decision trees 
#   predicting average values per leaf node.
# - Linear Regression (R2 = 0.596) performs surprisingly close to the complex models, though with slightly more dispersion.

# B: Flattening at extremes (Regression to the mean):
# - Minimizing Mean Squared Error (MSE) penalizes large mistakes heavily, so models 'play it safe' by predicting 
#   values closer to the average (0).
# - Human survey scores have personal subjectivity and noise. The models predict the expected average rating, 
#   which naturally has less variance than raw human responses.

# C: Model recommendation for urban planners:
# - Multiple Linear Regression is recommended for policy and planning.
# - Even though MLP has a slightly higher R2 (+0.05), it is a 'black box'. The linear model gives clear beta coefficients 
#   (e.g., how much attractiveness changes per % of trees), which planners can easily explain and justify to the city council.

# D: Benefit of semantic features over embeddings:
# - Semantic features represent real physical objects (trees, roads, water) that planners can actually modify in the real world.
# - Embeddings (e.g., 'feat_01') are abstract numbers with no physical meaning.
# - Semantic percentages also allow planners to run 'what-if' simulations (e.g., replacing 10% of asphalt with vegetation).

# E: Risks of automated funding decisions:
# - Visual bias: Street photos only capture 2D aesthetics; they miss crucial factors like noise, air quality, safety, and social cohesion.
# - Demographic bias: The model learns the aesthetic preferences of the survey participants, which may not represent all communities.
# - Gentrification: Investing purely to improve visual attractiveness can drive up rents and displace vulnerable residents.

# %% [markdown]
# Another revealing way to compare models is through **Kernel Density Estimation (KDE)** plots, which illustrate how closely each model reproduces the true distribution and variance of the target variable:

# %%
# Kernel Density Plot comparing True vs Predicted distributions
fig, ax = plt.subplots(figsize=(9, 5))

sns.kdeplot(data=Y_test, ax=ax, fill=True, alpha=0.25, color='black', label='True Test Distribution')
sns.kdeplot(data=regr.predict(X_test), ax=ax, fill=True, alpha=0.2, color='#ff7f0e',
            label=f'Linear Reg (R2={regr.score(X_test, Y_test):.3f})')
sns.kdeplot(data=rf.predict(X_test), ax=ax, fill=True, alpha=0.2, color='#2ca02c',
            label=f'Random Forest (R2={rf.score(X_test, Y_test):.3f})')
sns.kdeplot(data=best_mlp.predict(X_test), ax=ax, fill=True, alpha=0.2, color='#d62728',
            label=f'MLP (R2={best_mlp.score(X_test, Y_test):.3f})')

ax.set_title('Density Distributions: True vs. Predicted Attractiveness')
ax.set_xlabel('Standardized Attractiveness Score')
ax.set_xlim(-3.5, 3.5)
ax.legend()
plt.tight_layout()
plt.show()


