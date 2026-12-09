# %% [markdown]
# # TPM034A Machine Learning for socio-technical systems 
# ## `Lab session 00: Basics of python and data analysis`
# 
# **Delft University of Technology**<br>
# **Q2 2026**<br>
# **Instructor:** Sander van Cranenburgh & Francisco Garrido Valenzuela<br>

# %% [markdown]
# ### `Instructions`
# 
# **Lab session aim to:**<br>
# * Make you familiar with Python, and various widely used packages, such as Pandas, NumPy, and SciPy.<br>
# * Help you gather hands-on data analysis and machine learning skills.<br>
# 
# 
# **Lab sessions are:**<br>
# * Learning environments where you work with Jupyter notebooks and where you can get support from TAs and fellow students.<br> 
# * Not graded and do not have to be submitted. 
# * A good preparation for the **assignments** (which are graded).
# <br><br><br>

# %% [markdown]
# ### `Use of AI tools`
# 
# AI tools, such as ChatGPT and GitHub Copilot, are powerful tools to assist with programming. Moreover, in your future careers, you will work in a world where such tools are widely available. As such, we encourage you to learn to use AI tools effectively.
# 
# However, remember that the primary objective of these lab sessions is not to complete the assignments, but to learn and develop your own understanding and skills. AI tools can help you achieve this, but they can also undermine your learning if you rely on them too heavily. Being able to instruct an AI tool to solve a problem is not the same as understanding how to solve it yourself. You should therefore remain actively involved in conceptualising problems, structuring analyses, interpreting results, and critically evaluating AI-generated solutions.
# 
# > ⚠️ **Important:** We recommend using AI tools carefully, particularly because you will **NOT** have access to them during the *practical exam* (as internet access will be restricted). Therefore, at all times, make sure you understand what you are doing, not just that your code works.

# %% [markdown]
# ### `1. Python basics: built-in variables, data structures and functions` <br>
# 
# #### 1.1 Built-in variables and operators
# Python is a programming language that works with three **basic** types of variables: **Numeric**, **Text** and **Boolean**. For each variable type, different operators are used to interact with other variables. The following list summarises the basic data types and the table summarizes the most common operators used in Python.
# 
# - Numeric types -> int, float 
# - Text types -> str
# - Boolean types -> bool <br>
# 
# Where "int", "float", and "str" stand for "integer", "floating point" and "string"<br>
# Note that a Boolean can take only two values: "True" of "False"<br>
# <br>
# 
# 
# | Operator  |   Name         |                              
# |-----------|----------------------------------------------|                               
# |   +   	| Addition (for, int or float), or Concatenation (for, str)|                               
# |   -	    | Subtraction    |                               
# |   *	    | Multiplication |                               
# |   /	    | Division	     |                                    
# |   %	    | Modulus	     |                     
# |   **	    | Exponentiation |                     
# |   //	    | Floor division |
# 
# Python also has comparison, assignment and logic operators. If you are interested go to this [link](https://www.w3schools.com/python/python_operators.asp)<br>
# 
# ### <span style="color:skyblue">Playground 1: Basic operations and printing</span> 

# %%
# Basic operations 
a = 3                    # the variable 'a' takes int as its type (based on assigned value) 
b = int(4)               # the type can be explicitly defined by the built-in function 'int()'
c = a + b                # a sum operation is computed with the values of 'a' and 'b', and the assigned to 'c'
print(f'Taking the sum of two integers:\n\t a + b = {c}')

d = 3.1                  # the variable 'd' takes float as its type (based on assigned value) 
e = float(4.2)           # the type can be explicitly defined by the built-in function 'float()'
f = float(4)             # by default the type of 4 is int, but we assign an specific type id is needed (see the exercise below)
g = d + e + f            # a sum operation is computed with the values of 'd', 'e', and 'f', the assigned to 'g'
print(f'Taking the sum of three floats:\n\t d + e + f = {g}')

h = 'This is not a integer, is text: '    # the variable 'h' takes str as its type (based on assigned value) 
i = str(4)                                # the type can be explicitly defined by the built-in function 'str()'. The value 4 is considered as text
j = h + i                                 # a concatenation operation is computed with the values of 'h' and 'i', the assigned to 'j'
print(f'Taking concations (same operation "+" for integers) it results:\n\t h + i = {j} ')

# Data types cannot always be mixed!
# Uncomment to see strings and numeric cannot be operated with + without type conversion
# m = a + g

# %%
# Printing with formats

# Printing of (intermediate) results is often used by analysts to understand and debug their code
# f-strings are a convenient way to print results in Pyhton, in which different data types can be combined:
# You only have to add a 'f' in front of the string and add the numeric values in the bracket {}.
pi = float(3.141592653589793238462643383279502884197)
string_to_print = f'The number of pi = {pi}'
print(string_to_print)

# Using f-strings we can also control the formating of decimal on floats
# The structure if 'value:width.decimals' and then add a f. for example: the value of pi with 4 spaces long, and 2 decimals should be:
# 'value:width.decimals'f -> pi:4.2f 

# Let's print pi as a floating point with 2 digits behind the decimal separator
string_to_print = f'The number of pi = {pi:4.2f}'
print(string_to_print)

# Let's print pi as a floating point with 5 digits behind the decimal separator
string_to_print = f'The number of pi = {pi:4.5f}'
print(string_to_print)

# Let's print pi as a floating point with 10 field width, and with 5 digits behind the decimal separator
string_to_print = f'The number of pi = {pi:10.5f}'
print(string_to_print)

# %% [markdown]
# ### <span style="color:skyblue">Exercise 1: Basic operations</span> 
# 
# Build a little code to do division between two numbers, get the quotient, integer quotient, and the remainder. Then make a "pretty" printout.

# %%
# Excercise 1

dividend = 20
divisor = 3

quotient = dividend/divisor
int_quotient = int(quotient) # we could also do dividend // divisor to obtain the integer value
remainder = dividend%divisor

print(f'The result from the division is: {quotient:4.3f}\nThe integer value of the division is: {int_quotient}\nThe remainder is: {remainder:4.2f}')

# %% [markdown]
# #### 1.2 Built-in data structures
# 
# A data structure is a collection of different types of data on which specific sets of operations can be performed. It is also used as a way to organise and store data. There are many types of data structures. The one you want to use depends on the particular needs you have. Below, you will see several widely used data structures.
# 
# **a.- Lists and Tuples**
# 
# **Lists** and **Tuples** are data structures that are used to manage data in an **orderly format**. The contents can be accessed using the **index** corresponding to the order in which the contents appear, as shown in the figure below. Tuples and Lists can contain different data types or objects. The main difference between Lists and Tuples is that Tuples cannot be modified after its creation, while Lists can be modified, such as e.g. by editing elements, removing elements, and adding new elements. 
# 
# - Lists use squared parentesis **[]**
# 
# **Lists start from index 0**
# - Tuples use rounded parentesis **()**
# 
# **b.- Dictionaries**
# 
# Dictionaries are data structures for storing variables in **no particular order**. Unlike lists and tuples, which are indexed by row and column numbers, dictionaries are **indexed by keys**. A key is understood as a unique identifier that can be a number or a text.
# 
# - Dictionaries use key parentesis **{}**
# 
# ### <span style="color:skyblue">Playground 2: Built-in data structures</span> 

# %%
# Lists

# Defining a list
this_is_an_empty_list = list()
this_is_also_an_empty_list = []
this_is_a_list = [4, 5, 'this is text', True]
print(f'The original list is: {this_is_a_list}')

# Accessing to elements
result1 = this_is_a_list[1]
print(f'The value in index 1 of list "this_is_a_list" is: {result1}')

# Adding elements
this_is_a_list.append(76)
print(f'After appending 76 to "this_is_a_list" is: {this_is_a_list}')

# Modifiying an element
this_is_a_list[2] = 'hello'
print(f'After editing the third element (index == 2): {this_is_a_list}')

# Removing the first element of the list
this_is_a_list.pop(0)
print(f'After deleting the first element: {this_is_a_list}')

# %%
# Tuples

# Defining a tuple
this_is_an_empty_tuple = tuple()
this_is_a_tuple = (3, True, 'Hello')
print(f'This is a tuple: {this_is_a_tuple}')

# Accessing to elements
result2 = this_is_a_tuple[1]
print(f'The value in index 1 of tuple is: {result2}')

# Uncomment the following line to see the error. What is happening?
#this_is_a_tuple[1] = 5

#TypeError: 'tuple' object does not support item assignment


# %%
# Dictionaries

# Defining a dictionary
this_is_an_empty_dict = {}
birds = {'pn': 'Penguins', 'eg': 'Eagle', 'sg': 'seagull'}
print(f"The original bird dictionary is: {birds}")

# Accessing to dict element
result3 = birds['eg']
print(f"The bird with key 'eg' in dict is: {result3}")

# Adding elements
birds.update({'dc': 'duck'})
print(f"The new bird dictionary after adding one element is: {birds}")

# Deleting elements
del birds['pn']
print(f"The new bird dictionary after deleting one element is: {birds}")

# %% [markdown]
# ### <span style="color:skyblue">Exercise 2: Built-in data structures</span> 
# 
# Build a small code where you create a dictionary with two elements:
# - Each element must be a list.
# - Then add one element to one of the list and delete an element in the other one.
# - Finally, add a third element to the dict with the concatenation of the first two lists (hint: strings can also work as lists).
# 
# Print the final dict to see the result.

# %%
# Excercise 2

dict = {'colors':['blue','red','green'],2:['chair','computer','table']}
print(f'The dictionary is: {dict}')

# Add one element
list_update_1 = dict['colors']
list_update_1.append('purple')
print(f'The dictionary is: {dict}, where element by key colors has an added element in the list')

# Remove one element
del dict[2]
print(f'We delete element with key = 2, and the result is the following dictionary: {dict}')

# Creates a new 
dict.update({'new':[1,2,3]})
print(f'The updated dictionary with an added element is: {dict}')

# Print

# %% [markdown]
# #### 1.3 Functions
# 
# A function is a block of code that executes when it is called. A function can receive input, known as parameters and usually return one or multiple outputs (the results).
# 
# ### <span style="color:skyblue">Playground 3: Functions</span> 

# %%
# Functions

# Definition of a function to sum two elements
def sum_of_numbers(num1, num2):
    result = num1 + num2
    return result

# Using the previous function
n1 = 8
n2 = 10
resp = sum_of_numbers(n1, n2)
print(f'The result of apply sum_of_numbers() is {resp}')

# %%
# Defining a method to compute the volumne of an sphere with certain radious
# rounded to two decimals
def sphere_vol(radius):
    vol = 4/3*3.14*radius**3
    vol_rounded = round(vol, 2)
    return vol_rounded

# Using the previous function
r = 12
vol = sphere_vol(12)
print(f'The volumen of a sphere with radius {r}m is {vol}m3')

# %% [markdown]
# ### <span style="color:skyblue">Exercise 3: Functions</span> 
# 
# A. Create your own function that computes the mean across of the inputs<br> 
# B. Create your own function that computes both the mean and the sum of the inputs<br> 

# %%
# Exercise 3
def mean(list):

    if not list:
        return 0
    sum = 0
    length_2 = 0
    for elm in list:
        sum += elm
        length_2 += 1
    lenght = len(list)
    mean_value = sum/lenght

    return mean_value

list = [1,4,7,8]

res = mean(list)
print(f'The mean value of the list numbers is: {res}')

# %% [markdown]
# ### `2. Data analysis: external libraries, Pandas and preliminary analysis` <br>
# 
# #### 2.1 External libraries
# 
# The following list shows useful Python libraries (library coding name in brackets) to work with data.
# 
# - NumPy (numpy): is a scientific calculation library. It contains, among other things, basic linear algebra functions, and advanced random number generation capabilities. Its most powerful feature is the n-dimensional array.
# 
# - SciPy (scipy): based on NumPy. It is one of the most useful libraries for a wide variety of topics in engineering and science. It implements elements such as the discrete Fourier transform, linear algebra, optimization and sparse matrices.
# 
# - Matplotlib (matplotlib): used to generate a wide variety of graphics, from histograms to heat maps.
# 
# - Seaborn (seaborn): very similar to Matplotlib but with some differences in the types of graphs that can be generated.
# 
# - Pandas (pandas): allows operations on structured data. It is widely used for data manipulation and preparation. Pandas was added to Python and has been instrumental in driving the use of Python in the data science community.
# 
# To install any of these libraries you should run the command in CMD or Terminal: `pip install lib_name` (or `pip3 install lib_name` depending your set up) where lib_name is the name of the libreary you want to install. For example, to install pandas, you should run:
# 
# `pip install pandas`
# 
# To import a library in the code, you should run:
# 
# ```python
# import pandas as pd
# ```
# 
# Then, Pandas can be accessed by **pd**
# 
# #### 2.2 Data analysis with Pandas
# 
# Now that we are familiar with the names and objectives of the additional libraries, we will perform a review of data problem solving through Python. In particular, the goal of this section is to build an effective predictive model, which will take us through the following 3 key stages:
# 
# - Exploratory analysis
# - Cleaning and debugging
# - Predictive model building
# 
# ##### 2.2.1 Exploratory analysis
# 
# For this stage of the process, we will use the Pandas library. In particular, we will use it to read a dataset and perform an exploratory analysis.
# Pandas has a very informative documentation in this [link](https://pandas.pydata.org/docs/user_guide/index.html#user-guide). You can look for any function to see its definition and some examples.

# %%
# Importing pandas library
import pandas as pd

# %% [markdown]
# Pandas works with two main data structures: **DataFrames** and **Series**, which are the basic data models
# 
# - *Series* can be understood as a one-dimensional labeled/indexed array. If it is labeled, it has similar behavior to a Python built-in dictionary. If it is indexed, it has similar behavior to a Python built-in list. Individual elements of this Series can be accessed through these labels or indexes.
# 
# - *DataFrame* is similar to an Excel sheet, it has column names that refer to them and it has rows, which can be accessed by using row numbers (or indexes). DataFrames are collection of series, it means, a Series could be a column or a row.
# 
# Now, we will use for dataset of bank credit information as example. It can be found in the file train.csv. To import it, just use the `read_csv()` function:

# %%
# NOTE: We will use pathlib just to control file paths between UNIX and Windows
from pathlib import Path

# Folder which contains the data
data_folder = Path('data')

# Reading an external dataset in csv
df = pd.read_csv(data_folder/'train.csv')

# Showing a sample of the first 10 rows of the database
df.head(10)

# %% [markdown]
# When a DataFrame is created from an external file (like csv), pandas assume only one data type for each column. It means, if we have only one text value in a column, the entire column will be not numeric. To check this, DataFrames has the `dtypes` attribute which provides the types for each column. If something is not as expected, we can check the format our data and include information about this format in the `read_csv()` function. In the oputput, 'object' means any other complex data as text or above. therefore, here we can check if data is numeric or not.

# %%
# Showing a Serie with all dtypes conteined in the DataFrame
df.dtypes

# %% [markdown]
# The `describe()` method provides the count, mean, variance, minimum, quartiles and maximum of all numeric data.

# %%
# Getting statistics for numerical values
df.describe()

# %% [markdown]
# As mentioned above, in the DataFrame some columns are not numeric (e.g. Property_Area, Credit_History, etc.). In these situations it is better to use the `value_counts()` method on the desired column. This method counts the total occurrences of each value in the column. In pandas, we use the same syntax of dicts to access to columns and values. It means, `df['Property_Area']` corresponds to the column 'Property_Area'.

# %%
df['Property_Area'].value_counts()

# %% [markdown]
# Looking the information present in the describe table:
# 
# - LoanAmount has (614-592) 22 missing values
# - Loan_Amount_Term has (614-600) 14 missing values
# - Credit_History has (614-564) 50 missing values
# - We can also observe that about 84% of the applicants have a credit history (the mean of the Credit_History field is 0.84).
# 
# *What should we do with these issues?* (see later...)
# 
# **A.- Data distribution analysis** 
# 
# Now that we are familiar with the basic characteristics of the data, let us study the distribution of some of its variables. Let us start with the numerical variables `ApplicantIncome` and `LoanAmount`, in particular, with the histogram of `ApplicantIncome` using the following command:

# %%
df['ApplicantIncome'].hist(bins=50)

# %% [markdown]
# Here we note that there are some extreme values. This is also the reason why 50 _bins_ are required to clearly represent the distribution.
# Next, we will review Box Plots to understand the distributions:

# %%
df.boxplot(column = 'ApplicantIncome')

# %% [markdown]
# This plot indicates the presence of extreme values more clearly than the histogram. This can be attributed to income disparity in society. Part of this may be driven by the fact that we are looking at people with different levels of education (see the original DataFrame).

# %%
df.boxplot(column='ApplicantIncome', by = 'Education')

# %% [markdown]
# We can see that there are no substantial differences between the average income of graduates and non-graduates. But there are a larger number of graduates with very high incomes, which seem to be the outliers.

# %% [markdown]
# ### <span style="color:skyblue">Exercise 4: Data distribution analysis</span> 
# 
# Build an histogram and a boxplot for the variable `LoanAmount`. Try with different number of bins to chose what is the best to visualize

# %%
# Exercise 4
df['LoanAmount'].hist(bins = 20)
df['LoanAmount'].hist(bins = 50)
df['LoanAmount'].hist(bins = 100)

# %% [markdown]
# I think the best bin count is 50, beacuse it allows for detail and learning the distribution shape without adding to much noise or oversimplifying

# %%
df.boxplot(column='LoanAmount')

# %%
df.boxplot(column='LoanAmount', by='Education')

# %% [markdown]
# Again there are outliers. In order to facilitate subsequent predictive modeling, both `ApplicantIncome` and `LoanAmount` require a certain amount of data cleaning (extreme values are difficult to predict). `LoanAmount` also has incomplete and also extreme values, while `ApplicantIncome` has some extreme values, which require a deeper understanding. We will continue with the analysis of these variables later. Next we will review the analysis of categorical variables.

# %% [markdown]
# **B.- Categorical variables analysis** 
# 
# Now that we know the distributions for `ApplicantIncome` and `LoanIncome`, let us analyze the categorical variables in more detail. We will use theory from Excel pivot tables and cross tabulation. It is important to note that here loan status has been coded as **Y** for **yes** and **N** for **no**. Therefore, if we consider Y as 1 ans N as 0, the mean represents the probability of obtaining a loan.

# %%
temp1 = df['Credit_History'].value_counts(ascending=True)
print('Frequency table for credit history:')
print(temp1)

# %% [markdown]
# Now we will use two advance functionalities of pandas, this two operations come from functional programming.
# 
# - *lambda*: Lambda is a way to code a function in a variable. It means, the final value comes from apply a function on a certain input.<br>
# For example:
# ```python
#         f = lambda x: x+3 # This is the same as the mathematical function f(x)=x+3
#         f(10)             # If we apply the lambda, we expect an input, and then apply the function
#         >>> 13
# ```
# - *pandas map*: It is used to re-assign the values of a Serie based on a logic. In the next cell we use map to assign 1 to Ys and 0 to Ns.

# %%
temp2 = df.pivot_table(values='Loan_Status',index=['Credit_History'],aggfunc = lambda x: x.map({'Y':1,'N':0}).mean())
print('Probability of obtaining a loan, based on the existence of credit history:')
print(temp2)

# %% [markdown]
# These same tables can be displayed as a bar chart using the *matplotlib* library with the following code.

# %%
import matplotlib.pyplot as plt

ax1 = temp1.plot(kind='bar')
ax1.set_xlabel('Credit_History')
ax1.set_ylabel('Count of Applicants')
ax1.set_title("Applicants by Credit_History")


ax2 = temp2.plot(kind = 'bar')
ax2.set_xlabel('Credit_History')
ax2.set_ylabel('Probability of getting loan')
ax2.set_title("Probability of getting loan by credit history")

plt.show()

# %% [markdown]
# This shows that the chances of obtaining a loan are eight times higher if the applicant has a valid credit history.<br>
# 
# We have just seen how we can do an exploratory analysis in Python using Pandas, which gave us relevant information that will be used in the next stage.
# 
# ##### 2.2.2 Cleaning and debugging
# 
# As we explore the data, we find some problems in the data, which need to be solved before they are ready to build a model. Here are some of the problems we are already aware of:
# 
# * Missing values on some variables.
# * When looking at the distributions, we saw that ApplicantIncome and `LoanAmount` seemed to contain extreme values.
# 
# In addition to these problems with the numeric fields, we should also look at the non-numeric fields, i.e., `Gender`, `Property Area`, `Married`, `Education`, and `Dependents` to see if they contain useful or incomplete information.
# 
# **A.- Missing values verification** 
# 
# Let's take a look at the missing values in all variables:

# %%
df.apply(lambda x: sum(x.isnull()),axis=0) 

# %% [markdown]
# Although missing values are not very high in number, many variables have them and each of them must be estimated and aggregated in the data. It is important to note that missing values may not always be NaN or null. Going back to our open question, for instance How to complete missing values in `LoanAmount`?
# 
# There are numerous ways to fill in the missing values of the loan amount, the simplest being the elimination of rows of missing data. However, a lot of information is often lost. Therefore, replacement by the mean is often the first replacement to try, which can be done using the following code:

# %%
df['LoanAmount2'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())

# %% [markdown]
# We can take another approach through the following process. First, let's look at the Box Plot to see if there is a trend:

# %%
df.boxplot(column='LoanAmount', by = ['Education','Self_Employed'])

# %% [markdown]
# It is possible to see some variation in the median loan amount for each group and this can be used to fill in missing values. But first, we must make sure that each of the `Self_Employed` and `Education` variables should have no missing values. Let's look at the frequency table:

# %%
df['Self_Employed'].value_counts()

# %% [markdown]
# As approximately 86% of the values are "No", it is safe to fill in the missing values as "No", as there is a high probability of success. This can be done using the following code:

# %%
df['Self_Employed'] = df['Self_Employed'].fillna('No')

# %% [markdown]
# Now, we create a pivot table, which provides us with average values for all single value groups of characteristics `Self_Employed` and `Education`. Next, we define a function, which returns the values of these cells and applies it to fill in the missing values of the loan amount:

# %%
import numpy as np

table = df.pivot_table(values='LoanAmount', index='Self_Employed' ,columns='Education', aggfunc='median')
print(table)

# %%
df[df['LoanAmount'].isnull()]

# %%
def fage(x):
    return table.loc[x['Self_Employed'],x['Education']]

df[df['LoanAmount'].isnull()].apply(fage, axis=1)

df['LoanAmount'] = df['LoanAmount'].fillna(df[df['LoanAmount'].isnull()].apply(fage, axis=1))
table.plot(kind='bar')
plt.show()

# %% [markdown]
# ### <span style="color:skyblue">Exercise 5: Managing missing values</span> 
# 
# Apply the strategy used to manage missing values of `LoanAmount` on `CreditHistory`

# %%
# Exercise 5
df.apply(lambda x: sum(x.isnull()),axis=0) 


# %%
df['CreditHistory2'] = df['Credit_History'].fillna(df['Credit_History'].mean())

# %% [markdown]
# Let's see if there is a trend on Credit_Hisotry if we look at it from an Education perspective

# %%
df.boxplot(column='Credit_History', by = ['Education','Self_Employed'])

# %% [markdown]
# There is no trend variation depending on education, therefore it would be correct to substitute the values for the mean.

# %% [markdown]
# **B.- Extreme values verification** 
# 
# Let's look at LoanAmount first. Since the extreme values are surely not due to an error, it is feasible that some people apply for high loan-to-value loans due to specific needs. So, instead of treating them as outliers, let's try a logarithmic transformation to nullify their effect:

# %%
# Original distribution
df['LoanAmount'].hist(bins=50)

# %%
# Log of Loan amount
df['LoanAmount_log'] = np.log(df['LoanAmount'])
df['LoanAmount_log'].hist(bins=50)

# %% [markdown]
# Now the distribution looks much closer to a normal (preferable for many predictive models) and the effect of outliers has decreased significantly.
# 
# Now, regarding `ApplicantIncome`, an intuition may be that some applicants have a lower income, but have strong endorsements. Therefore, it might be a good idea to combine both incomes as total income and take a transformation of this value:

# %%
# Original distribution
df['ApplicantIncome'].hist(bins=20) 

# %%
df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']
df['TotalIncome_log'] = np.log(df['TotalIncome'])
df['TotalIncome_log'].hist(bins=20) 
plt.show()


