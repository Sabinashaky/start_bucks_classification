import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay)#* for multiline
pd.set_option('display.max_columns', None)
%matplotlib inline
df = pd.read_csv('/content/Starbucks-sales.csv')
print(df.shape)
df.head()
df.head(10)
print("Missing values per Column:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
df['date_of_transaction']
df['date_of_transaction'] = pd.to_datetime(df['date_of_transaction'], format = '%m/%d/%Y')
df['date_of_transaction']
df['time_of_transaction'] = pd.to_datetime(df['time_of_transaction'], format = '%H:%M:%S')
df["day"] = df["date_of_transaction"].dt.day
df["year"] = df["date_of_transaction"].dt.year
df["hour"] = df["time_of_transaction"].dt.hour
df["weekday"] = df["date_of_transaction"].dt.dayofweek
df["revenue"] = df["quantity"] * df["unit_price"]
