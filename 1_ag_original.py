import pandas as pd 
import numpy as np  
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics import f1_score, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.metrics import ConfusionMatrixDisplay
from autogluon.tabular import TabularPredictor
import sklearn.metrics
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from umap import UMAP
from pycaret.classification import *
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import ModelCheckpoint
import shutil
from ForestDiffusion import ForestDiffusionModel as ForestFlowModel
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.models import load_model
from tabgan.sampler import OriginalGenerator, GANGenerator, ForestDiffusionGenerator

import warnings
warnings.filterwarnings(action='ignore')


train = pd.read_csv('/home/vvhoang/ICS/AML/IEC 60870-5-104 datasets/dataset/dataset/tests_custom_120/iec104_custom_script_train_final.csv')
test = pd.read_csv('/home/vvhoang/ICS/AML/IEC 60870-5-104 datasets/dataset/dataset/tests_custom_120/iec104_custom_script_test_final.csv')

X_train = train.drop(['Label'], axis=1)
y_train = train['Label']
X_test = test.drop(['Label'], axis=1)
y_test = test['Label']
label_encoder = LabelEncoder()

y_test = label_encoder.fit_transform(y_test).astype(np.float32)
y_test = pd.Series(y_test)
y_train = label_encoder.fit_transform(y_train).astype(np.float32)
y_train = pd.Series(y_train)


X_train_autogluon = X_train
X_train_autogluon['label'] = y_train
X_test_autogluon = X_test
X_test_autogluon['label'] = y_test


# Train Autogluon
save_path = 'ag_original' 
predictor = TabularPredictor(path=save_path, label="label").fit(X_train_autogluon, num_gpus=1, verbosity=2)

# Load Autogluon
predictor = TabularPredictor.load("ag_original/")
preds = predictor.predict(X_test)
performance = predictor.evaluate_predictions(y_true=y_test, y_pred = preds, auxiliary_metrics=True)

ldb = predictor.leaderboard(X_test_autogluon)
print(ldb) 
print(performance)

