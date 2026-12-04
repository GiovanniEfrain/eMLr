
from inspect import Traceback

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt

from sklearn import preprocessing
from sklearn.metrics import jaccard_score, log_loss, classification_report, confusion_matrix  
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split

import itertools

def mLogisticRegression(df: pd.DataFrame):
    try:

        # Data 
        cdf = df[['tenure', 'age', 'address', 'income', 'ed', 'employ', 'equip','callcard', 'wireless', 'churn' ]]
        cdf['churn'] = cdf['churn'].astype('int')
        cdf.head()

        X = np.asarray(cdf[['tenure', 'age', 'address', 'income', 'ed', 'employ', 'equip']])
        y = np.asarray(cdf['churn'])

        # Train/Test Dataset 
        X = preprocessing.StandardScaler().fit(X).transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=4)
        print('Train set:', X_train.shape, y_train.shape)
        print('Test set:', X_test.shape, y_test.shape)

        # Modeling 
        LR = LogisticRegression(C=0.01, solver='liblinear').fit(X_train, y_train)        

        yhat = LR.predict(X_test)
        yhat

        yhat_proba = LR.predict_proba(X_test)
        yhat_proba 

        print("yHAT ", yhat)

        # ------------------------------------- Evaluation 
        
        # Jaccard index
        jaccard_score(y_test, yhat, pos_label=0)

        # F1 Score  -  Confusion matrix
        
        # Log loss
        log_loss(y_test, yhat)


        # No--  
        cnf_matrix = confusion_matrix(y_test, yhat, labels=[1,0])
        np.set_printoptions(precision = 2)
        # Plot non-normalized
        plt.figure()
        plot_confusion_matrix(cnf_matrix, classes=['churn=1', 'churn=0'], normalize=False, title='Confusion matrix')

    except IndexError as e:
        print("Error in Logistic Regression ", e.__annotations__)
        Traceback.print_exec()

def plot_confusion_matrix(
        cm, classes, 
        normalize=False, 
        title='Confusion matrix', 
        cmap=plt.cm.Blues
):

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')
    print('cm ----> ', cm)

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2
    for i, j in itertools.product( range(cm.shape[0]), range(cm.shape[1]) ):
        plt.text(j, i, format(cm[i,j], fmt),
            horizontalalignment = "center",
            color = "white" if cm[i,j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True Label')
    plt.xlabel('Predicted label')
    plt.show()
