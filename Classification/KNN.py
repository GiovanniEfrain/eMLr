import traceback

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics, preprocessing
from sklearn.model_selection import train_test_split

from sklearn.neighbors import KNeighborsClassifier

def mKnnClasification(df: pd.DataFrame):
    
    try:

        # DATA ANALYTICS 
        count = df['custcat'].value_counts()
        print("count", count)

        df.hist(column='income', bins=50)
        df.columns

        # FEATURE   
        X = df[[ 'region', 'tenure', 'age', 'marital', 'address', 'income', 'ed', 'employ', 'retire', 'gender', 'reside' ]].values
        X[0:5]

        y = df['custcat'].values
        y[0:5]

        # NORMILIZE 
        X = preprocessing.StandardScaler().fit(X).transform(X.astype(float))
        X[0:5]

        # TRAIN TEST SPLIT 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 4)
        print("Train Set", X_train.shape, y_train.shape)
        print("Test Set", X_test.shape, y_test.shape)

        # Classification 
        k = 4
        neigh = KNeighborsClassifier(n_neighbors = k).fit(X_train,y_train)
        neigh

        yhat = neigh.predict(X_test)
        yhat[0:5]

        # Accuracy Evaluation 
        print(" Train set Accuracy", metrics.accuracy_score(y_train, neigh.predict(X_train) ))
        print(" Test set Accuracy", metrics.accuracy_score(y_test, yhat) )

        # The others Neighbors 

        Ks = 10 

        mean_acc = np.zeros((Ks-1))
        std_acc = np.zeros((Ks-1))

        for n in range(1, Ks): 
            neigh = KNeighborsClassifier(n_neighbors= n).fit(X_train, y_train)
            yhat = neigh.predict(X_test)
            mean_acc[n-1] = metrics.accuracy_score(y_test, yhat)

            std_acc[n-1] = np.std(yhat==y_test)/np.sqrt(yhat.shape[0])

        mean_acc

        plt.plot( range(1, Ks), mean_acc, 'g' )
        plt.fill_between( range(1, Ks), mean_acc - 1 * std_acc, mean_acc + 1 * std_acc , alpha=0.10 )
        plt.fill_between( range(1, Ks), mean_acc - 3 * std_acc, mean_acc + 3 * std_acc, alpha=0.10, color='green')
        plt.legend( ('Accuracy', '+/- 1xstd', '+/- 3xstd') )
        plt.ylabel('Accuracy')
        plt.xlabel('Number of neigbors K')
        plt.tight_layout()
        plt.show()    

        print( "The best accuracy was with", mean_acc.max(), "with k=", mean_acc.argmax()+1) 

    except IndexError as e:
        print("Error in KNN ", e.add_note)
        traceback.print_exc()