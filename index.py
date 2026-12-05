#import asyncio

import traceback

import pandas as pd

from Classification.Knn import mKnnClasification
from Classification.LogisticRegression import mLogisticRegression

from Classification.Tree import mTree

from Clustering.Hierachical import mHierichical
from Clustering.KMeans import mKmeans
from Clustering.dbscan import mDbscan
import ModelRegression as mr
import NonRegression  as nr


def Main():

    try:

        df = pd.read_csv("C:/Users/efrai/VSCodeProjects/eMLr/Data/FuelConsumptionCo2.csv")        
        dfNon = pd.read_csv("C:/Users/efrai/VSCodeProjects/eMLr/Data/china_gdp.csv") #
        dfBool = pd.read_csv("C:/Users/efrai/VSCodeProjects/eMLr/Data/ChurnData.csv") #
        dfKnn = pd.read_csv("C:/Users/efrai/VSCodeProjects/eMLr/Data/teleCust1000t.csv")
        dfTree = pd.read_csv("C:/Users/efrai/VSCodeProjects/eMLr/Data/drug200.csv")
        
        df.head()
        df.describe() 

        # ----------------------------------  Classification 

        # mKnnClasification(dfKnn) # OK     
        # mTree(dfTree) # PNG LIBRARIES LACK --- txt FIle  LIbririe with Conda  
        # mLogisticRegression(dfBool) # Listo 

        # smv ------ > 

        # ----------------------------------- Regression / Non (example)

        # mr.mLinearRegression(df)    
        # mr.mlPolynomialRegression(df)
        
        # nr.NonRegression(dfNon) # ONE Error 
 
        # Clustoring --------------------------------------------------------------------
        
        # Kmenas 
        #        mKmeans() # ---- >  Data 2nd plot  ---> mc. 
        
        # Hierichical 
        mHierichical() # 2nd data ----> Volver a revisar   

        # dbscan
        mDbscan() # Revisar Continuamente  ---> Apartado  (Examen)  

    except IndexError as e:
        print("Error Index --> ", e)
        traceback.print_exec()

if __name__ == "__main__":
    Main()

#asyncio.run(Main())