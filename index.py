#import asyncio

import traceback

import pandas as pd

from Classification.Knn import mKnnClasification
from Classification.LogisticRegression import mLogisticRegression

from Classification.Tree import mTree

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
    
        # mKnnClasification(dfKnn) # OK     
        # mTree(dfTree) # PNG LIBRARIES LACK 

        # mr.mLinearRegression(df)    
        # mr.mlPolynomialRegression(df)
        
        # nr.NonRegression(dfNon) # ONE Error 
        # mLogisticRegression(dfBool) # Listo 
 
        # Clustoring --------------------------------------------------------------------

        

    except IndexError as e:
        print("Error Index --> ", e)
        traceback.print_exec()

if __name__ == "__main__":
    Main()

#asyncio.run(Main())