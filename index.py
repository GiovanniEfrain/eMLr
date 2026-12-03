#import asyncio

import pandas as pd

import ModelRegression as mr
import NonRegression  as nr

def Main():

    try:

        df = pd.read_csv("C:/Users/efrai/VSCodeProjects/eMLr/Data/FuelConsumptionCo2.csv")        
        dfNon = pd.read_csv("C:/Users/efrai/VSCodeProjects/eMLr/Data/china_gdp.csv")
        dfKNN = pd.read_csv("C:/Users/efrai/VSCodeProjects/eMLr/Data/teleCust1000t.csv")
        dfTree = pd.read_csv("C:/Users/efrai/VSCodeProjects/eMLr/Data/drug200.csv")
        
        df.head()
        df.describe() 

        command = 1
        
        # mr.mLinearRegression(df) # Error Index -->  module 'ModelRegression' has no attribute 'mLinearRegression'
        # mr.mPolynomialRegression(df)
        
        #match command:
        #    case 1: mr.mLinearRegression(df)
        #    case 2: mr.mPolynomialRegression(df)
        #    case _: print("Unknown command")

        nr.NonRegression(dfNon) # Last value plot Error Index -->  'ValueError' object has no attribute '__annotations__'

    except Exception as e:
        print("Error Index --> ", e)


if __name__ == "__main__":
    Main()

#asyncio.run(Main())