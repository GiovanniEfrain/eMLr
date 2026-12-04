import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import linear_model
from sklearn.preprocessing import PolynomialFeatures

def showHistogram(cdf):
        try:
            cdf.hist()
            plt.show()
        except Exception as e:
            print("Error Chart: ", e)
    
def mLinearRegression(df):

        try:

            cdf = df[ ['ENGINESIZE', 'CYLINDERS', 'FUELCONSUMPTION_COMB','CO2EMISSIONS'] ].copy()     

            showHistogram(cdf)

            plt.scatter(cdf.FUELCONSUMPTION_COMB, cdf.CO2EMISSIONS, color='blue')           
            plt.xlabel("FUELCONSUMPTION_COMB")
            plt.ylabel("Emission")
            plt.show()

            plt.scatter(cdf.ENGINESIZE, cdf.CO2EMISSIONS, color='blue')
            plt.xlabel("Engine size")
            plt.ylabel("Emission")
            plt.show()

            plt.scatter(cdf.CYLINDERS, cdf.CO2EMISSIONS, color='blue')
            plt.xlabel("Cylinders")
            plt.ylabel("Emission") 
            plt.show()

            msk = np.random.rand(len(cdf)) < 0.8
            train = cdf[msk]
            test = cdf[~msk]

            regr = linear_model.LinearRegression()
            train_x = np.asanyarray(train[['ENGINESIZE']])
            train_y = np.asanyarray(train[['CO2EMISSIONS']])
            regr.fit(train_x, train_y)

            print('Coefficients:', regr.coef_)
            print('Intercept: ', regr.intercept_)

            plt.scatter(train.ENGINESIZE, train.CO2EMISSIONS, color='blue')
            plt.plot(train_x, regr.coef_[0][0]*train_x + regr.intercept_[0], '-r')
            plt.xlabel("Engine size")
            plt.ylabel("Emission")
            plt.show()        

            #test_x = np.asanyarray(test[['ENGINESIZE']])
            #test_y = np.asanyarray(test[['CO2EMISSIONS']])
            #test_y_ = regr.predict(test_x)

            # print("Mean absolute error: %.2f" % np.mean(np.absolute(test_y_ - test_y)))
            # print("Residual sum of squares (MSE): %.2f" % np.mean((test_y_ - test_y) ** 2))
            # print("R2-score: %.2f" % r2_score(test_y , test_y_) )

        except IndexError as e:
            print("Exeption Linear Regression: ", e)
            traceback.print_exc()

def mlPolynomialRegression(df):
        try:
            
            cdf = df[ ['ENGINESIZE', 'CYLINDERS', 'FUELCONSUMPTION_COMB','CO2EMISSIONS'] ].copy()     

            plt.scatter(cdf.ENGINESIZE, cdf.CO2EMISSIONS, color='red')
            plt.xlabel("Engine size")
            plt.ylabel("Emission")
            plt.show()

            # Train & Test Dataset
            msk = np.random.rand( len(df)) < 0.8
            train = cdf[msk]
            test = cdf[~msk]

            train_x = np.asanyarray(train[['ENGINESIZE']])
            train_y = np.asanyarray(train[['CO2EMISSIONS']])

            train_x = np.asanyarray(test[['ENGINESIZE']])
            train_y = np.asanyarray(test[['CO2EMISSIONS']])

            poly = PolynomialFeatures(degree = 2)
            train_x_poly = poly.fit_transform(train_x)
            train_x_poly

            clf = linear_model.LinearRegression()
            train_y_ = clf.fit(train_x_poly, train_y)

            #Coefficients
            print('Coefficients: ', clf.coef_)
            print('Intercept: ', clf.intercept_)

            plt.scatter(train.ENGINESIZE, train.CO2EMISSIONS, color='red')
            xx = np.arange(0.0, 10.0, 0.1)
            yy = clf.intercept_[0] + clf.coef_[0][1] * xx + clf.coef_[0][2] * np.power(xx, 2)
            plt.plot(xx, yy, '-r')
            plt.xlabel("Engine size")
            plt.ylabel("Emission")
            plt.show()

            # Evaluation
            #test_x_poly = poly.transform(test_x)
            #test_y_ = clf.predict(test_x_poly)

            #print("Mean absolute error: %.2f" % np.mean(np.absolute(test_y_ - test_y )) )
            #print("Residual sum of squares (MSE): %.2f" % np.mean(( test_y_ - test_y ) ** 2) )
            #print("R2-score: %.2f" r2_score(test_y, test_y_) )

        except IndexError as e:
            print("Error Multiple Regression: ", e.__annotations__)
            traceback.print_exc()    
