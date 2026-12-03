import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import scipy.optimize as curve_fit

def NonRegressionTypes():
    
    try: 
        
        x = np.arange(-5.0, 5.0, 0.1, dtype=float)

        y = 2 * (x) + 3
        y_noise = 2 * np.random.normal(size = x.size)
        ydata = y + y_noise

        plt.plot(x, ydata, 'bo')
        plt.plot(x, y, 'r')
        plt.ylabel('Dependent Variable')
        plt.xlabel('Independent Variable')
        plt.show()

        #y = 1 * (x ** 3) + 1 * (x ** 2) + 1 (x) + 3
        y = x**3 + x**2 + x + 3
        y_noise = 20 * np.random.normal(size = x.size)
        ydata = y + y_noise
        
        plt.plot(x, ydata, 'bo')
        plt.plot(x,y, 'r')
        plt.plot('Dependent Variable')
        plt.plot('Indepent Variable')
        plt.show()

        # ---------------------------------------Cuadratic 

        y = np.power(x,2)
        y_noise = 2 * np.random.normal(size = x.size)
        ydata = y + y_noise

        plt.plot(x, ydata,  'bo')
        plt.plot(x,y, 'r') 
        plt.ylabel('Dependent Variable')
        plt.xlabel('Independent Variable')
        plt.show()    
        
        # --------------------------------------Exponencial

        Y = np.exp(x)

        plt.plot(x, Y)
        plt.ylabel('Dependent Variable')
        plt.xlabel('Independent Variable')
        plt.show()

        # --------------------------------------Logaritmic 

        Y = np.log(x)
        plt.plot(x, Y)
        plt.ylabel('Dependent Variable')
        plt.xlabel('Independent Variable')  
        plt.show()

        # --------------------------------------Sigmoid

        Y = 1-4 / (1 + np.power(3, x-2))
        plt.plot(x, Y)
        plt.ylabel('Dependent Variable')
        plt.xlabel('Independent Variable')
        plt.show()  

    except Exception as e:
        print("Error", e.__annotations__)    

def NonRegression(df: pd.DataFrame):
    try:
        pass

        plt.figure(figsize=(10, 6))
        x_data, y_data = (df['Year'], df['Value'].values)
        plt.title("Non Linear Regression")
        plt.plot(x_data, y_data, 'ro')
        plt.ylabel('GDP-')
        plt.xlabel('Year')
        plt.show()

        # Choosing a model 
        X = np.arange(-5.0, 5.0, 0.1)
        Y = 1.0 / (1.0 + np.exp(-X))
        plt.plot(X, Y)
        plt.title("Sigmoid Function")
        plt.ylabel('Dependent Variable')
        plt.xlabel('Independent Variable')
        plt.show()

        beta_1 = 0.10
        beta_2 = 1990.0

        Y_pred = sigmoid(X, beta_1, beta_2)
        plt.plot(x_data, Y_pred * 10000.0)
        plt.plot(x_data, y_data, 'ro')

        # NORMILIZE data
        xdata = x_data / max(x_data)
        ydata = y_data / max(y_data)

        popr, pcov = curve_fit(sigmoid, xdata, ydata)
        print(" beta_1 = %f, beta_2 = %f" % (popr[0], popr[1]))

        # linspace 
        x = np.linspace(1960, 2015, 55)
        x = x / max(x)
        y = sigmoid(x, *popr)

        plt.figure(figsize=(10, 6))
        plt.title("Non Linear Regression")
        plt.plot(xdata, ydata, 'ro', label='data')
        plt.plot(x, y, linewidth=3.0, label='fit')
        plt.legend(loc='best')
        plt.ylabel('GDP')
        plt.xlabel('Year')
        plt.show()
        
    except Exception as e:
        print("Error Non-Regression: ", e)

def sigmoid(x, beta_1, beta_2):
    try:
        y = 1 / (1 + np.exp(-beta_1 * (x - beta_2)))
        return y
    except Exception as e:
        print("Error Sigmoid Fun: ", e)