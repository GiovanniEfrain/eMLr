

import traceback

from sklearn import metrics, preprocessing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz


def mTree(df): 
    try:

        X = df[['Age','Sex','BP','Cholesterol', 'Na_to_K']].values        

        le_sex = preprocessing.LabelEncoder()
        le_sex.fit(['F','M'])

        X[:,1] = le_sex.transform(X[:,1])
        print("transform", X[:,1])

        le_BP = preprocessing.LabelEncoder()
        le_BP.fit(['LOW', 'NORMAL', 'HIGH'])
        X[:, 2] = le_BP.transform(X[:,2])

        le_Chol = preprocessing.LabelEncoder()
        le_Chol.fit(['NORMAL', 'HIGH'])
        X[:,3] = le_Chol.transform(X[:,3])

        print("X[0,5]", X[0:5])

        y = df['Drug']
        y[0:5]

        X_trainset, X_testset, y_trainset, y_testset = train_test_split(X, y, test_size=0.3, random_state=3)

        # Modeling TREE       

        # Entropy 
        drugTree = DecisionTreeClassifier(criterion="entropy", max_depth=4)
        print("Default parameters", drugTree)

        # Fit 
        drugTree.fit(X_trainset, y_trainset)

        predTree = drugTree.predict(X_testset)
        print(" Prediccion tree -> ", predTree [0:5])
        print(" Test y ->>> ", y_testset [0:5])

        print(" DecisionTree's Accuracy: ", metrics.accuracy_score(y_testset, predTree) )

        export_graphviz(drugTree, out_file='tree.dot', filled=True, feature_names=['Age', 'Sex', 'BP', 'Cholesterol', 'Na_to_K'])
        # !dot -Tpng tree.dot -o tree.png

    except KeyError as e:
        print(" ERROR TREE ", e)
        traceback.print_exec()
