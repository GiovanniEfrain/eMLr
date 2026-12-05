

from inspect import Traceback

from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from sklearn.cluster import KMeans, k_means
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler


def mKmeans():
    try:    

        np.random.seed(0)   
        X, y = make_blobs(n_samples=5000, centers=[ [4,4], [-2,3], [1,1] ], cluster_std=0.9 )
        plt.scatter(X[:, 0], X[:,1], marker='.')
        plt.show()

        # Kmenas 

        K_means = KMeans(init = "k-means++", n_cluster=4, n_init = 12 )
        K_means.fit(X)

        K_means_labels = k_means.labels_ 
        print(" K-means lables ", K_means_labels)

        K_means_cluster_centers = K_means.cluster_centers_
        print(" Kmeans Custer Centers  ", K_means_cluster_centers) 

        fig = plt.plot.figure(figsize=(6,4))
        colors = plt.cm.Spectral(np.linspace(0, 1, len(set(K_means_labels) )))

        ax = fig.add_subplot(1,1,1)

        for k, col in zip(range(len( [ [4,4], [-2,-1], [1,1] ] )), colors):
            # List of data points i nthe clusters  
            my_members = (K_means_labels == k)
            # Define the centriod, or cluster center 
            cluster_center = K_means_cluster_centers[k]
            # Plots the datapoints wiht color col
            ax.plot( X[my_members, 0], X[my_members, 1], 'w', markerfaacecolor=col, marker='.')
            # Plots the centroids wiht spicific color, but with a darker 
            ax.plot(cluster_center[0], cluster_center[1], 'o', markerfacecolor=col, markeredcolor='k', markersize=6 )

        ax.set_title('K-Means')
        ax.set_xticks(())
        ax.set_yticks(())
        ax.show()

        #------------------------------------------------

        df = cust_df.drop('Address', axis=1)
        df.head()

        X = df.values[:,1:]
        X = np.nan_to_num(X)
        
        Clus_dataSet = StandardScaler().fit_transform(X)
        print(" Clus_dataset", Clus_dataSet)

        clusterNum = 3
        k_means = KMeans(init="k-means++", n_clusters = clusterNum, n_init = 12)
        k_means.fit(X)
        labels = k_means.labels_
        print(labels)

        # Insigths 

        df['Clus_km'] = labels 
        df.head(5)

        df.groupby('Clus_km').mean()

        area = np.pi * ( X[:, 1]**2 )

        plt.scatter( X[:, 0], X[:,3], s=area, c=labels.astype(np.float), alpha=0.5)
        plt.xlabel('Age', fontsize=18)
        plt.ylabel('Income', fontsize=16)

        plt.show()

        fig = plt.figure(1, figsize=(8,6) )
        plt.clf()
        ax = Axes3D(fig, rect=[0,0, 0.95, 1], elev=48, azim=134 )

        plt.cla()

        ax.set_xlabel('Education')
        ax.set_ylabel('Age')
        ax.set_zlabel('Income')

        ax.scatter( X[:,1], X[:,0], X[:,3], c= labels.astype(np.float)) 
        ax.show()


    except IndexError as e:
        print(" Error index ", e)
        Traceback.print_exec()