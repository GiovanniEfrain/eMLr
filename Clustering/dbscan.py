import traceback

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

def mDbscan(): 

    try:

        X, y = createDataPoints( [ [ 4,3 ], [ 2,-1 ], [ -1,4 ] ], 1500, 0.5 )

        epsilon = 0.3 
        minimumSamples = 7

        db = DBSCAN(eps = epsilon, min_samples = minimumSamples ).fit(X)
        
        labels = db.labels_
        labels

        # Labels booleans from DB
        core_samples_mask = np.zeros_like(db.labels_, dttype = 'bool')
        core_samples_mask[db.core_sample_indices_ ] =  True 
        core_samples_mask 

        # Number of clusters 
        n_cluster = len(set(labels) - ( 1 if -1 in labels else 0 ) )
        n_cluster 

        unique_labels = set(labels)
        unique_labels

        


        pass 
    except IndexError as e:
        print("")
        traceback.print_exec()       



def createDataPoints(centroidLocation, numSamples, clusterDesviation):
    try: 

        X, y = make_blobs( n_samples = '', centers = centroidLocation, cluster_std = clusterDesviation )
        X = StandardScaler().fit_transform(X)
        return X, y
    
    except IndexError as e:
        print("  ")    


