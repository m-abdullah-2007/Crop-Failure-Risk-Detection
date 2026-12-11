## 3. K-Nearest Neighbours

The KNN stores the training data and classifies a new sample by a majority vote of its K nearest neighbors.

We implemented it with NumPy. For Euclidean distance, we use matrix multiplication to compute squared distances efficiently. For Manhattan distance, we use broadcasting in small chunks to reduce memory usage. We use `argpartition` to find the nearest neighbors. The at-risk class wins ties because missing an at-risk season is worse than having a false alarm.

Features are standardized using training statistics so that rainfall and pesticides do not dominate the distance.

We tested K = 1, 3, 5, 7, 11 and 15 on 2000 test samples. Manhattan with K = 5 achieved the best F1-score (0.8531) and recall (0.8557).