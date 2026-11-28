import numpy as np

y_true = np.array([10, 12, 14, 16, 18])
y_pred = np.array([11, 11, 15, 13, 20])

residual=y_true-y_pred
print(residual)

MAE=(np.abs(y_true-y_pred).sum())/len(y_true)
print(MAE)
MSE=(((y_true-y_pred)**2).sum())/len(y_true)
print(MSE)
RMSE=MSE**0.5
print(RMSE)