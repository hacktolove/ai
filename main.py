import numpy as np


# Features: [size in sqft, number of bedrooms, age of house]
X = np.array([
    [1400, 3, 20],
    [1600, 3, 15],
    [1700, 4, 10],
    [1875, 4, 5],
    [1100, 2, 30]
])

# Target: Price in $1000s
Y = np.array([
    [245],
    [312],
    [279],
    [308],
    [199]
])

W = np.random.randn(3,1) * 0.01
b = np.array([[0.0]])  # float to avoid dtype errors
lr = 1e-7
losses = []
W_history = []
b_history = []

# Training loop
for i in range(100):
    Y_pred = X @ W + b
    loss = np.mean((Y - Y_pred)**2)
    losses.append(loss)
    
    # Save weights for visualization (not important for training)
    W_history.append(W.copy())
    b_history.append(b.copy())
    
    # Gradients
    dW = (2/len(X)) * (X.T @ (Y_pred - Y))
    db = (2/len(X)) * np.sum(Y_pred - Y)
    
    # Update
    W -= lr*dW
    b -= lr*db

print(np.mean(np.array([1,2,3])))
# print("Trained Weights:\n", W)
# print("Trained Bias:\n", b)
