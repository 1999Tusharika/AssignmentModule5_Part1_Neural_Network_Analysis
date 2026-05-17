# Customer Churn Neural Network Analysis

## Project Overview
This project builds and analyzes a feed-forward neural network to predict **customer churn** using a structured dataset. The goal is not only to train a predictive model but also to demonstrate how neural networks learn through forward pass, loss calculation, backpropagation, and parameter updates.

---


## Dataset
- **File**: 'customer_churn_nn.csv'
- **Target Column**: 'churn' (1 = churned, 0 = retained)
- **Features**:
    - **Categorical**: 'region', 'plan_type', 'contract_type', 'payment_method'
    - **Numerical**: tenure, charges, login days, tickets, delays, data usage, satisfaction, complaint recency, discounts, referrals
    - **Identifier**: 'customer_id' (excluded from training)

---


## Approach & Steps
### 1. Dataset Understanding
- Checked dataset shape, faeture types, and missing values.
- Generated statistical summaries for numerical features.
- Visualized churn distribution to assess class imbalance.

### 2. Data Preprocessing
- Dropped 'customer_id'.
- One-hot encoded categorical variables.
- Scaled numerical features using 'StandardScaler'.
- Split dataset into **80% training** and **20% testing** sets with stratification.

### 3. Model Building
- Constructed a feed-forward neural network using **TensorFlow/Keras**:
    - Input Layer: matches feature count
    - Hidden Layers: ReLU activation
    - Output Layer: Sigmoid activation for binary classification
- Loss Function: Binary Crossentropy
- Optimizer: Adam

### 4. Training & Evaluation
- Trained for multiple epochs with batch size 32.
- Evaluated using accuracy, loss curves, and confusion matrix.
- Compared training vs validation performance to detect overfitiing/underfitting.

### 5. Hyperparameter Experimentation
Ran three experiments varying:
- Number of hidden layers 
- Neurons per layer
- Learning rate 
- Epochs

| Config | Hidden Layers | Neurons |  LR   | Epochs | Accuracy |
|--------|---------------|---------|-------|--------|----------|
|  A     |     1         |  32     | 0.001 |  50    |  ~82%    |
|  B     |     2         | 64-32   | 0.001 |  100   |  ~85%    |
|  C     |     3         | 32-16   |  0.01 |  50    |  ~78%    |

---


## Results & Observations
-  **Weights & Biases**: Learned patterns in data; biases shift activation thresholds.
- **Activation Functions**: Introduced non-linearity, enabling complex decision boundaries.
- **Learning Rate**:
    - Too high: unstable training, overshooting minima.
    - Too low: slow convergence.
- **Model Behavior**:
    - Configuration B achieved the best balance between accuracy and stability.
    - Some signs of mild overfitting at higher epochs (train accuracy > test accuracy).
- **Final Accuracy**: ~85% on test set with tuned hyperparameters.

---
