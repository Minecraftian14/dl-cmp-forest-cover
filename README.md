## 0. Deep Learning for Forest Cover Type Classification

A comparative study of deep learning models for multi-class classification.
Implements a DNN and compares effect of different hyperparameters including activation functions, optimizers,
regularization techniques, and batch sizes.

Dataset: Forest Cover Type Dataset. Classify geographical patches into one of 7 distinct forest cover types (e.g.,
Spruce/Fir, Lodgepole Pine).

## 1. Exploratory Data Analysis (EDA)

* Loaded and inspected the Forest Cover Type dataset (581,012 samples, 54 features, 7 classes).
* Checked for missing values (confirmed 0 missing).
* Analyzed descriptive statistics of the dataset.
* Visualized the distribution of the target variable (Cover_Type).
* ![Distribution of Forest Cover Types bar chart](figures/Distribution%20of%20Forest%20Cover%20Types.png)

## 2. Data Preparation

* Split data into training, validation, and test sets.
* Applied `StandardScaler` to normalize the first 10 continuous features.
* Converted data into PyTorch Tensors and created `TensorDataset` and `DataLoader` objects.
* ![Dummy model decision boundary contour plot](figures/Model%20Sanity.png)

## 3. Models Evaluated

* **Softmax Regression** (0 hidden layers).
* **Multi-Layer Perceptrons (MLP)** with 1 and 2 hidden layers.
* Evaluated variations in **Activation Functions**: Sigmoid, ReLU.
* Evaluated variations in **Optimizers**: SGD (Normal), Adam.
* Evaluated variations in **Regularization**: None, L1, L2.
* Evaluated variations in **Training Strategy**: Stochastic, Mini Batch (various sizes), Batch.

## 4. Model Evaluation

* Used **CrossEntropyLoss** and **Accuracy** as primary metrics.
* Tracked **Training Time** and computational efficiency.
* Compared the effect of Batch Size on time, loss, and iterations.
* ![Training Report curves for single epoch stochastic run](figures/Report%200-sigm-stoc-norm-none.png)
* ![Total Time, Loss, and Iterations per Second vs Batch Size plots](figures/Effect%20of%20Batch%20Size.png)
* Analyzed the effect of Learning Rate on validation loss.
* ![Effect of Learning Rate validation loss curves](figures/Effect%20of%20Learning%20Rate.png)
* ![Training Report curves for Adam optimizer run](figures/Report%202-relu-mb4096-adam-3.png)
* Conducted a Grid Search over hyperparameters (Layers, Activations, Loaders, Optimizers, Regularization).
* ![Variation over different Hyperparameters line plots](figures/Effects%20against%200-sigm-stoc-norm-none.png)
* Performed correlation analysis between hyperparameters and metrics.
* ![Correlation matrix heatmaps with colorbars](figures/Corr%20on%20all%20hyps%20and%20metrs.png)
* ![Detailed Variation plots for val_loss across hyperparameters](figures/Effects%20against%202-relu-mb2048-adam-none.png)
* ![Detailed Variation plots comparing Train vs Test metrics across hyperparameters](figures/Effects%20against%202-sigm-mb2048-adam-none.png)

## 5. Final Results

* **Best Model Configuration**:
    * Hidden Layers: 2
    * Activation: Sigmoid
    * Data Loader: Mini Batch 2048
    * Optimizer: Adam
    * Regularization: L2
    * Learning Rate: 0.01
    * ![Best Model Decision Boundary contour plot](figures/Report%202-sigm-mb2048-adam-0.png)
* **Outcomes**:
    * Total Training Time: 360.55 seconds (10 Epochs).
    * Final Train Accuracy: ~90.1% (0.900699).
    * Final Train Loss: ~0.22.
* ![Final Model Training Report: Train/Val Loss and Accuracy curves](figures/Variations%20with%20tr.png)