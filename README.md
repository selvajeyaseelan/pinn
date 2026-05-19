How GRoupKFold CV works:

The model workflow begins by loading the experimental stress–strain data, filtering the strain range, and applying a logarithmic transformation to strain rate (log_sr) to better capture nonlinear relationships across orders of magnitude. A manual train–test split is then performed by holding out specific temperature and strain-rate conditions as a completely unseen final test set, ensuring an unbiased evaluation of real-world generalization. The remaining training data is grouped by experimental condition (temperature, strain_rate) using GroupKFold cross-validation to prevent data leakage, ensuring that all samples from the same condition remain entirely within either the training or validation fold. If there are N experimental groups and n_splits = k, the groups are deterministically divided into k folds, where in each iteration approximately N/k groups are used as validation groups and the remaining groups are used for training; every group appears exactly once in validation and k−1 times in training. A machine learning pipeline consisting of PolynomialFeatures, StandardScaler, and LinearRegression is evaluated using GridSearchCV, which tests multiple polynomial degrees and computes cross-validation RMSE across the GroupKFold splits to identify the model complexity that generalizes best to unseen conditions. A separate complexity-curve analysis is then performed to visualize training RMSE versus cross-validation RMSE across polynomial degrees for diagnosing underfitting and overfitting behavior; this step is purely diagnostic and does not contribute to final model training. After the optimal polynomial degree is selected, the final model is retrained on the entire training dataset using the best hyperparameters and is finally evaluated on the untouched test conditions using metrics such as R², MAE, and RMSE.

https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html


https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold

![alt text](image.png)

<u>**Why is there a large gap between Random Forest CV RMSE and Training RMSE**</u>


There is aa significant gap between the Train RMSE (very low) and CV RMSE (much higher). This occurs for two primary reasons in this specific use case:

Inherent Memorization of Trees (Overfitting):
Random Forest is an ensemble of decision trees. By nature, deep decision trees have extremely low bias and can perfectly carve out decision boundaries to fit the exact points in the training set. Even with regularization parameters (like min_samples_split or max_depth), Random Forests usually memorize the training data quite well. Therefore, predicting on the exact data they trained on yields a heavily artificially deflated Train RMSE.

GroupKFold vs. Tree Extrapolation Limits (The Bigger Issue):
Your code intentionally uses GroupKFold across unique [Temperature, Strain Rate] conditions. This means during Cross Validation, the model is asked to predict the stress-strain behavior of an entirely unseen physical test condition.

Tree-based models are purely interpolative—meaning they can only average the results of the "nearest" data points they saw in training. They fundamentally cannot extrapolate curves smoothly outside the exact numeric domain they learned. When the model encounters a T and SR it has never seen, it falls back on flat averages from the closest leaves in the tree, creating larger errors (a high CV RMSE). The model fails to cleanly generalize the underlying physics compared to something like a polynomial regression.


<u>**Why the Code Produces Different Results on Different RunsEven though you included tf.random.set_seed(42) and np.random.seed(42)**</u>



 TensorFlow operates with multiple sources of non-determinism, particularly when executing operations on multi-threaded CPUs or GPUs.The primary reasons your metrics vary across runs include:GPU/CPU Parallelism (Non-Deterministic Floating-Point Reductions): By default, TensorFlow executes parallel reduction operations (like summing up gradients across a batch) in an un-ordered manner to maximize speed. Because floating-point addition is not perfectly associative ($A + B + C \neq C + B + A$ in computer arithmetic due to rounding), changing the order of calculations introduces micro-variations. These micro-variations alter the gradients slightly, leading the optimizer down a different path during training.Keras 3 / TensorFlow 2.x Environment Variables: Modern versions of TensorFlow require explicit environment variable flags to force the system to select deterministic hardware algorithms, disabling non-deterministic optimization paths entirely.