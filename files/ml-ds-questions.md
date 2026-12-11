# Data Science and Machine Learning Interview Guide

> A practical question bank for interviews, from statistics fundamentals to production machine learning systems.

## How to use this guide

- Start with the **Foundations** section if you are preparing for junior or entry-level roles.
- Practice the **Core ML** questions when revising algorithms, metrics, and model development.
- Use the **Advanced** section for senior and applied-ML interviews.
- When answering, explain the trade-offs, assumptions, and a concrete example rather than reciting definitions.

## Table of contents

- [Statistics and probability](#statistics-and-probability)
- [Data preparation](#data-preparation)
- [Regression](#regression)
- [Classification and evaluation](#classification-and-evaluation)
- [Trees and ensemble methods](#trees-and-ensemble-methods)
- [Clustering and recommendation systems](#clustering-and-recommendation-systems)
- [Model selection and production ML](#model-selection-and-production-ml)
- [Advanced data science interview questions](#advanced-data-science-interview-questions)
- [A/B testing](#ab-testing)

## Statistics and probability

### Q1. What is the difference between statistical modeling and machine learning?

**Statistical modeling** emphasizes estimating relationships in data, testing hypotheses, quantifying uncertainty, and interpreting coefficients. It usually assumes a data-generating process.

**Machine learning** emphasizes predictive performance on unseen data and often uses flexible algorithms with less emphasis on interpretability or explicit parameter inference.

The approaches overlap significantly. For example, a generalized linear model is both a statistical model and a supervised-learning method. A good interview answer can state: use statistical modeling when inference and uncertainty are primary; use machine learning when prediction and generalization are primary.

---

### Q. What is selection Bias?
Selection bias occurs when the sampling or selection process makes the study sample systematically different from the target population. Examples include using only volunteers, training a model on successful applications, or excluding users who churned. The effect is not merely random sampling error: it can bias estimates and model predictions even with a large sample.

---

### Q. Probability vs Likelihood [(here)](https://medium.com/swlh/probability-vs-likelihood-cdac534bf523)
  - Probability is used to finding the chance of occurrence of a particular situation, whereas Likelihood is used to generally maximizing the chances of a particular situation to occur.
  - [What is the difference between “likelihood” and “probability”?](https://stats.stackexchange.com/questions/2641/what-is-the-difference-between-likelihood-and-probability)

---

### Q. Types of Distribution [(here)](https://www.analyticsvidhya.com/blog/2017/09/6-probability-distributions-data-science/)
- **Discrete:** Bernoulli, binomial, Poisson, geometric, and categorical distributions.
- **Continuous:** Normal, log-normal, exponential, gamma, and uniform distributions.
- **Heavy-tailed:** Student's t and Pareto distributions.

Choose a distribution based on the data-generating process and the support of the variable. Count data often fits Poisson or negative binomial distributions; proportions may fit binomial or beta distributions; positive waiting times may fit exponential or Weibull distributions.

---

### Q. What is normal distribution
The normal (Gaussian) distribution is symmetric and bell-shaped, defined by mean $\mu$ and variance $\sigma^2$. Its probability density is:

$$
f(x)=\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2}
$$

Approximately 68%, 95%, and 99.7% of observations fall within 1, 2, and 3 standard deviations of the mean, respectively. "Normal" does not mean every variable should be normally distributed; it is most important for inference, residual diagnostics, and central-limit-based reasoning.

---

### Q. Bayes' theorem [(here)](https://stackoverflow.com/questions/10059594/a-simple-explanation-of-naive-bayes-classification)
  - Independent Events
  - Dependent Events
  -   - conditional Probability  :: P(A|B) = P(A∩B)/P(B)
					<br>OR</br>
			                          P(B|A) = P(B∩A)/P(A)	
  - Bayes' theorem: $P(A|B)=P(B|A)P(A)/P(B)$	<br>
		   P(A|B) = Posterior Probability <br>
		   P(B|A) = Likelihood <br>
		   P(A) = Prior probability <br>
		   P(B) = Marginal Probability
---	

### Q. Covariance Vs Correlation
  - **Covariance** - indicates the direction of the linear relationship between variable
  - **Correlation** - measures both the strength and direction of the linear relationship between two variables
  - correlation values are standardized whereas, covariance values are not
  - Covariance is affected by the change in scale, i.e. if all the value of one variable is multiplied by a constant and all the value of another variable are multiplied, by a similar or different constant, then the covariance is changed. As against this, correlation is not influenced by the change in scale.
  - Correlation is dimensionless, i.e. it is a unit-free measure of the relationship between variables. Unlike covariance, where the value is obtained by the product of the units of the two variables.
---

### Q. Different correlation coefficient's and their significance? Which one to use when?
  - **Pearson Correlation Coefficient** - The Pearson (product-moment) correlation coefficient is a measure of the linear relationship between two features
  - **Spearman Correlation Coefficient** - The Spearman correlation coefficient between two features is the Pearson correlation coefficient between their rank values. It’s calculated the same way as the Pearson correlation coefficient but takes into account their ranks instead of their values.
  - **Kendall Correlation Coefficient** - Let’s start again by considering two n-tuples, x and y. Each of the x-y pairs (x₁, y₁), (x₂, y₂), … is a single observation. A pair of observations (xᵢ, yᵢ) and (xⱼ, yⱼ), where i < j, will be one of three things:
	- concordant if either (xᵢ > xⱼ and yᵢ > yⱼ) or (xᵢ < xⱼ and yᵢ < yⱼ)
	- discordant if either (xᵢ < xⱼ and yᵢ > yⱼ) or (xᵢ > xⱼ and yᵢ < yⱼ)
	- neither if there’s a tie in x (xᵢ = xⱼ) or a tie in y (yᵢ = yⱼ)
	
The Kendall correlation coefficient compares the number of concordant and discordant pairs of data. This coefficient is based on the difference in the counts of concordant and discordant pairs relative to the number of x-y pairs. 

**Reference**
- [Clearly explained: Pearson V/S Spearman Correlation Coefficient](https://towardsdatascience.com/clearly-explained-pearson-v-s-spearman-correlation-coefficient-ada2f473b8#:~:text=What%20is%20a%20monotonic%20relationship,the%20other%20variable%20value%20decreases.)
- [How to choose between Pearson and Spearman correlation?](https://stats.stackexchange.com/questions/8071/how-to-choose-between-pearson-and-spearman-correlation)
- [Comparison of Pearson and Spearman correlation coefficients](https://www.analyticsvidhya.com/blog/2021/03/comparison-of-pearson-and-spearman-correlation-coefficients/#:~:text=Pearson%20correlation%3A%20Pearson%20correlation%20evaluates,rather%20than%20the%20raw%20data.)
- [Kendall Rank Correlation Explained](https://towardsdatascience.com/kendall-rank-correlation-explained-dee01d99c535#:~:text=Kendall%20rank%20correlation%20(non%2Dparametric)%20is%20an%20alternative%20to,and%20has%20many%20tied%20ranks.)

---

### Q. How pearson correlation coefficent works for categorical data?
By doing one-hot encoding/encoding of categorical variables (then they will be converted to numeric form)
	
---

### Q. How to check correlation for Categorical features?

#### <ins>Correlation Between Continuous & Categorical Features</ins>
 - **Case 1:** When an Independent Variable Only Has Two Values - If a categorical variable only has two values (i.e. true/false), then we can convert it into a numeric datatype (0 and 1). Since it becomes a numeric variable, we can find out the correlation using the dataframe.corr() function.
 - **Case 2:** When an independent categorical variable has more than two groups - use ANOVA or a general linear model to compare group means.

**Links:**
 - [Find Correlation Between Categorical and Continuous Variables](https://dzone.com/articles/correlation-between-categorical-and-continuous-var-1#:~:text=Point%20Biserial%20Correlation,corr()%20function.)
 - [Correlation Between Continuous & Categorical Variables](http://www.ce.memphis.edu/7012/L17_CategoricalVariableAssociation.pdf)
 - [How to quantify relationship between categorical and continuous variables](https://edvancer.in/DESCRIPTIVE+STATISTICS+FOR+DATA+SCIENCE-2)
 - [Correlation between a nominal (IV) and a continuous (DV) variable](https://stats.stackexchange.com/questions/119835/correlation-between-a-nominal-iv-and-a-continuous-dv-variable/124618#124618)
 - [How to measure the correlation between a numeric and a categorical variable](https://thinkingneuron.com/how-to-measure-the-correlation-between-a-numeric-and-a-categorical-variable-in-python/)
 - [The Search for Categorical Correlation](https://towardsdatascience.com/the-search-for-categorical-correlation-a1cf7f1888c9)


#### <ins>Correlation b/w categorical variables</ins>
For checking correlation between 2 categorical vaiables use "Chi-Square test" or ' Crammer's V'

**Links:**
 - [How to get correlation between two categorical variable and a categorical variable and continuous variable?](https://datascience.stackexchange.com/questions/893/how-to-get-correlation-between-two-categorical-variable-and-a-categorical-variab)
 - [The Search for Categorical Correlation](https://towardsdatascience.com/the-search-for-categorical-correlation-a1cf7f1888c9)

 - **One-Sample proportion Test** - For One categorical variable
 - **Chi-square Test** - For two categorical variables
 - **T-Test** - One continuous variable or two-continuous variables
 - **T-test** - one categorical(having 2 categories) and one continuous variable
 - **ANOVA Test** - one or more categorical variables (more than two groups) and one continuous outcome

---

### Q. Difference between Z-test, T-test and F-test
  - [Statistical Tests — When to use Which ?](https://towardsdatascience.com/statistical-tests-when-to-use-which-704557554740)
  - [Hypothesis testing; z test, t-test. f-test](https://www.slideshare.net/shakehandwithlife/hypothesis-testing-z-test-ttest-ftest)
---

### Q. Techniques of Outlier Detection
 - Elliptic Envelope [(here)](https://towardsdatascience.com/two-outlier-detection-techniques-you-should-know-in-2021-1454bef89331)
 - IQR Based Detection [(here)](https://towardsdatascience.com/two-outlier-detection-techniques-you-should-know-in-2021-1454bef89331)
 - Using Mahalanobis Distance - [Multivariate Outlier Detection in Python](https://towardsdatascience.com/multivariate-outlier-detection-in-python-e946cfc843b3)

---

### Q. Missing Values Imputation
 - Do Nothing
 - Imputation Using (Mean/Median) Values
 - Imputation Using (Most Frequent) or (Zero/Constant) Values
 - Imputation Using k-NN
 - Imputation Using Multivariate Imputation by Chained Equation (MICE)
   - **Assumption** - Data should be missing at Random (MAR)
   - **Advantages** - Accurate
   - **Disadvantages** - Slow, memory intensive
 - Imputation Using Deep Learning (Datawig)

---

### Q. When to use mean and median Imputation?
1. If a variable is normally distributed, the mean, median, and mode, are approximately the same. Therefore, replacing missing values by the mean and the median are equivalent. 
2. If the variable is skewed, the mean is biased by the values at the far end of the distribution. Therefore, the median is a better representation of the majority of the values in the variable.

---

### Q. How does SMOTE work? [(here)](https://towardsdatascience.com/5-smote-techniques-for-oversampling-your-imbalance-data-b8155bdbe2b5#:~:text=SMOTE%20works%20by%20utilizing%20a,randomly%20selected%20k%2Dnearest%20neighbor.)
SMOTE (Synthetic Minority Oversampling Technique) creates synthetic minority-class examples. For a minority sample, it selects a neighbor in feature space, interpolates between the two samples, and repeats with randomly chosen interpolation weights.

Use it only for training, and validate or tune it within cross-validation to avoid leakage. SMOTE can be harmful for sparse, noisy, or mixed categorical data. Class weighting or undersampling may be simpler alternatives.

---

### Q. Techniques for features or variable selection
 - **Univariate Selection** - Statistical tests can be used to select those features that have the strongest relationship with the output variable.  For example the **ANOVA F-value** method is appropriate for numerical inputs and categorical data, as we see in the Pima dataset. This can be used via the **f_classif()** function in  **SelectKBest** class of scikit-learn library library that can be used with a suite of different statistical tests to select a specific number of features.
 - **Recursive Feature Elimination** - The Recursive Feature Elimination (or RFE) works by recursively removing attributes and building a model on those attributes that remain.It uses the model accuracy to identify which attributes (and combination of attributes) contribute the most to predicting the target attribute.
 - **Principal Component Analysis** - Principal Component Analysis (or PCA) uses linear algebra to transform the dataset into a compressed form.
 - **Feature Importance** - Bagged decision trees like Random Forest and Extra Trees can be used to estimate the importance of features.

---

### Q. Dimensionality Reduction algorithms
 - Principal Component Analysis(PCA)
 - Singular Value Decomposition(SVD)
 - Linear Discriminant Analysis(LDA)
 - Independent Component Analysis(ICA)
 - Multi dimensional scaling(MDS)
 - Isomap Embedding
 - Locally Linear Embedding
 - Modified Locally Linear Embedding
 - t-distributed stochastic neighbour embedding(t-SNE)

**Reference**
- [PCA vs LDA vs T-SNE — Let’s Understand the difference between them!](https://medium.com/analytics-vidhya/pca-vs-lda-vs-t-sne-lets-understand-the-difference-between-them-22fa6b9be9d0)

---

### Q. Is there any basis to decide the train and test split ratio?
There is no universally optimal ratio. Common splits include 70/30 or 80/20 for small and medium datasets, with held-out test data large enough to estimate performance reliably. For very large datasets, 90/10 or 95/5 can still provide a sufficiently large test set. Use group or time-based splitting where appropriate, and reserve data before fitting preprocessors. Cross-validation is usually preferred when data are limited.

---

### Q. Linear Regression parameters definition
 - **Standard Error** - It measures the variability in the estimate of the coefficients. A lower value of standard error is good but it is somewhat relative to the value of coefficients.
 - **t-value** - It is the ratio of the estimated coefficients to the standard deviation of the estimated coefficients. It measures whethr or not the coefficient for this variable is meaningful for the model.
 - **p-value** - p-value indicates the probability of an event/result occured randomly. Lower p-value indicates the result was unlikely to have occured by chance alone/randomly. We will define some significance level(alpha=0.05 or 0.01) to check for p-value
 
 p-value < 0.05, we will reject the null hypothesis(as we have less evidence or the chance to occur)
 
 p-value > 0.05 fail to reject the null hypothesis
 - **R-squared** - A measure of the proportion of variance in the outcome explained by the fitted model. R-squared never decreases when predictors are added, even if they are unrelated to the outcome.

 **Adjusted R-squared** penalizes unnecessary predictor variables and can decrease when an added variable does not improve the model enough.

---

### Q. Linear Regression assumptions
 - **Linear Relationship** - check by residual vs fitted value plots
 - **No auto-correlation** - Durbin-Watson Test, value lie between 0 and 4, DW=2 no auto-correlation
 - **No Multicollinearity** - calculate correlation and VIF
 - **Multivariate Normality** - check by plotting Histogram and Q-Q plot, Normality can be checked with Kolmogorov-Smirnov test(KS), when data is not normally distributive a non-linear transformation log(x), √x, x² might fix the issue
 - **Homoscedasticity** - Error terms(or residual) are equal across the regression line. Residual Vs fitted values plot (Funner shape pattern)

---

### Q. Can we use Linear Regression for classification problem?
Linear regression can output numbers for a binary target, but it is not a good classification model: predictions are unbounded and are not calibrated probabilities. The regression line may produce values below 0 or above 1, and equal changes in the feature do not correspond to equal changes in class probability. Logistic regression or a discriminant model is the standard choice for binary classification.

---

### Q. Why do we take sum of square in Linear Regression?
Squared residuals make errors positive, penalize larger errors more heavily, and give an analytically convenient differentiable objective. Minimizing

$$
L(\beta)=\sum_i(y_i-x_i^\top\beta)^2
$$

is also the maximum-likelihood estimate of a linear model with independent, identically distributed Gaussian errors. Squared loss is sensitive to outliers; MAE or robust regression may be preferable when large errors are common.

---

### Q. What’s the Difference Between RMSE and RMSLE (Evaluation metrics for Linear Regression)? [(here)](https://medium.com/analytics-vidhya/root-mean-square-log-error-rmse-vs-rmlse-935c6cc1802a)
Using **RMSLE** as an evaluation metric has the following characteristics:
 - Robustness to the effect of the outliers
 - Calculates Relative Error
 - Biased Penalty (RMSLE incurs a larger penalty for the underestimation of the Actual variable than the Overestimation)

---

### Q. MAPE vs. sMAPE

#### <ins>Mean Absolute Percentage Error (MAPE)</ins>

#### Advantages
-   Expressed as a percentage, which is scale-independent and can be used for comparing forecasts on different scales. We should remember though that the values of MAPE may exceed 100%.
-   Easy to explain to stakeholders.

#### Shortcomings
-   MAPE takes undefined values when there are zero values for the actuals, which can happen in, for example, demand forecasting. Additionally, it takes extreme values when the actuals are very close to zero.
-   MAPE is asymmetric and it puts a heavier penalty on negative errors (when forecasts are higher than actuals) than on positive errors. This is caused by the fact that the percentage error cannot exceed 100% for forecasts that are too low. While there is no upper limit for the forecasts which are too high. As a result,  <mark>MAPE will favor models that under-forecast rather than over-forecast</mark>.
-   MAPE assumes that the unit of measurement of the variable has a meaningful zero value. So while forecasting demand and using MAPE makes sense, it does not when forecasting temperature expressed on the Celsius scale (and not only that one), as the temperature has an arbitrary zero point.
-   MAPE is not everywhere differentiable, which can result in problems while using it as the optimization criterion.

#### <ins>symmetric Mean Absolute Percentage Error (sMAPE)</ins>

#### Advantages
-   Expressed as a percentage.
-   Fixes the shortcoming of the original MAPE — it has both the lower (0%) and the upper (200%) bounds.

#### Shortcomings
-   Unstable when both the true value and the forecast are very close to zero. When it happens, we will deal with division by a number very close to zero.
-   sMAPE can take negative values, so the interpretation of an “absolute percentage error” can be misleading.
-   The range of 0% to 200% is not that intuitive to interpret, hence often the division by the 2 in the denominator of the sMAPE formula is omitted.
-   Whenever the actual value or the forecast has the value is 0, sMAPE will automatically hit the upper boundary value.
-   Same assumptions as the MAPE regarding the meaningful zero value.
-   While fixing the asymmetry of boundlessness, sMAPE introduces another kind of delicate asymmetry caused by the denominator of the formula. Imagine two cases. In the first one, we have A = 100 and F = 120. The sMAPE is 18.2%. Now a very similar case, in which we have A = 100 and F = 80. Here we come out with the sMAPE of 22.2%.

#### <ins>References</ins>
- [Choosing the correct error metric: MAPE vs. sMAPE](https://towardsdatascience.com/choosing-the-correct-error-metric-mape-vs-smape-5328dec53fac)
- [Forecast KPIs: RMSE, MAE, MAPE & Bias](https://towardsdatascience.com/forecast-kpi-rmse-mae-mape-bias-cdc5703d242d)

---

### Q. Difference betweence correlation and collinearity
**Correlation** - How two values are moving with each other and their direction

**Collinearity** - When two variables are so highly correlated that they explain each other (to the point that you can predict the one variable with the other), then we have collinearity (or multicollinearity).

---

### Q. If two variables are correlated, How to decide which one to remove?
Do not remove one just because two features are correlated. First consider the target and the modeling goal:

- Remove the feature that is harder or less reliable to measure at prediction time.
- Remove the redundant feature that carries less task-specific predictive information.
- Prefer domain knowledge and temporal availability over a purely numerical rule.
- Use nested cross-validation or permutation importance to compare alternatives.
- For interpretability, remove one feature to improve stability; for prediction, regularized models can handle correlated features.

When predictors are nearly identical, use VIF and correlation with the target as diagnostics, not as automatic deletion rules.

---

### Q. How does Variance Inflation Factor(VIF) Work?
Regress each of the independent varables w.r.t rest of the independent variables in the model and calculate the R2 for each. Using R2 we can calculate the VIF of each variable i.e. VIF=1/(1-R2). Higher R2 value of independent variable corresponds to the high correlation, means the variable need to be removed.

---

### Q. Effect of Multicollinearity
Moderate multicollinearity may not be problematic. However, severe multicollinearity is a problem because it can increase the variance of the coefficient estimates and make the estimates very sensitive to minor changes in the model. The result is that the coefficient estimates are unstable and difficult to interpret. Multicollinearity saps the statistical power of the analysis, can cause the coefficients to switch signs, and makes it more difficult to specify the correct model.

---

### Q. What are Eigenvalues and Eigenvectors? [(here)](https://medium.com/fintechexplained/what-are-eigenvalues-and-eigenvectors-a-must-know-concept-for-machine-learning-80d0fd330e47#:~:text=Eigenvectors%20and%20eigenvalues%20revolve%20around,to%20represent%20a%20large%20matrix.)
For a square matrix $A$, an eigenvector $v$ is a nonzero direction that $A$ stretches or compresses without changing direction:

$$
Av=\lambda v
$$

$\lambda$ is the corresponding eigenvalue. Eigenvectors identify principal directions of a transformation; eigenvalues indicate how much variance or magnitude is associated with those directions. PCA uses the eigenvectors of the covariance or correlation matrix and ranks them by eigenvalue.

---

### Q. What is PCA?
Principal Component Analysis, or PCA, is a dimensionality-reduction method that is often used to reduce the dimensionality of large data sets, by transforming a large set of variables into a smaller one that still contains most of the information in the large set.

---

### Q. How does Principal Component Analysis(PCA) works? [(here)](https://builtin.com/data-science/step-step-explanation-principal-component-analysis)
  - Standardization - standardize the range of the continuous initial variables so that each one of them contributes equally to the analysis.
  - Covariance Matrix computation - to understand how the variables of the input data set are varying from the mean with respect to each other, or in other words, to see if there is any relationship between them. Because sometimes, variables are highly correlated in such a way that they contain redundant information. So, in order to identify these correlations, we compute the covariance matrix.
  - Compute the Eigenvectors and Eigenvalues of the covariance matrix to identify the principal components
  - Feature vector
  - Recast the data along the principal component axes
  - [How to Calculate Principal Component Analysis (PCA) from Scratch in Python](https://machinelearningmastery.com/calculate-principal-component-analysis-scratch-python/)

---

### Q. Mathematics of Eigenvalues and Eigen vectors
  - A- XI (Where A is the matrix, X Is lambda, I is identity matrix)
  - take the determinent of A-XI i.e. det(A-XI) = 0
  - Solve of lambda, which wich will give the Eigen values
  - Using Eigen values get the Eigen vector (having unit length)

---

### Q. How does PCA handle multicollinearity?
PCA replaces correlated variables with principal components that are orthogonal in the sample covariance space. Regressing or modeling with these components removes linear redundancy among the component predictors, but PCA does not remove target-irrelevant information or make the original coefficients interpretable.

---

### Q. Why are principal components orthogonal to each other?
The covariance matrix of standardized data is symmetric. Its eigenvectors can be chosen as orthogonal, and an eigenvalue decomposition gives these orthogonal directions. Orthogonality means the sample covariance between principal components is zero (apart from numerical tolerance).

---

### Q. Difference between PCA and Random Forest for feature selection.
PCA is an unsupervised dimensionality-reduction technique. It creates orthogonal linear combinations of features and does not use the target; transformed components are often harder to interpret.

Random Forest feature selection or importance is supervised and estimates how much each original feature contributes to predictive performance. It does not create new features and is interpreted with caution because correlated features can split importance between one another. Use PCA when compression is the goal, and Random Forest importance or permutation importance when preserving interpretable original variables is important.

---

### Q. How can we overcome Overfitting in a Regression Model?**
  - Reduce the model complexity
  - Regularization
    - **Ridge Regression(L2 Regularization)**
      - It shrinks the parameters, therefore it is mostly used to prevent multicollinearity.
      - It reduces the model complexity by coefficient shrinkage.
    - **Lasso Regression(L1 Regularization)**
      - It is generally used when we have more number of features, because it automatically does feature selection.

---

### Q. How to prevent overfitting [(here)](https://elitedatascience.com/overfitting-in-machine-learning)
   - Cross-validation
   - Train with more data
   - Remove features
   - Early stopping
   - Regularization
   - Ensembling

---

### Q. How to explain gain and lift to business person?
Rank records by model score and divide them into equal-sized groups from highest to lowest. In top decile 1, for example:

- **Lift** compares the response rate in that decile with the overall response rate. Lift of 3 means the top decile contains 3 times as many responders as a random decile.
- **Cumulative gain** is the percentage of all actual responders captured by targeting a given top-ranked percentage of customers.

Example: if 20% of customers targeted captures 50% of all responders, gain is 50% and lift is $50/20=2.5$.

---

### Q. How you will define Precision
Precision is the fraction of predicted positives that are actually positive:

$$
\text{Precision}=\frac{TP}{TP+FP}
$$

Use it when false positives are costly, such as spam filtering or fraudulent-transaction alerts. It does not measure false negatives. Recall is more appropriate when missing positives is costly.

---

### Q. How to handle class imbalance problem?
  - Get more data
  - Try different performance matrix
    - Confusion Matrix
    - Precision
    - Recall
    - F1-Score
    - Kappa
    - Area Under ROC curve
  - Data Resampling
    - Undersampling
    - Oversampling
  - Generate synthetic data
  - Use different algorithms for classification
  - Try Penalized models
    - penalized-SVM
    - penalized LDA
  - Try different techniques
    - Anomaly detection
    - Change detection

---

### Q. What are the shortcomings of ROC AUC curve?**
  - https://www.kaggle.com/lct14558/imbalanced-data-why-you-should-not-use-roc-curve
  - https://stats.stackexchange.com/questions/193138/roc-curve-drawbacks

---

### Q. Why to take Precision-Recall harmonic mean and not an arithmetic mean to calculate F1-Score?

This is because harmonic mean punishes extreme values more.
Let's consider an example, Binary classification with results - **Precision:0**, **Recall:1**

 - Here, if we take the **arithmetic mean**, we get 0.5. It is clear
   that the above result comes from a **dumb classifier** which just
   ignores the input and just predicts one of the classes as output.
 - Now, if we were to take HM, we will get 0 which is accurate as this model is useless for all purposes.

---

### Q. Why **"log loss"** as evaluation metrics not **"Mean squared error"** for Logistic Regression? [(here)](https://towardsdatascience.com/why-not-mse-as-a-loss-function-for-logistic-regression-589816b5e03c)
Log loss directly penalizes incorrect probabilistic predictions and encourages calibrated probabilities:

$$
L=-\frac1n\sum_i[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
$$

It becomes very large when the model assigns high confidence to the wrong class. MSE can also optimize logistic-regression parameters, but it is less sensitive to probability calibration and can create harder optimization behavior in some implementations. Log loss is the proper probabilistic objective for binary likelihood.

---

### Q. When to use Logistic Regression vs SVM? or Differences between Logistic Regression and SVM**
  - Logistic loss diverges faster than hinge loss. So, in general, it will be more sensitive to outliers.
  - Logistic loss does not go to zero even if the point is classified sufficiently confidently. This might lead to minor degradation in accuracy.
  - SVM try to maximize the margin between the closest support vectors while LR the posterior class probability. Thus, SVM find a solution which is as fare as possible for the two categories while LR has not this property.
  - LR is more sensitive to outliers than SVM because the cost function of LR diverges faster than those of SVM.
  - Logistic Regression produces probabilistic values while SVM produces 1 or 0. So in a few words LR makes not absolute prediction and it does not assume data is enough to give a final decision. This maybe be good property when what we want is an estimation or we do not have high confidence into data.
  
  > **_Note:_**
  - SVM tries to find the widest possible separating margin, while Logistic Regression optimizes the log likelihood function, with probabilities modeled by the sigmoid function.
  - SVM extends by using kernel tricks, transforming datasets into rich features space, so that complex problems can be still dealt with in the same “linear” fashion in the lifted hyper space.

---

### Q. Logistic Regression Vs GLM 
Logistic Regression is the special case of GLM with  `distribution type=Bernoulli` and `LinkFunction=Logit`. Below are the various linear models we can run by changing the **distribution type** and **LinkFunction**

|Distribution Type    	  | LinkFunction | PredictFactor | ComponentModel     |
|-------------------------|--------------|---------------|--------------------|
|Normal                   | Identity     | Continuous    | Linear Regression  |
|Normal                   | Identity     | Categorical   | Anal. of Variance  |
|Normal                   | Identity     | Mixed         | Anal. of Covariance|
|Bernoulli                | Logit        | Mixed         | Logistic Regression|
|Poisson                  | Log          | Categorical   | Log-linear         |
|Poisson                  | Log          | Mixed         | Poisson Regression |
|Gamma(Positive ontinuous)| Log          | Mixed         | Gamma Regression   |

---

### Q. Working of multiclass classification
For $K$ classes, a model predicts either probabilities or scores for each class:

- **One-vs-rest (OvR):** fit one binary classifier per class and choose the highest score.
- **Softmax regression:** fit one shared model with $K$ output scores and convert them to probabilities using $\mathrm{softmax}(z_k)=e^{z_k}/\sum_j e^{z_j}$.
- **Tree-based models:** recursively partition based on impurity or loss and return class proportions or probabilities in leaves.

The output should account for class imbalance and be calibrated if probabilities are used for decisions. Softmax cross-entropy is the standard loss for mutually exclusive classes.

---

### Q. What is Gradient Descent
Gradient descent is used to minimize the cost function or any other function

---

### Q. What is the difference between Gradient Descent and Stochastic Gradient Descent? [(here)](https://datascience.stackexchange.com/questions/36450/what-is-the-difference-between-gradient-descent-and-stochastic-gradient-descent#:~:text=In%20Gradient%20Descent%20or%20Batch,of%20training%20data%20per%20epoch)
**Batch gradient descent** computes the gradient over the full training set for each update. It is stable but expensive and cannot easily fit an unlimited data stream.

**Stochastic gradient descent (SGD)** uses one randomly selected example per update. It is fast and can escape shallow local minima, but updates are noisy and require careful learning-rate schedules.

**Mini-batch gradient descent** uses a small batch and is the common compromise. It provides a smoother estimate than SGD and is efficient on modern accelerators.

---

### Q. Working of Gradient Descent
1. Initialize model parameters.
2. Compute the loss on the data or a batch.
3. Compute the gradient of the loss with respect to the parameters.
4. Update parameters as $\theta \leftarrow \theta-\eta\nabla_\theta L(\theta)$, where $\eta$ is the learning rate.
5. Repeat until convergence, the loss stops improving, or a stopping criterion is reached.

A learning rate that is too high may diverge; one that is too low converges slowly. Scaling features, momentum, and adaptive optimizers such as Adam can improve training, while a held-out or validation score determines whether the process has improved generalization.

---

### Q. Working of Gradient Boosting Machines(GBM)

#### <ins>Gradient Boost For Regression</ins>
1. We start with a leaf that is the average value of the variable we want to predict
2. Then we add tree based on the residuals, the difference between the observed values and the predicted values and we scale the tree's contribution to the final Prediction with a Learning Rate
3. Then we add another tree based on the new residuals and we keep on adding trees based on the errors made by the previous trees


#### <ins>Gradient Boost For Classification</ins>
1. In Gradient Boost for Classification, the initial Prediction for every individual is the log(odds). I like to think of thr log(odds) as the Logistic Regression equivalent of average
2. Convert log(odds) in to probability using Logistic Function (e^log(odds)/1+e^log(odds)) and this will be the initial prediction/probability for all the records
3. Then calculate the Residuals(to measure how bad the prediction is), difference between Observed and the predicted values, Residual = (Observed - Predicted)
4. Then we add tree based on the residuals and calculate the output values for the leaves and tranform in to probablities using (sum of all the Residuals in the leaf/sum of (previous probability*(1-previous probability)))
	- Calculate the log(odds) prediction = previous prediction + output value from the tree scaled by the learning rate
	- Then conversts the log(odds) prediction to probability
	- Do above 2 steps for all the records
	- Then repeat the steps 3 and 4 until we get the optimized predictions

> **_Note:_** we can limit the number of leaves allows in a tree

---

### Q. How does ExtraTreeRegressor different from Random Forest? [(here)](https://stats.stackexchange.com/questions/175523/difference-between-random-forest-and-extremely-randomized-trees)

|Features                                                  |Decision Tree   | Random Forest           |Extra Trees               |
|:---------------------------------------------------------|:---------------|:------------------------|:-------------------------|
|Number of trees                                           |1               |Many                     |Many                      |
|No. Of Features considered for split at each decision mode|All Features    |Random subset of Features|Random subset of Features |
|Bootstrapping(Drawing sample with replacement)            |Not Applied     |Yes                      |No                        |
|How split is made                                         |Best Split      |Best Split               |Random Split              |

**Refrences:**
 - [What is the difference between Extra Trees and Random Forest?](https://quantdare.com/what-is-the-difference-between-extra-trees-and-random-forest/)
 - [Extremely randomized trees](https://orbi.uliege.be/bitstream/2268/9357/1/geurts-mlj-advance.pdf)

---

### Q. How the tree built in Random Forest different from XGBoost?
Random Forest builds many independent or weakly dependent trees in parallel using bootstrap samples and random feature subsets. The final prediction averages the trees (regression) or votes (classification).

XGBoost builds shallow trees sequentially. Each new tree fits negative gradients, or residuals, of the previous ensemble and is scaled by a learning rate. XGBoost also adds regularization and efficient implementation features. Random Forest usually reduces variance; boosting primarily reduces bias by correcting earlier mistakes.

---

### Q. What kind of separator tree-based algorithm have?
Tree-based models do not create a single continuous mathematical separator. They partition the feature space into axis-aligned rectangular regions using threshold splits. A prediction is the aggregate target value in the leaf region. Oblique or generalized trees can use linear combinations, but standard decision trees, Random Forest, and gradient boosting use axis-aligned splits.

---

### Q. Advantages of Ensemble model
1. Improvement in Performance
2. To convert High Bias and High Variance model to Low Bias and Low variance model
3. Robustness (robust to chnage in data)

---

### Q. Distance Measures [(here)](https://machinelearningmastery.com/distance-measures-for-machine-learning/)
 - Hamming Distance
 - Euclidean Distance
 - Manhattan Distance (Taxicab or City Block)
 - Minkowski Distance
 - Mahalanobis Distance (For measuring the distance between a point and a distribution)

---

### Q. Algorithms for clustering
 - **K-Means** - For datasets having numerical variables
 - **Mini-Batch K-Means** - Mini-Batch K-Means is a modified version of k-means that makes updates to the cluster centroids using mini-batches of samples rather than the entire dataset, which can make it faster for large datasets, and perhaps more robust to statistical noise.
 - **Hierarchical clustering**
 - **K-Mode** - For datasets having categorical variables
 - **k-Prototype** - It combines the k-modes and k-means algorithms and is able to cluster mixed numerical and categorical variables
 - **PAM (Partitioning Around Medoids) or K-Medoids** - For datasets having both numerical and categorical variables
 - **BIRCH**
 - **DBSCAN**
 - **Mean Shift**
 - **OPTICS**

---

### Q. How to find optimal value of k (or number of clusters) in clustering?
 - Elbow method
 - Silhouette coefficient 

---

### Q. Evaluation metrics for measuring the effectiveness of clusters formed
 - Dunn Index
 - Silhouette analysis

---

### Q. How to compute the mean Silhouette Coefficient of all samples?
**Silhouette** refers to a method of interpretation and validation of consistency within clusters of data

The silhouette value is a measure of how similar an object is to its own cluster (cohesion) compared to other clusters (separation). The silhouette ranges from `−1 to +1`, where a high value indicates that the object is well matched to its own cluster and poorly matched to neighboring clusters. If most objects have a high value, then the clustering configuration is appropriate. If many points have a low or negative value, then the clustering configuration may have too many or too few clusters. The silhouette can be calculated with any distance metric, such as the **Euclidean distance** or the **Manhattan distance.**

The Silhouette Coefficient is calculated using the mean intra-cluster distance (a) and the mean nearest-cluster distance (b) for each sample. The Silhouette Coefficient for a sample is **(b - a) / max(a, b)**. To clarify, b is the distance between a sample and the nearest cluster that the sample is not a part of. Note that Silhouette Coefficient is only defined if number of labels is 2 <= n_labels <= n_samples - 1.

---

### Q. How will you check if the segmenting is good or whether you need to use different factors for segmenting(K-Means)?
Through Silhouette analysis

---

### Q. What are the benefits of Hierarchical Clustering over K-Means clustering? What are the disadvantages?
Hierarchical clustering generally produces better clusters, but is more computationallyintensive.

---

### Q. Will the result of K-Means vary in each iteration (means executed multiple times from starting)
Yes. Standard k-means uses random or heuristic initial centroids, and different initializations can converge to different local minima. Rerun with multiple initializations and select the model with the lowest within-cluster sum of squares. `k-means++` usually gives better starting points. For reproducibility, set the random seed.

---

### Q. How to check convergence in K-Means
Convergence is reached when the assignments stop changing or the decrease in inertia is below a tolerance. In practice, implementations also stop after a maximum number of iterations. Check inertia, centroid movement, and cluster stability; a low iteration count alone does not prove that the global optimum was found.

---

### Q. How to calculate Gower’s Distance using Python [(here)](https://medium.com/analytics-vidhya/concept-of-gowers-distance-and-it-s-application-using-python-b08cf6139ac2)
Gower distance supports mixed numeric and categorical features. For numeric features, each coordinate contributes $|x-y|/(range)$; for categorical features, it contributes 0 for a match and 1 otherwise. Missing values can be excluded from the denominator.

Example with `gower`:

```python
import gower

distance_matrix = gower.gower_matrix(df)
```

For scikit-learn workflows, implement a weighted version or use a compatible library. Re-scale or standardize numeric columns before calling Gower distance if the feature ranges are not meaningful in their original units.

---

### Q. How to perform clustering on large dataset?
Start with a Mini-Batch K-Means implementation for fast centroid updates. Reduce dimensionality or extract dense embeddings first, sample for exploratory parameter selection, and use HDBSCAN or DBSCAN alternatives only when the data and memory budget support them. A scalable nearest-neighbor index, distributed Spark implementation, or a two-stage approach (coarse clustering followed by local refinement) can help for very large datasets. Always evaluate cluster stability and memory/time cost.

---

### Q. How the recommendation system work if I don't like/dislike the any movies (in case of Netflix), just simply watch the movies there then, How the rating will be given (means the User vector is defined)?
No explicit rating is required. Implicit feedback turns user behavior into preferences: watches, watch duration, completion, searches, downloads, skips, and sessions are evidence. A watch may indicate interest, but a short watch may indicate dissatisfaction, so time spent and content interaction should be converted to weighted signals.

Collaborative-filtering methods estimate a latent user vector from all observed interactions. For new users, use a cold-start profile from recent activity, selected preferences, or a demographic-aware fallback. In the absence of any data, the system uses popularity, trending items, or diversity-based recommendations until interactions arrive.

---

### Q. Hybrid recommendation system
A hybrid recommendation system combines methods such as collaborative filtering, content-based filtering, popularity, and contextual signals. Common designs include weighted sums of candidate scores, switching between methods based on user history, feature-level hybrids, or a cascade in which one model creates candidates and another ranks them.

Hybrid systems reduce cold-start and sparsity problems. For example, use content features for new items and collaborative signals once sufficient interaction history exists.

---

### Q. How to measure the performance of recommendation system?
Separate offline ranking metrics from online business metrics. Offline metrics include:

- **Ranking:** Precision@K, Recall@K, MAP@K, NDCG@K
- **Prediction:** RMSE or MAE for ratings
- **Coverage, diversity, novelty, and catalog fairness**

Use a leave-time-out or future-interval split so the evaluation does not train on interactions from the future. Test online with randomized A/B experiments on engagement, retention, watch time, conversion, and user satisfaction. Avoid optimizing only click-through rate if it creates filter bubbles or poor long-term satisfaction.

---

### Q. ALS (alternating Least Squares) for Collaborative Filtering (algorithm for recommendation)
  - ALS is a matrix-factorization algorithm that uses Alternating Least Squares with weighted regularization (ALS-WR). It factors a user-item matrix $A$ into a user-factor matrix $U$ and an item-factor matrix $M$. It alternates between solving for $U$ and $M$, uncovering latent factors that explain observed preferences while regularizing model complexity.
  - [How does Netflix recommend movies? Matrix Factorization](https://www.youtube.com/watch?v=ZspR5PZemcs)
  - [Prototyping a Recommender System Step by Step Part 2: Alternating Least Square (ALS) Matrix Factorization in Collaborative Filtering](https://towardsdatascience.com/prototyping-a-recommender-system-step-by-step-part-2-alternating-least-square-als-matrix-4a76c58714a1)
  - [Explicit Matrix Factorization: ALS, SGD, and All That Jazz](https://blog.insightdatascience.com/explicit-matrix-factorization-als-sgd-and-all-that-jazz-b00e4d9b21ea)
  - [ALS Implicit Collaborative Filtering](https://medium.com/radon-dev/als-implicit-collaborative-filtering-5ed653ba39fe)
  - [Alternating Least Squares (ALS) Spark ML](https://www.elenacuoco.com/2016/12/22/alternating-least-squares-als-spark-ml/?cn-reloaded=1)

---

### Q. Alternating least squares algorithm (ALS)**
It holds one part of a model constant and doing OLS on the rest; then assuming the OLS coefficients and holding that part of the model constant to do OLS on the part of the model that was held constant the first time. The process is repeated until it converges. It's a way of breaking complex estimation or optimizations into linear pieces that can be used to iterate to an answer.

---

### Q. Hyperparameters to tune in Logistic Regression**
  - Logistic regression does not really have any critical hyperparameters to tune.
    - Sometimes, you can see useful differences in performance or convergence with different solvers (solver).
      - **solver** in [‘newton-cg’, ‘lbfgs’, ‘liblinear’, ‘sag’, ‘saga’]
    - Regularization (penalty) can sometimes be helpful.
      - **penalty** in [‘none’, ‘l1’, ‘l2’, ‘elasticnet’]

---

### Q. Hyperparameters to tune in Random Forest**
  - **n_estimators** = number of trees in the forest
  - **max_features** = max number of features considered for splitting a node
  - **max_depth** = max number of levels in each decision tree
  - **min_samples_split** = min number of data points placed in a node before the node is split
  - **min_samples_leaf** = min number of data points allowed in a leaf node
  - **bootstrap** = method for sampling data points (with or without replacement)

---

### Q. Hyperparameters to tune in XGBoost** [(here)](https://www.analyticsvidhya.com/blog/2016/03/complete-guide-parameter-tuning-xgboost-with-codes-python/)
Important parameters include:

| Parameter | Effect |
|---|---|
| `n_estimators` / `num_boost_round` | Number of sequential trees |
| `learning_rate` / `eta` | Contribution of each tree |
| `max_depth` | Maximum tree depth and model complexity |
| `min_child_weight` | Minimum weight needed to create a new child |
| `gamma` / `min_split_loss` | Minimum loss reduction required for a split |
| `subsample` | Row fraction used by each tree |
| `colsample_bytree` | Feature fraction used by each tree |
| `reg_alpha` | L1 regularization |
| `reg_lambda` | L2 regularization |
| `scale_pos_weight` | Relative weight for positive examples in binary imbalance |
| `objective` | Loss function such as binary logistic or multiclass softmax |

Tune learning rate and number of trees together, then depth and subsampling parameters, followed by regularization. Use early stopping and cross-validation rather than a single train/test score.

---

### Q. How Parallelization works in XGBoost giving that boosting technique build models sequentially? [(here)](http://zhanpengfang.github.io/418home.html)
Boosting is sequential across trees: tree $t+1$ depends on the ensemble before it. XGBoost parallelizes work within a tree-building iteration. It uses block-based storage and can find optimal split candidates across features in parallel. It can also parallelize histogram construction and use thread-level parallelism for many operations. Some implementations distribute blocks across machines, but the addition of the next boosting tree remains sequential.

---

### Q. How to visualize the data pattern in dataset having large number of featues (Know this will help in type of algorithm to fit)?
Begin with an overview: distributions, missingness, correlations, and PCA or UMAP/t-SNE embeddings. Use pairwise plots for only the strongest or domain-selected features, and cluster or color embeddings by the target or suspected segment.

- PCA is a fast linear baseline.
- UMAP is useful for local structure, but not directly a clustering or feature-inference method.
- t-SNE preserves local neighborhoods but distances between distant clusters can be misleading.
- Parallel-coordinate and small-multiples plots reveal category interactions.

Use supervised dimensionality methods or permutation importance to interpret which features separate classes. Visualization is exploratory; confirm patterns with an out-of-sample model and cross-validation.

---

### Q. Difference between Gridsearch and Random search
**Grid search** evaluates a Cartesian combination of specified hyperparameter values. It is exhaustive within the grid but expensive and wastes trials on low-impact parameters.

**Random search** samples combinations from parameter distributions. It is usually more efficient when only a few parameters materially affect performance. Use bounded distributions or a coarse grid for expensive models. Bayesian optimization can add prior knowledge and sequentially choose promising configurations.

---

### Q. How to choose value of k in k-fold cross validation
There is no fixed $k$. Small datasets often use 5- or 10-fold cross-validation. Larger datasets may use 5-fold or hold-out validation. $k=n$ (leave-one-out) is usually more expensive and can have high variance. Preserve duplicates and time or group structure with GroupKFold or TimeSeriesSplit. Choose $k$ that leaves enough examples in each validation fold for a stable metric while keeping at least one independent training fold.

---

### Q. All about When and How to do train_test_split and pre_processing
  - [3 Things You Need To Know Before You Train-Test Split](https://towardsdatascience.com/3-things-you-need-to-know-before-you-train-test-split-869dfabb7e50)
  - [How to Avoid Data Leakage When Performing Data Preparation](https://machinelearningmastery.com/data-preparation-without-data-leakage/)
	
---

### Q. Anomaly Detection Unsupervised Algorithms for Time-series data[(here)](https://towardsdatascience.com/unsupervised-anomaly-detection-on-time-series-9bcee10ab473)
1. **Probability Based Approaches**
	- Using Z-score
	- Quartiles-based
	- Elliptic Envelope
2. **Forecasting Based Approaches**
	- LSTM
	- ARIMA
	- Prophet
3. **Neural Network Based Approaches**
	- Autoencoder
	- Self Organizing Maps (SOM)
4. **Clustering Based Approaches**
	- k-means
	- Gaussian Mixture Model (GMM)
	- DBSCAN
5. **Proximity Based Approaches**
	- k-nearest neighbor(k-NN)
	- Local Outlier Factor (LOF)
6. **Tree Based Approaches**
	- Isolation Forest
	- Extended Isolation Forest
7. **Dimension Reduction Based Approaches**
	- Principal Component Analyses (PCA)

---

### Q. How to handle high cardinality categorical features in model building?
Choose an approach that prevents target leakage and controls dimensionality:

- Use one-hot encoding for low or moderate cardinality.
- Hashing is memory-efficient but introduces collisions.
- Target/mean encoding can represent rare categories, but must be fit inside cross-validation or with smoothing and out-of-fold predictions.
- Frequency or ordinal encodings are useful for tree models but may add arbitrary ordering.
- Group rare categories, such as all categories below a frequency threshold.
- Use learned embeddings for very large vocabularies or text-like categorical IDs.
- Residualize or use entity representations for hierarchical IDs.

Never fit the encoder on validation or test data. Preserve unseen-category behavior explicitly.

---

### Q. Ways of Encoding categorical variables

### 1. Classic Encoders

- Ordinal — convert string labels to integer values 1 through k. Ordinal.
- OneHot — one column for each value to compare vs. all other values. Nominal, ordinal.
- Binary — convert each integer to binary digits. Each binary digit gets one column. Some info loss but fewer dimensions. Ordinal.
- BaseN — Ordinal, Binary, or higher encoding. Nominal, ordinal. Doesn’t add much functionality. Probably avoid.
- Hashing — Like OneHot but fewer dimensions, some info loss due to collisions. Nominal, ordinal.
- Sum — Just like OneHot except one value is held constant and encoded as -1 across all columns.

### 2. Contrast Encoders

- Helmert (reverse) — The mean of the dependent variable for a level is compared to the mean of the dependent variable over all previous levels.
- Backward Difference — the mean of the dependent variable for a level is compared with the mean of the dependent variable for the prior level.
- Polynomial — orthogonal polynomial contrasts. The coefficients taken on by polynomial coding for k=4 levels are the linear, quadratic, and cubic trends in the categorical variable.

### 3. Bayesian Encoders

- Target — use the mean of the DV, must take steps to avoid overfitting/ response leakage. Nominal, ordinal. For classification tasks.
- LeaveOneOut — similar to target but avoids contamination. Nominal, ordinal. For classification tasks.
- WeightOfEvidence — added in v1.3. Not documented in the docs as of April 11, 2019. The method is explained in this post.
- James-Stein — forthcoming in v1.4. Described in the code here.
- M-estimator — forthcoming in v1.4. Described in the code here. Simplified target encoder.

---

## Advanced data science interview questions

### Q. **[Low]** What is the difference between supervised, unsupervised, and self-supervised learning?

Supervised learning uses labeled target values, unsupervised learning discovers structure without labels, and self-supervised learning creates labels from the data itself. Masked-language modeling and contrastive image learning are examples of self-supervised learning.

### Q. **[Low]** What is the difference between a parameter and a hyperparameter?

A parameter is learned by fitting the model, such as linear-regression coefficients or neural-network weights. A hyperparameter controls the learning process or model capacity, such as regularization strength, tree depth, or learning rate. Hyperparameters are usually selected with validation or cross-validation.

### Q. **[Low]** What is data leakage?

Data leakage occurs when information unavailable at prediction time enters training or validation. Examples include fitting a scaler on test data, using a future transaction to predict today, or encoding a target with the full dataset. Prevent it with temporal or grouped splits and by fitting preprocessing inside each training fold.

### Q. **[Low]** Why is accuracy not sufficient for every classification problem?

Accuracy is the proportion of all correct predictions, so it hides class-specific errors. With 1% fraud, predicting no fraud gives 99% accuracy but detects no fraud. Use recall, precision, PR-AUC, false-positive rate, or cost-weighted metrics according to the decision objective.

### Q. **[Low]** What is regularization?

Regularization adds a penalty or constraint that discourages overly complex models. L2 (Ridge) shrinks coefficients, L1 (Lasso) can produce sparse coefficients, and elastic net combines both. Regularization typically improves generalization when the number of features or model capacity is large.

### Q. **[Medium]** Explain bias, variance, and the bias-variance trade-off.

Bias is error from incorrect model assumptions, variance is sensitivity to training-sample changes, and irreducible error comes from noise. Linear models often have higher bias and lower variance; deep or highly flexible models can have low bias and high variance. The goal is to minimize expected test error, not simply training error.

### Q. **[Medium]** What is calibration, and why does it matter?

A calibrated classifier's predicted probability approximates the observed event frequency. For example, 80% of cases assigned probability 0.8 should be positive over a sufficiently large group. Accuracy can be high even for poorly calibrated probabilities. Reliability diagrams and Brier score diagnose calibration; Platt scaling or isotonic regression can calibrate held-out predictions.

### Q. **[Medium]** What is the difference between bagging and boosting?

Bagging trains many models on bootstrap samples and averages or votes their predictions, mainly reducing variance. Boosting trains models sequentially so later models correct earlier residuals or gradients, mainly reducing bias. Random Forest is bagging; AdaBoost, GBM, XGBoost, and LightGBM are boosting methods.

### Q. **[Medium]** How do you detect and handle covariate shift?

Covariate shift occurs when $P(X)$ changes between training and production while $P(Y|X)$ remains similar. Monitor feature distributions with PSI, KS tests, or model-based domain classifiers. Retrain, reweight training samples, or update a serving pipeline when the shift is material. A/B testing and slice monitoring help verify whether production performance changed.

### Q. **[Medium]** What is cross-entropy and why does it fit probabilistic classifiers?

Cross-entropy measures the negative log-likelihood of the observed labels under predicted probabilities. Minimizing it rewards higher probability for the true class and strongly penalizes confident wrong predictions. It is the standard loss for binary logistic regression and multinomial softmax models.

### Q. **[Medium]** How does principal component analysis handle correlated features?

PCA solves a covariance or correlation eigendecomposition and creates new axes ordered by explained variance. Each principal component is a linear combination of original features, and the components are orthogonal. PCA removes linear redundancy but not necessarily feature-relevance information, so it can be unsuitable when interpretability or a supervised target is important.

### Q. **[Medium]** Which metrics should you use for imbalanced classification?

Use precision, recall, F1, specificity, PR-AUC, and confusion-matrix counts. For ranking, average precision or PR-AUC is often more informative than ROC-AUC for rare positives. Choose a threshold based on business cost and confidence rather than defaulting to 0.5. Report class counts and confidence intervals.

### Q. **[Medium]** How do you handle missing data in a production pipeline?

Record whether a value is missing, assess the missingness mechanism, and choose mean, median, constant, k-NN, or iterative imputation based on the data. Fit imputers only on training data and serialize them with the model. Preserve missing indicators for data that may be missing-not-at-random. Monitor missingness distributions at inference time.

### Q. **[Medium]** What is feature importance and how is permutation importance different?

Built-in importance from tree impurity is model-specific and can favor high-cardinality or correlated features. Permutation importance measures the change in a validation metric after randomly shuffling one feature. It is more directly connected to predictive performance and must use held-out data. Shuffle whole correlated groups when interpretation should reflect the group rather than an individual feature.

### Q. **[Medium]** How would you design a train/validation/test process for time-series data?

Use past observations to train and future observations to evaluate. Forward-chaining or rolling-origin validation is preferred over random k-fold splitting. Include seasonality and enough history in every fold, and prevent future information, lag leakage, and preprocessing leakage. Reserve the last period for final testing and retrain only if the deployment process permits it.

### Q. **[High]** How would you build an end-to-end fraud-detection system?

1. Define a cost-sensitive label and a prediction horizon.
2. Build only features available before the prediction timestamp.
3. Split by transaction time and account/entity to prevent leakage.
4. Start with a calibrated baseline and handle severe imbalance with class weights or resampling.
5. Use precision-recall curves and false-positive cost to select thresholds.
6. Engineer velocity, graph, device, and merchant features.
7. Add rule-based and anomaly-detection fallbacks for cold-start cases.
8. Monitor drift, label delay, alert volume, and investigator feedback.
9. Shadow-deploy before automated blocking and run periodic A/B tests.

### Q. **[High]** How would you build a recommender with cold-start, bias, and scale constraints?

Use a retrieval-and-ranking architecture. A retrieval stage uses ANN search or popularity and item embeddings to create candidates quickly. A ranker combines collaborative, content, context, and diversity features. For cold starts, use content embeddings or metadata and progressively blend in interactions. Offline time-based tests should include long-tail coverage and novelty. Online experiments should measure downstream retention and satisfaction, not only click rate. Continuously sample feedback to avoid feedback-loop and popularity bias.

### Q. **[High]** How would you detect and mitigate concept drift?

Track aggregate and segment-level label, score, and feature distributions. Use prediction stability and performance on delayed labels where available. Concept drift is indicated by a changing $P(Y|X)$; performance degradation and domain-shift tests help identify it. Mitigations include retraining on recent windows, changing model frequency, using drift-aware methods, and online learning with guardrails. Do not retrain automatically based only on noisy volume changes.

### Q. **[High]** How would you explain a model to a risk, compliance, or business team?

Separate global from local explanations and validate both. Report the model purpose, data, limitations, key features, performance, calibration, and subgroup behavior. Use SHAP or permutation importance for global or local attribution, and partial-dependence plots for monotonic relationships. For adverse decisions, provide a clear reason code and an appeal or recourse process. State that feature attribution is not proof of causation.

### Q. **[High]** What would you do if a model passed offline tests but degraded in production?

First, verify instrumentation and labels; delayed or biased labels can make the symptom misleading. Compare feature distributions, scores, rates, and metrics across time and important segments. Check upstream schema, missingness, preprocessing, feature freshness, version compatibility, and serving skew. Reproduce serving inputs in a shadow environment and compare with the training pipeline. Roll back or disable the affected model if the risk is unacceptable, then retrain or redesign based on the diagnosed root cause.

### Q. **[High]** How would you optimize a probabilistic ranking model for a cost-sensitive action?

Start with calibrated scores and define a utility or cost matrix for false positives, false negatives, latency, and operational capacity. Optimize the ranking using the expected net utility, not a generic accuracy threshold. Backtest over representative time periods and tune thresholds by segment if calibration differs. Validate uncertainty and capacity constraints in the serving system. Monitor threshold and capacity drift after deployment.

### Q. **[High]** How would you implement reproducible feature engineering and model training?

Pin data snapshots and package versions, store immutable feature definitions, and assign dataset and model versions. Use the same transformation object for training and inference. Track code, parameters, random seeds, feature lineage, validation folds, metrics, and artifacts in a registry. Re-run a CI pipeline from raw data and verify a golden test set. Separate experimentation from automated promotion.

### Q. **[High]** How would you design a causal experiment from an observational dataset?

Define a precise treatment, outcome, population, and causal estimand. Check exchangeability, overlap, and positivity. Use methods such as matching, inverse propensity weighting, stratification, regression adjustment, or doubly robust estimation. Instrumental variables or difference-in-difference designs may help in specific settings, but require assumptions. Run sensitivity analysis and avoid causal language when unmeasured confounding remains plausible.

---

## A/B testing

### Q. Mistakes while performing A/B Testing and their Remedies

**1. Mistake novelty effect as real effect**\
Novelty effect is when customers engage with a new feature simply because it's new, but not because they like it. You might see the treatment gets more engagement than control in the beginning, but it's not the real effect.

**Remedy:** instead of analyzing all customers with the same cut-off for start time and end time, do a cohort analysis based on when customers get assigned to the treatment group, and see whether this effect wears off with time.

**2. Cannibalization**\
The treatment you test might have a positive impact for your experiment, but it might hurt other features on the website, and that's why it's call 'cannibalization'.

**Remedy:** use linear models to estimate interaction effect. You can create four cohorts and analyze them: the cohort that are in controls for both experiments, the cohort that in treatments for both experiments, and also isolate the cohorts that are only in one experiment. You need to make sure the cohorts have similar duration of exposure to compare.

But sometimes the effect is hard to measure, so before you design an experiment, work with product managers and ux researchers to understand the entire customer journey, top priority business metrics to optimize for, instead of just focusing on the performance of your experiment. Understand the ecosystem of where your feature lives in.

**3. "Cherry-pick" metrics for launch decisions**\
Sometimes decision makers really want to launch a feature, and they would pick whatever looks positive to support their decisions, which violates the principals of statistical testing.

**Remedy:** have no more than three core metrics, and have 1-2 secondary metrics to make decisions. The key is to decide on those metrics BEFORE you start experimentation, and stick to them. Don't move the goal posts just because you want to launch it. If you see something interesting, investigate it, treat it as a new assumption, and don't make your decision based on an unexpected change.


---
