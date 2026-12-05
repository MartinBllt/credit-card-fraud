Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions in a highly imbalanced dataset. Instead of judging models by accuracy, it compares them under a realistic business constraint: a fraud team that can only review a limited number of alerts per day.

Problem : 

Only about 0.17% of transactions are fraudulent. A model that never predicts fraud would be 99.8% accurate and completely useless, so accuracy is not a meaningful metric here.

The question this project answers is: if the fraud team can only review a fixed number of alerts, how many frauds can the model catch?

Dataset
Source: Credit Card Fraud Detection – Kaggle (ULB Machine Learning Group), loaded with kagglehub
Content: transactions made by European cardholders over two days in September 2013
Features:
V1 to V28: PCA-transformed features (anonymized for confidentiality)
Time: seconds elapsed since the first transaction
Amount: transaction amount
Class: target (1 = fraud, 0 = legitimate)

Cleaning: 1,081 duplicate rows removed, leaving 283,726 transactions, including 473 frauds (0.17%)
Approach

1. Baseline and threshold effect
Stratified 80/20 train/test split
Features standardized with StandardScaler (fitted on the training set only)
Logistic Regression evaluated at a 0.5 threshold, then at 0.1

2. Top-K alerting under a capacity constraint

Fraud teams can't review every suspicious transaction, so the model flags only the K most suspicious transactions. The decision threshold is whatever probability score the K-th transaction has.

How K was chosen:

Assumed capacity: 200 alerts per day
The dataset covers about 142,000 transactions per day
The test set (56,746 transactions) represents about 0.4 days of activity
So K = 200 × 0.4 = 80 alerts on the test set
3. Model comparison
Stratified 60/20/20 split into train, validation and test sets
Logistic Regression on standardized features (max_iter=1000)
Random Forest on raw features (n_estimators=100, max_depth=12, min_samples_leaf=5)
Both models are evaluated with the top-80 rule, first on the validation set, then once on the held-out test set for the final scores
Results
Effect of the threshold (Logistic Regression, test set: 95 frauds)
Threshold	Frauds caught	False alarms	Precision	Recall	F1-score
0.50	53	5	0.91	0.56	0.69
0.10	66	18	0.79	0.69	0.74
Top-80 alerts (0.136)	63	17	0.79	0.66	0.72

At the default 0.5 threshold, the model misses 44% of frauds. Lowering the threshold catches more frauds at the cost of a few more false alarms.

Logistic Regression vs Random Forest (budget of 80 alerts)
Model	Set	Threshold	Frauds caught	Recall	Precision
Logistic Regression	Validation	0.384	70 / 95	73.7%	87.5%
Random Forest	Validation	0.608	77 / 95	81.1%	96.3%
Logistic Regression	Test	0.158	65 / 95	68.4%	81.3%
Random Forest	Test	0.408	70 / 95	73.7%	87.5%

Best model: Random Forest. On the held-out test set, with only 80 alerts, it catches 70 of the 95 frauds (74%), and 87.5% of its alerts are real frauds. That's 5 more frauds caught than Logistic Regression for the same workload, and it also wins on the validation set.

The scores drop from validation to test for both models. With fewer than 100 frauds per set, a handful of cases changes recall by several points, so the test scores are the more conservative estimate.

Key Takeaways
Accuracy is misleading on imbalanced data: every model here scores about 100% accuracy. Precision and recall on the fraud class are what matter.
The default 0.5 threshold is rarely the right choice. Here the threshold comes from a business constraint: the team's review capacity.
Comparing models at a fixed alert budget gives a fair comparison: same workload, different number of frauds caught.
Random Forest beats Logistic Regression under the same constraint, likely because it captures non-linear patterns in the features.
Final scores are reported on a held-out test set that wasn't used during model comparison.

Possible Improvements
Handle class imbalance during training (class weights, SMOTE)
Try gradient boosting models (XGBoost, LightGBM)
Use a time-based split instead of a random one, to better reflect real deployment
Tune Random Forest hyperparameters with cross-validation

How to Run

bash
git clone https://github.com/MartinBllt/credit-card-fraud.git
cd credit-card-fraud
pip install -r requirements.txt
jupyter notebook

The notebook downloads the dataset automatically with kagglehub; outside Kaggle, it may ask for your Kaggle API credentials. You can also open it directly on Kaggle with the badge at the top.

Tech Stack

Python, pandas, NumPy, scikit-learn, Matplotlib, kagglehub

Author :
Martin, MSc Data Science & Business AI student at ESSEC & CentraleSupélec. GitHub : MartinBllt LinkedIn : Martin Ballot


