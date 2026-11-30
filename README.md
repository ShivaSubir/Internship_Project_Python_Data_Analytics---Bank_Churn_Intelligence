# Internship_Project_Python_Data_Analytics---Bank_Churn_Intelligence

Python - Anaconda.Navigator - Jupyter Notebook

Traditional churn reporting explains attrition retrospectively. This system shifts customer retention from reactive to proactive by assigning calibrated churn probability scores ('0-1'), surfacing key behavioral drivers, and providing a live Streamlit decision support dashboard for relationship managers and compliance reviewers.

End to end machine learning &amp; explainable AI system for predicting retail bank customer churn (0.87 ROC-AUC), featuring behavioral feature engineering and an interactive Streamlit risk scoring and what-if simulation dashboard.

Model Performance: Evaluated logistic regression, Decision tree, Random Forest, and Gradient boosting on a stratified 80/20 split of 10000 customers records. Gradient boosting achieved the top performance (86.75% accuracy, 77.95% precision, and 0.8700 ROC-AUC).
Behavioral feature engineering: Engineered relationship depth metrics ('BalanceSalaryRatio', 'ProductDensity', 'EngagementProduct', 'TenuretoAgeRatio', and 'AgeTenureInteraction'), with 'EngagementProduct' ranking among the top 3 predictors of churn.
The Multi Product Inflection Point: Customers holding 2 products exhibit the lowest churn rate (7.58%), whereas holding 3 or 4 products triggers severe churn (82.71% and 100.00%, respectively) highlighting product bundling friction.
Regional Risk Concentration: Accounts in Germany show more than double the churn rate (32.44%) compared to France (16.15%) and Spain (16.67%).

Streamlit Web Application modules>
Customer Churn Risk Calculator: Real time churn probability scoring, threshold-based risk flagging, and wallet share calculation for individual customer profiles.
What-If Scenario Simulator: Interaction retention levers ('IsActiveMember', 'NumOfProducts', 'Balance') to test how targeted interventions reduce churn risk before outreach.
Explainability and Feature Drivers: Global feature importance rankings and Partial Dependence Plots supporting regulatory transparency and Model Risk Management

Bias Prevention: Personal and cultural identifiers ('CustomerId', 'Surname') are excluded from modeling.
Positive Action Mandate: Risk scores are designed strictly for proactive customer retention offers (fee waivers, loyalty yields, engagement outreach) rather than punitive credit restrictions.


https://european-bank-churn-risk-scoring.streamlit.app/
