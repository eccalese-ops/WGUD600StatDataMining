import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score

##Import Data##########
file_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\D600 Task 2 Dataset 1 Housing Information.csv"
df = pd.read_csv(file_path)
#View structure and summary
print(df.info())
#Change ID to object since it's a unique identifier
df['ID'] = df['ID'].astype('object')
#Clean Code
print(df[df['Windows'] < 0])  # Check for anomalies
print(df[df['PreviousSalePrice'] < 0])  # Investigate negative prices
#Drop rows with anomalies in 'Windows' or 'PreviousSalePrice'
initial_shape = df.shape
#Filter out invalid rows
df = df[(df['Windows'] >= 0) & (df['PreviousSalePrice'] >= 0)]
#Show how many rows were removed
final_shape = df.shape
print(f"\nDropped {initial_shape[0] - final_shape[0]} rows with anomalies.")

##C2 - Descriptive Statistics##########
#Dependent
dependent_var = 'IsLuxury'
#Independent numerical
num_vars = ['Price', 'SquareFootage', 'NumBathrooms', 'NumBedrooms', 'BackyardSpace', 'CrimeRate',
            'SchoolRating', 'AgeOfHome', 'DistanceToCityCenter', 'EmploymentRate', 'PropertyTaxRate',
            'RenovationQuality', 'LocalAmenities', 'TransportAccess', 'Floors', 'Windows', 'PreviousSalePrice']
#Independent categorical
cat_vars = ['Fireplace', 'Garage']
#Add dependent variable to only categoricals
cat_vars_with_dep = cat_vars + [dependent_var]  #for mode/count table
#Descriptive Statistics (Numerical)
desc_stats_num = df[num_vars].describe().T
desc_stats_num['range'] = df[num_vars].max() - df[num_vars].min()
#Descriptive Statistics (Categorical: Counts + Mode)
desc_stats_cat = pd.DataFrame(columns=['count', 'unique', 'top', 'freq'])
for col in cat_vars_with_dep:
    counts = df[col].value_counts()
    mode = df[col].mode()[0]
    desc_stats_cat.loc[col] = [
        df[col].count(),
        df[col].nunique(),
        mode,
        counts.loc[mode]
    ]
#Combine Both 
combined_stats = pd.concat([desc_stats_num, desc_stats_cat], axis=0)
#Show in Terminal
print("\n--- Combined Descriptive Statistics (Numerical + Categorical + Dependent Variable) ---")
print(combined_stats)
#Save to CSV
combined_stats.to_csv("Task 2 combined_descriptive_statistics.csv")
print("\nDescriptive statistics saved to 'Task 2 combined_descriptive_statistics.csv'")

##C3 - Visualizations###########
#Set Seaborn style
sns.set(style="whitegrid")
#Univariate visuals
for col in num_vars:
    plt.figure(figsize=(7, 4))
    sns.histplot(df[col], kde=True, bins=30, color='skyblue')
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()
#Univariate plots for categorical variables
for col in cat_vars + [dependent_var]:  #include dependent in univariate
    plt.figure(figsize=(6, 4))
    sns.countplot(x=col, data=df, color="skyblue")
    plt.title(f'Count of {col}')
    plt.ylabel("Count")
    plt.xlabel(col)
    plt.tight_layout()
    plt.show()
#Bivariate Visuals
#Bivariate: Numerical vs. IsLuxury
for col in num_vars:
    plt.figure(figsize=(7, 4))
    sns.boxplot(x=dependent_var, y=col, data=df)
    plt.title(f'{col} by Luxury Status')
    plt.xlabel("IsLuxury (0 = No, 1 = Yes)")
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()
 #Bivariate: Categorical vs. IsLuxury
for col in cat_vars:
    plt.figure(figsize=(6, 4))
    sns.countplot(x=col, hue=dependent_var, data=df, palette="Set2")
    plt.title(f'{col} by Luxury Status')
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

##D1 - Splitting the Data##########
#Split data: 80% training, 20% testing (you can adjust the ratio)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
# Columns used in analysis
model_columns = [
    'Price', 'SquareFootage', 'NumBathrooms', 'NumBedrooms', 'BackyardSpace', 'CrimeRate',
    'SchoolRating', 'AgeOfHome', 'DistanceToCityCenter', 'EmploymentRate', 'PropertyTaxRate',
    'RenovationQuality', 'LocalAmenities', 'TransportAccess', 'Floors', 'Windows', 'PreviousSalePrice',
    'Fireplace', 'Garage', 'IsLuxury']
# Filter both datasets to only include the analysis columns
train_df_filtered = train_df[model_columns].copy()
test_df_filtered = test_df[model_columns].copy()
# Export the filtered datasets
train_path = r"C:\Users\Elena\d600-statistical-data-mining\Task_2_Train_Dataset.csv"
test_path = r"C:\Users\Elena\d600-statistical-data-mining\Task_2_Test_Dataset.csv"
train_df_filtered.to_csv(train_path, index=False)
test_df_filtered.to_csv(test_path, index=False)
print("Filtered training and test datasets saved.")
print(f"Training set: {train_df_filtered.shape[0]} rows")
print(f"Testing set: {test_df_filtered.shape[0]} rows")

##D2 - Model Optimization##########
#Prepare X, y
X_train = train_df_filtered.drop(columns=['IsLuxury'])
y_train = train_df_filtered['IsLuxury']
#If categorical variables (Fireplace, Garage) are coded as non-numeric, convert to dummies:
X_train = pd.get_dummies(X_train, columns=['Fireplace','Garage'], drop_first=True)
#Standardize numeric predictors
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
print(X_train.dtypes)
#Add constant (intercept)
X_train = sm.add_constant(X_train)
print(X_train.dtypes)
print(X_train.head())
#Fit full logistic model
X_train = X_train.astype(float)
logit_full = sm.Logit(y_train, X_train).fit(disp=False)
print(logit_full.summary2())   # summary2 gives more output
#You can compute AIC, BIC from that:
aic_full = logit_full.aic
bic_full = logit_full.bic
print("Full model AIC:", aic_full)
print("Full model BIC:", bic_full)
#Pseudo‑R2 can be e.g. McFadden’s:
ll_null = logit_full.llnull
ll_model = logit_full.llf
pseudo_r2 = 1 - (ll_model / ll_null)
print("Pseudo R² (McFadden):", pseudo_r2)
#Coefficients and p-values
coefs = logit_full.params
pvalues = logit_full.pvalues
#Now implement a stepwise (forward or backward) selection routine
def forward_selection(X, y, candidate_vars, threshold_in=0.05, verbose=True):
    """Simple forward selection based on p-value."""
    included = []
    while True:
        changed = False
        excluded = list(set(candidate_vars) - set(included))
        new_pval = pd.Series(index=excluded, dtype=float)
        for new_col in excluded:
            model = sm.Logit(y, sm.add_constant(X[included + [new_col]])).fit(disp=False)
            new_pval[new_col] = model.pvalues[new_col]
        #select the variable with the lowest p-value below threshold
        best_pval = new_pval.min()
        if best_pval < threshold_in:
            best_var = new_pval.idxmin()
            included.append(best_var)
            changed = True
            if verbose:
                print("Add  {:30} with p-value {:.6f}".format(best_var, best_pval))
        if not changed:
            break
    return included
candidate_vars = list(X_train.drop(columns=['const']).columns)
best_vars = forward_selection(X_train.drop(columns=['const']), y_train, candidate_vars)
print("Selected vars by forward:", best_vars)
#Fit the optimized model on selected variables
X_sel = sm.add_constant(X_train[best_vars])
logit_sel = sm.Logit(y_train, X_sel).fit(disp=False)
print(logit_sel.summary2())
print("Optimized model AIC:", logit_sel.aic)
print("Optimized model BIC:", logit_sel.bic)
ll_null2 = logit_sel.llnull
llf2 = logit_sel.llf
pseudo_r2_sel = 1 - (llf2 / ll_null2)
print("Optimized pseudo R²:", pseudo_r2_sel)
print("Coefficients:\n", logit_sel.params)
print("P-values:\n", logit_sel.pvalues)
#Code sourced from (Shmueli et al., 2020)

##D3 - Confusion Matrix and Accuracy##########
#Step 1: Prepare training data with selected variables
X_train_sel = sm.add_constant(train_df_filtered[best_vars].astype(float))
y_train = train_df_filtered['IsLuxury']
#Step 2: Predict on training set
train_probs = logit_sel.predict(X_train_sel)
train_preds = (train_probs >= 0.5).astype(int)
#Confusion matrix and accuracy
train_cm = confusion_matrix(y_train, train_preds)
train_acc = accuracy_score(y_train, train_preds)
tn, fp, fn, tp = train_cm.ravel()
#Print confusion matrix and metrics
print("\n--- Training Set Evaluation ---")
print("Confusion Matrix:")
print(f"             Actual 0    Actual 1")
print(f"Predicted 0     {tn:<10} {fn}")
print(f"Predicted 1     {fp:<10} {tp}")
print("\nMetrics:")
print(f"Accuracy: {train_acc:.4f}")
print(f"Error Rate: {1 - train_acc:.4f}")
print(f"Specificity (TN rate): {tn / (tn + fp):.2f}")
print(f"Sensitivity (Recall):  {tp / (tp + fn):.2f}")
print(f"Precision:             {tp / (tp + fp):.2f}")
print(f"Negative Predictive Value: {tn / (tn + fn):.2f}")
#Code formated based on handout from (Straw, 2025)

##D4 - Prediction##########
#Step 1: Prepare test data (you already wrote this part correctly)
X_test = test_df_filtered.drop(columns=['IsLuxury'])
y_test = test_df_filtered['IsLuxury']
X_test = pd.get_dummies(X_test, columns=['Fireplace', 'Garage'], drop_first=True)
#Ensure test set includes all selected variables
for col in best_vars:
    if col not in X_test.columns:
        X_test[col] = 0
X_test = X_test[best_vars]
X_test_sel = sm.add_constant(X_test)
#Step 2: Predict on test set
test_probs = logit_sel.predict(X_test_sel)
test_preds = (test_probs >= 0.5).astype(int)
#Confusion matrix and accuracy
test_cm = confusion_matrix(y_test, test_preds)
test_acc = accuracy_score(y_test, test_preds)
tn, fp, fn, tp = test_cm.ravel()
#Print confusion matrix and metrics
print("\n--- Test Set Evaluation ---")
print("Confusion Matrix:")
print(f"             Actual 0    Actual 1")
print(f"Predicted 0     {tn:<10} {fn}")
print(f"Predicted 1     {fp:<10} {tp}")
print("\nMetrics:")
print(f"Accuracy: {test_acc:.4f}")
print(f"Error Rate: {1 - test_acc:.4f}")
print(f"Specificity (TN rate): {tn / (tn + fp):.2f}")
print(f"Sensitivity (Recall):  {tp / (tp + fn):.2f}")
print(f"Precision:             {tp / (tp + fp):.2f}")
print(f"Negative Predictive Value: {tn / (tn + fn):.2f}")
#Code formated based on handout from (Straw, 2025)

#Sources:
#Straw, E. (2025, October 11). Confusion Matrix. Salt Lake City; WGU Connect Resource. 
#Shmueli, G., Bruce, P. C., Gedeck, P., & Patel, N. R. (2019). Data Mining for Business Analytics. Wiley Global Research (STMS). https://wgu.vitalsource.com/books/9781119549864