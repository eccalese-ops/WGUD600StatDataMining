import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm

##Import Data##########
file_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\D600 Task 2 Dataset 1 Housing Information.csv"
df = pd.read_csv(file_path)
#View structure and summary
print(df.info())
#Change ID to object since it's a unique identifier per the data dictionary
df['ID'] = df['ID'].astype('object')
print(df.info())

##C2 - Descriptive Statistics##########
columns_to_describe = [
    'Price', 'SquareFootage', 'NumBathrooms', 'NumBedrooms', 'BackyardSpace', 'CrimeRate', 'SchoolRating',
    'AgeOfHome', 'DistanceToCityCenter', 'LocalAmenities', 'TransportAccess',
    'Garage'
]
print(df[columns_to_describe].describe(include='all'))
summary = df[columns_to_describe].describe(include='all')
export_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Task_1_C2 - Descriptive Statistics.csv"
summary.to_csv(export_path)

##C3 - Visualizations##########
#Univariate
#List of continuous/discrete variables
numeric_vars = [
    'Price', 'SquareFootage', 'NumBathrooms', 'NumBedrooms', 'CrimeRate',
    'BackyardSpace', 'SchoolRating', 'AgeOfHome', 'DistanceToCityCenter',
    'LocalAmenities', 'TransportAccess'
]
#Plot histograms
for var in numeric_vars:
    plt.figure(figsize=(8, 5))
    sns.histplot(df[var], kde=True, bins=30, color='skyblue', legend=False)
    plt.title(f'Distribution of {var}', fontsize=14)
    plt.xlabel(var)
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()
#Bar Chart for Garage
plt.figure(figsize=(6, 4))
sns.countplot(x='Garage', data=df, hue='Garage', palette='pastel', legend=False)
plt.title('Garage: Yes vs No')
plt.xlabel('Garage')
plt.ylabel('Count')
plt.tight_layout()
plt.show()
#Bivariate
#List of numeric independent variables
numeric_vars = [
    'SquareFootage', 'NumBathrooms', 'NumBedrooms', 'BackyardSpace',
    'CrimeRate', 'SchoolRating', 'AgeOfHome', 'DistanceToCityCenter',
    'LocalAmenities', 'TransportAccess'
]
#Scatter plots with regression line for numeric variables
for var in numeric_vars:
    plt.figure(figsize=(8, 5))
    sns.regplot(x=var, y='Price', data=df, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
    plt.title(f'Price vs {var}', fontsize=14)
    plt.xlabel(var)
    plt.ylabel('Price')
    plt.tight_layout()
    plt.show()
#Categorical Variable
plt.figure(figsize=(8, 5))
sns.boxplot(x='Garage', y='Price', data=df, hue='Garage', palette='pastel', legend=False)
plt.title('Price by Garage Presence', fontsize=14)
plt.xlabel('Garage')
plt.ylabel('Price')
plt.tight_layout()
plt.show()

##D1 - Splitting the Data##########
#Split data: 80% training, 20% testing (you can adjust the ratio)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
# Columns used in analysis
model_columns = [
    'Price', 'SquareFootage', 'NumBathrooms', 'NumBedrooms', 'BackyardSpace',
    'CrimeRate', 'SchoolRating', 'AgeOfHome', 'DistanceToCityCenter',
    'LocalAmenities', 'TransportAccess', 'Garage']
# Filter both datasets to only include the analysis columns
train_df_filtered = train_df[model_columns].copy()
test_df_filtered = test_df[model_columns].copy()
# Export the filtered datasets
train_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Train_Dataset.csv"
test_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Test_Dataset.csv"
train_df_filtered.to_csv(train_path, index=False)
test_df_filtered.to_csv(test_path, index=False)
print("Filtered training and test datasets saved.")
print(f"Training set: {train_df_filtered.shape[0]} rows")
print(f"Testing set: {test_df_filtered.shape[0]} rows")

##D2 - Model Optimization##########
#Load the training dataset from file
file_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Train_Dataset.csv"
df_train = pd.read_csv(file_path)
#Convert categorical variable 'Garage' to numeric
df_train['Garage'] = df_train['Garage'].map({'Yes': 1, 'No': 0})
#Define independent (X) and dependent (y) variables
X = df_train[[  
    'SquareFootage', 'NumBathrooms', 'NumBedrooms', 'BackyardSpace',
    'CrimeRate', 'SchoolRating', 'AgeOfHome', 'DistanceToCityCenter',
    'LocalAmenities', 'TransportAccess', 'Garage'
]]
y = df_train['Price']
X = sm.add_constant(X)
#Backward Elimination Process
def backward_elimination(X, y, significance_level=0.05):
    model = sm.OLS(y, X).fit()
    while True:
        p_values = model.pvalues.iloc[1:]  # exclude intercept
        max_p = p_values.max()
        if max_p > significance_level:
            excluded_var = p_values.idxmax()
            print(f"Dropping '{excluded_var}' with p-value {max_p}")
            X = X.drop(columns=[excluded_var])
            model = sm.OLS(y, X).fit()
        else:
            break
    return model, X  # <-- return both
#Run backward elimination
final_model, X_reduced = backward_elimination(X, y)
#Display final model summary
print(final_model.summary())
#Extract key statistics
print("R-squared:", final_model.rsquared)
print("Adjusted R-squared:", final_model.rsquared_adj)
print("F-statistic:", final_model.fvalue)
print("Prob (F-statistic):", final_model.f_pvalue)
print("Coefficients:\n", final_model.params)
print("P-values:\n", final_model.pvalues)
#Code sourced from (Shmueli et al., 2020)

##D3 - Mean Squared Error##########
#Predict and calculate MSE on the training set
y_pred_train = final_model.predict(X_reduced)
mse_train = mean_squared_error(y, y_pred_train)
print("Mean Squared Error (Training Set):", mse_train)

##D4 - Model Accuracy##########
#Load test dataset
df_test = pd.read_csv(test_path)
#Convert 'Garage' to numeric like training set
df_test['Garage'] = df_test['Garage'].map({'Yes': 1, 'No': 0})
#Use only variables selected by optimized model
selected_features = X_reduced.columns.tolist()  #this includes constant and final predictors
#Ensure test data has same structure
X_test = df_test[selected_features[1:]]  #remove 'const' before adding it back
X_test = sm.add_constant(X_test)
#Predict on test set
y_test = df_test['Price']
y_pred_test = final_model.predict(X_test)
#Calculate Mean Squared Error for test set
mse_test = mean_squared_error(y_test, y_pred_test)
print("Mean Squared Error (Test Set):", mse_test)
#Code sourced from (Shmueli et al., 2020)

#Sources:
#Shmueli, G., Bruce, P. C., Gedeck, P., & Patel, N. R. (2020). Data Mining for Business Analytics. Wiley Global Research (STMS). https://wgu.vitalsource.com/books/9781119549864