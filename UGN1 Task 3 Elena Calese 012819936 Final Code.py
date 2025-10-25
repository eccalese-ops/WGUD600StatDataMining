import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error

##Import Data##########
file_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\D600 Task 3 Dataset 1 Housing Information.csv"
df = pd.read_csv(file_path)
#View structure and summary
print(df.info())
#Change ID to object since it's a unique identifier per the data dictionary
df['ID'] = df['ID'].astype('object')
print(df.info())

##D2 - Standardized Data##########
#List of continuous variables to includ (D1 Variables)
continuous_vars = ['Price', 'SquareFootage', 'NumBathrooms', 'NumBedrooms', 
                   'BackyardSpace', 'CrimeRate', 'SchoolRating', 'AgeOfHome', 
                   'DistanceToCityCenter', 'LocalAmenities', 'TransportAccess']
#Filter dataset to only include listed columns
df_continuous = df[continuous_vars].copy()
#Initialize the scaler
scaler = StandardScaler()
#Apply standardization
df_standardized = pd.DataFrame(scaler.fit_transform(df_continuous), columns=continuous_vars)
#Export standardized dataset
export_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Task_3_D2 - Standardized Data.csv"
df_standardized.to_csv(export_path, index=False)
print("Standardized Dataset saved.")
print(df_standardized.head())
#Code sourced from: (Safjan, 2023)

##D3 - Descriptive Statistics###########
#Variables to describe
variables = ['Price', 'SquareFootage', 'NumBathrooms', 'NumBedrooms', 
             'BackyardSpace', 'CrimeRate', 'SchoolRating', 'AgeOfHome',
             'DistanceToCityCenter', 'LocalAmenities', 'TransportAccess']
desc_stats = df[variables].describe().T #transpose for readability
#Add Mode and Range
desc_stats['mode'] = df[variables].mode().iloc[0]#If multiple modes, take the first
desc_stats['range'] = desc_stats['max'] - desc_stats['min']
desc_stats = desc_stats.round(2)
export_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Task_3_D3 - Descriptive Statistics.csv"
desc_stats.to_csv(export_path)
print(desc_stats)

##E1 - Matrix Determination##########
#Exclude 'Price' from standardized data for PCA
features_for_pca = df_standardized.drop(columns=['Price'])
#Initialize and fit PCA
pca = PCA()
principal_components = pca.fit_transform(features_for_pca)
#Create a DataFrame with all principal components
pc_columns = [f'PC{i+1}' for i in range(principal_components.shape[1])]
df_pca_matrix = pd.DataFrame(data=principal_components, columns=pc_columns)
#Export PCA matrix
export_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Task_3_E1 - PCA Matrix.csv"
df_pca_matrix.to_csv(export_path, index=False)
print("PCA Matrix saved.")
print(df_pca_matrix.head())

##E2 - Total Principal Components##########
#Scree plot to visualize explained variance
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(explained_variance) + 1), explained_variance, marker='o', label='Individual')
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='s', linestyle='--', label='Cumulative')
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.title('Scree Plot')
plt.xticks(range(1, len(explained_variance) + 1))
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

##E3 - Variance###########
variance_data = {'Principal Component': pc_columns,
                 'Explained Variance Ratio': explained_variance,
                 'Cumulative Variance': cumulative_variance}
df_variance = pd.DataFrame(variance_data)
variance_csv_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Task_3_E3 - PCA Variance.csv"
df_variance.to_csv(variance_csv_path, index=False)
print("PCA Variance data saved.")
print(df_variance)

##E4 - PCA Summary##########
num_components_kaiser = sum(pca.explained_variance_ > 1) #Kaiser rule: eigenvalues > 1
num_components_elbow = np.argmax(np.diff(np.diff(cumulative_variance))) + 2 #crude elbow approximation
print("\nPCA Summary:")
print(f"Total components: {len(pc_columns)}")
print(f"Components to retain (Kaiser rule): {num_components_kaiser}")
print(f"Estimated elbow point at component: {num_components_elbow}")
print("Use cumulative variance to decide how many PCs to retain (e.g., 90–95% threshold).")

##F1 - Splitting the Data##########
#Retain only the top 3 PCs based on the Kaiser rule
pcs_to_use = ['PC1', 'PC2', 'PC3']
#Add 'Price' back to the PCA matrix for supervised learning
df_pca_selected = df_pca_matrix[pcs_to_use].copy()
df_pca_selected['Price'] = df['Price']
#Split data: 80% training, 20% testing (you can adjust the ratio)
train_df, test_df = train_test_split(df_pca_selected, test_size=0.2, random_state=42)
#Export the filtered datasets
train_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Task_3_Train_Dataset.csv"
test_path = r"C:\Users\Elena\OneDrive - Western Governors University\5. Statistical Data Mining\Task_3_Test_Dataset.csv"
print("PCA-based training and testing datasets saved.")
train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)
print("PCA-based training and test datasets saved.")
print(f"Training set: {train_df.shape[0]} rows")
print(f"Test set: {test_df.shape[0]} rows")

#F2 - Model Optimization##########
# Load training data
X_train = train_df[pcs_to_use].copy()
y_train = train_df['Price']
# Add constant
X_train = sm.add_constant(X_train)
#Backward elimination function
def backward_elimination(X, y, significance_level=0.05):
    model = sm.OLS(y, X).fit()
    while True:
        p_values = model.pvalues.iloc[1:]  #exclude intercept
        max_p = p_values.max()
        if max_p > significance_level:
            excluded_var = p_values.idxmax()
            print(f"Dropping '{excluded_var}' with p-value {max_p}")
            X = X.drop(columns=[excluded_var])
            model = sm.OLS(y, X).fit()
        else:
            break
    return model, X
#Run backward elimination
optimized_model, X_train_reduced = backward_elimination(X_train, y_train)
#Print summary statistics
print(optimized_model.summary())
#Extract required metrics
print("\nModel Metrics:")
print("R-squared:", optimized_model.rsquared)
print("Adjusted R-squared:", optimized_model.rsquared_adj)
print("F-statistic:", optimized_model.fvalue)
print("Prob (F-statistic):", optimized_model.f_pvalue)
print("Coefficient Estimates:\n", optimized_model.params)
print("P-values:\n", optimized_model.pvalues)
#Code sourced from (Shmueli et al., 2020)

##F3 - Mean Squared Error##########
# Predict on training set using optimized model
y_train_pred = optimized_model.predict(X_train_reduced)
# Calculate MSE
mse_train = mean_squared_error(y_train, y_train_pred)
print(f"Mean Squared Error (Training Set): {mse_train}")

##F4 - Model Accuracy##########
#Ensure test data includes only the retained PCs
X_test = test_df[X_train_reduced.columns.drop('const')].copy()
y_test = test_df['Price']
#Add constant to test set
X_test = sm.add_constant(X_test)
#Predict on test set
y_test_pred = optimized_model.predict(X_test)
#Calculate MSE for test set
mse_test = mean_squared_error(y_test, y_test_pred)
print(f"Mean Squared Error (Test Set): {mse_test}")
#Code sourced from (Shmueli et al., 2020)

#Sources:
#Safjan, K. (2023, July 11). Checks and data preprocessing steps before applying PCA. Krystian Safjan’s Blog. https://safjan.com/before-pca/ 
#Shmueli, G., Bruce, P. C., Gedeck, P., & Patel, N. R. (2020). Data Mining for Business Analytics. Wiley Global Research (STMS). https://wgu.vitalsource.com/books/9781119549864