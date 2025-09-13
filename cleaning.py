import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('cleaned-data.csv')

# Display basic information about the dataset
print("### Dataset Info ###")
df.info()

print("\n### First 5 Rows ###")
print(df.head())

print("\n### Descriptive Statistics ###")
print(df.describe(include='all'))

# Handle missing values if any
print("\n### Missing Values ###")
print(df.isnull().sum())

# Clean up column names for easier access
df.columns = df.columns.str.strip().str.replace(' ', '_').str.replace('(', '').str.replace(')', '').str.replace('/', '_').str.replace('-', '_')

# Drop unnecessary columns that have too many missing values or are not relevant for EDA
df = df.drop(columns=['Dealer_codes_from_where_customer_has_purchased_the_Two_wheeler', 'Product_code_of_Two_wheeler', 'Maximum_amount_sanctioned_for_any_Two_wheeler_loan'])

# Convert 'Date of birth' to a datetime object to calculate age if needed
# The dataset has mixed date formats, so we handle it with 'coerce'
df['Date_of_birth'] = pd.to_datetime(df['Date_of_birth'], errors='coerce')

# Convert relevant columns to numeric type
numeric_cols = ['EMI', 'Loan_Amount', 'Tenure', 'Rate_of_interest', 'Customer_age_when_loanwas_taken',
                'No_of_loans', 'No_of_secured_loans', 'No_of_unsecured_loans',
                'Max_amount_sanctioned_in_the_Live_loans', 'No_of_new_loans_in_last_3_months',
                'Total_sanctioned_amount_in_the_secured_Loans_which_are_Live',
                'Total_sanctioned_amount_in_the_unsecured_Loans_which_are_Live',
                'Time_since_last_Personal_loan_taken_in_months',
                'Time_since_first_consumer_durables_loan_taken_in_months',
                'No_of_times_30_days_past_due_in_last_6_months',
                'No_of_times_60_days_past_due_in_last_6_months',
                'No_of_times_90_days_past_due_in_last_3_months', 'Target_variable']

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop rows with any NaN values for the visualizations
df.dropna(subset=numeric_cols, inplace=True)

# Generate and save visualizations
def save_plot(fig, title):
    fig.savefig(f"{title.replace(' ', '_').lower()}.png")
    plt.close(fig)

# 1. Distribution of 'Target_variable'
fig, ax = plt.subplots(figsize=(8, 6))
sns.countplot(x='Target_variable', data=df, ax=ax)
ax.set_title('Distribution of the Target Variable')
save_plot(fig, 'target_variable_distribution')

# 2. Distribution of a few key features
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
sns.histplot(df['Loan_Amount'], bins=30, kde=True, ax=axes[0, 0])
axes[0, 0].set_title('Distribution of Loan Amount')
sns.histplot(df['Customer_age_when_loanwas_taken'], bins=30, kde=True, ax=axes[0, 1])
axes[0, 1].set_title('Distribution of Customer Age')
sns.countplot(x='Gender', data=df, ax=axes[1, 0])
axes[1, 0].set_title('Gender Distribution')
sns.countplot(x='Employment_type', data=df, ax=axes[1, 1])
axes[1, 1].set_title('Employment Type Distribution')
plt.tight_layout()
save_plot(fig, 'key_feature_distributions')

# 3. Correlation Heatmap for numeric variables
corr_matrix = df[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
ax.set_title('Correlation Heatmap')
plt.tight_layout()
save_plot(fig, 'correlation_heatmap')

# 4. Pair Plot for a selected subset of variables
# Selecting a few variables for the pair plot to keep it readable
selected_cols = ['Loan_Amount', 'Tenure', 'Rate_of_interest', 'Customer_age_when_loanwas_taken', 'Target_variable']
sns_plot = sns.pairplot(df[selected_cols], hue='Target_variable', markers=["o", "s"])
sns_plot.fig.suptitle('Pair Plot of Key Features by Target Variable', y=1.02)
sns_plot.savefig('pair_plot.png')

print("\nEDA complete. All plots have been saved to the current directory.")
