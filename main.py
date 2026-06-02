"""
AI Job Market Dataset: Data Cleaning & Comprehensive Analysis
Author: Assistant
Date: 2026-05-30
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. LOAD DATA
# ------------------------------
file_path = r"D:\dataanalysis projecet\Python [roject data set\archive (8)\ai_job_market_dataset.csv"
df = pd.read_csv(file_path)

print("Original dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# ------------------------------
# 2. DATA CLEANING
# ------------------------------
print("\n" + "="*50)
print("DATA CLEANING")
print("="*50)

# 2.1 Missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())
# No missing values in this dataset, but we keep the step for robustness
df.dropna(inplace=True)  # if any

# 2.2 Duplicates
print(f"\nDuplicate rows: {df.duplicated().sum()}")
df.drop_duplicates(inplace=True)

# 2.3 Data types
print("\nData types before conversion:")
print(df.dtypes)

# Ensure Year is integer
df['Year'] = df['Year'].astype(int)

# Ensure Salary_USD is numeric (already is)
df['Salary_USD'] = pd.to_numeric(df['Salary_USD'], errors='coerce')

# Convert Remote to categorical (Yes/No)
df['Remote'] = df['Remote'].astype('category')

# 2.4 Standardize categorical columns (trim spaces, capitalize consistently)
categorical_cols = ['Job_Title', 'Country', 'Company_Type', 'Experience_Level', 'Top_Skill']
for col in categorical_cols:
    df[col] = df[col].str.strip().str.title()  # e.g., "Data Scientist" stays, "NLP Engineer" etc.

# 2.5 Map Experience_Level to ordinal for analysis
exp_order = {'Entry': 0, 'Mid': 1, 'Senior': 2, 'Freelance': 1}  # Freelance treated as mid-level
df['Exp_Level_Ordinal'] = df['Experience_Level'].map(exp_order)

# 2.6 Outlier detection and handling for Salary_USD
# Using IQR method
Q1 = df['Salary_USD'].quantile(0.25)
Q3 = df['Salary_USD'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = df[(df['Salary_USD'] < lower_bound) | (df['Salary_USD'] > upper_bound)]
print(f"\nNumber of salary outliers (IQR): {len(outliers)}")
print(f"Salary range: ${df['Salary_USD'].min():,.0f} - ${df['Salary_USD'].max():,.0f}")
# For analysis we keep outliers but can cap them if needed. We'll keep as is.

# 2.7 Create a cleaned copy
df_clean = df.copy()

print("\nData cleaning completed. Final shape:", df_clean.shape)

# ------------------------------
# 3. DESCRIPTIVE STATISTICS
# ------------------------------
print("\n" + "="*50)
print("DESCRIPTIVE STATISTICS")
print("="*50)

print("\nSalary overall statistics:")
print(df_clean['Salary_USD'].describe())

print("\nSalary by Experience Level:")
print(df_clean.groupby('Experience_Level')['Salary_USD'].describe())

print("\nSalary by Remote status:")
print(df_clean.groupby('Remote')['Salary_USD'].mean().sort_values(ascending=False))

# ------------------------------
# 4. EXPLORATORY DATA ANALYSIS (EDA) & VISUALIZATIONS
# ------------------------------
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# 4.1 Salary distribution histogram
plt.figure()
sns.histplot(df_clean['Salary_USD'], bins=50, kde=True, color='blue')
plt.title('Distribution of Annual Salary (USD)')
plt.xlabel('Salary (USD)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('salary_distribution.png')
plt.show()

# 4.2 Salary boxplot by Experience Level
plt.figure()
sns.boxplot(data=df_clean, x='Experience_Level', y='Salary_USD', order=['Entry', 'Mid', 'Senior'])
plt.title('Salary by Experience Level')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('salary_by_experience.png')
plt.show()

# 4.3 Salary by Remote vs On-site
plt.figure()
sns.barplot(data=df_clean, x='Remote', y='Salary_USD', errorbar='sd', palette='pastel')
plt.title('Average Salary: Remote vs On-site')
plt.savefig('salary_remote.png')
plt.show()

# 4.4 Top 10 Job Titles by average salary
top_jobs = df_clean.groupby('Job_Title')['Salary_USD'].mean().sort_values(ascending=False).head(10)
plt.figure()
top_jobs.plot(kind='bar', color='teal')
plt.title('Top 10 Highest Paying Job Titles')
plt.ylabel('Average Salary (USD)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('top_jobs_salary.png')
plt.show()

# 4.5 Average salary by Country (top 10)
country_salary = df_clean.groupby('Country')['Salary_USD'].mean().sort_values(ascending=False).head(10)
plt.figure()
country_salary.plot(kind='bar', color='coral')
plt.title('Average Salary by Country (Top 10)')
plt.ylabel('USD')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('salary_by_country.png')
plt.show()

# 4.6 Salary trend over years
yearly_salary = df_clean.groupby('Year')['Salary_USD'].mean().reset_index()
plt.figure()
sns.lineplot(data=yearly_salary, x='Year', y='Salary_USD', marker='o')
plt.title('Average Salary Trend (2022-2026)')
plt.ylabel('Mean Salary (USD)')
plt.grid(True)
plt.tight_layout()
plt.savefig('salary_trend.png')
plt.show()

# 4.7 Top skills by average salary
top_skills = df_clean.groupby('Top_Skill')['Salary_USD'].mean().sort_values(ascending=False).head(10)
plt.figure()
top_skills.plot(kind='bar', color='purple')
plt.title('Top 10 Skills with Highest Average Salary')
plt.ylabel('Average Salary (USD)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('salary_by_skill.png')
plt.show()

# 4.8 Company type comparison
plt.figure()
sns.barplot(data=df_clean, x='Company_Type', y='Salary_USD', errorbar='sd', palette='Set2')
plt.title('Average Salary by Company Type')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('salary_by_company_type.png')
plt.show()

# 4.9 Correlation heatmap (numeric features only)
numeric_cols = ['Year', 'Salary_USD', 'Exp_Level_Ordinal']
corr = df_clean[numeric_cols].corr()
plt.figure(figsize=(6,4))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()

# 4.10 Count of job postings per year
job_counts = df_clean['Year'].value_counts().sort_index()
plt.figure()
job_counts.plot(kind='bar', color='olive')
plt.title('Number of Job Records per Year')
plt.xlabel('Year')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('jobs_per_year.png')
plt.show()

# ------------------------------
# 5. ADVANCED ANALYSES
# ------------------------------
print("\n" + "="*50)
print("ADVANCED ANALYSES")
print("="*50)

# 5.1 Salary differences: Remote vs On-site by Experience Level
print("\nRemote vs On-site salary by Experience Level:")
print(df_clean.groupby(['Experience_Level', 'Remote'])['Salary_USD'].mean().unstack())

# 5.2 Top 3 skills per job title (most frequent skill)
print("\nMost frequent skill for each job title:")
for job in df_clean['Job_Title'].unique():
    skill_mode = df_clean[df_clean['Job_Title']==job]['Top_Skill'].mode()
    if not skill_mode.empty:
        print(f"{job}: {skill_mode.values[0]}")

# 5.3 Year-over-year salary growth for each job title (sample)
print("\nYearly salary growth for Data Scientist (example):")
ds_data = df_clean[df_clean['Job_Title']=='Data Scientist'].groupby('Year')['Salary_USD'].mean()
if len(ds_data) > 1:
    print(ds_data)
    print(f"Growth from {ds_data.index.min()} to {ds_data.index.max()}: {((ds_data.iloc[-1]/ds_data.iloc[0])-1)*100:.1f}%")

# 5.4 Outlier analysis: countries with highest salary variance
country_std = df_clean.groupby('Country')['Salary_USD'].std().sort_values(ascending=False).head(5)
print("\nCountries with highest salary variability (std dev):")
print(country_std)

# 5.5 Freelance vs Full-time salary comparison
freelance_salary = df_clean[df_clean['Company_Type']=='Freelance']['Salary_USD'].mean()
fulltime_salary = df_clean[df_clean['Company_Type']!='Freelance']['Salary_USD'].mean()
print(f"\nAverage Salary - Freelance: ${freelance_salary:,.0f}")
print(f"Average Salary - Full-time (Startup/Big Tech): ${fulltime_salary:,.0f}")

# ------------------------------
# 6. PREDICTIVE MODEL (optional)
# ------------------------------
print("\n" + "="*50)
print("SIMPLE PREDICTION MODEL (Linear Regression)")
print("="*50)

# Prepare features
features = ['Year', 'Exp_Level_Ordinal', 'Remote_encoded', 'Country_encoded', 'Job_Title_encoded', 'Company_Type_encoded', 'Top_Skill_encoded']
# Encode categorical variables
le_country = LabelEncoder()
le_job = LabelEncoder()
le_company = LabelEncoder()
le_skill = LabelEncoder()
le_remote = LabelEncoder()

df_clean['Remote_encoded'] = le_remote.fit_transform(df_clean['Remote'])
df_clean['Country_encoded'] = le_country.fit_transform(df_clean['Country'])
df_clean['Job_Title_encoded'] = le_job.fit_transform(df_clean['Job_Title'])
df_clean['Company_Type_encoded'] = le_company.fit_transform(df_clean['Company_Type'])
df_clean['Top_Skill_encoded'] = le_skill.fit_transform(df_clean['Top_Skill'])

X = df_clean[['Year', 'Exp_Level_Ordinal', 'Remote_encoded', 'Country_encoded', 'Job_Title_encoded', 'Company_Type_encoded', 'Top_Skill_encoded']]
y = df_clean['Salary_USD']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Linear regression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred = lr.predict(X_test_scaled)

print(f"R² Score: {r2_score(y_test, y_pred):.3f}")
print(f"Mean Absolute Error: ${mean_absolute_error(y_test, y_pred):,.0f}")

# Feature importance (coefficients)
coeffs = pd.Series(lr.coef_, index=X.columns)
print("\nFeature importance (absolute coefficients):")
print(coeffs.abs().sort_values(ascending=False))

# ------------------------------
# 7. EXPORT CLEANED DATA (optional)
# ------------------------------
df_clean.to_csv('ai_job_market_dataset_cleaned.csv', index=False)
print("\nCleaned dataset saved as 'ai_job_market_dataset_cleaned.csv'")
print("All visualizations saved as PNG files in current directory.")
print("\nAnalysis completed successfully.")