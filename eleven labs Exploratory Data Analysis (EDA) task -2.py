#Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Improve plot appearance
sns.set_style("whitegrid")

#Load Dataset
df = pd.read_csv(r"C:\Users\rahul\Downloads\archive (2)\Titanic-Dataset.csv")
print(df.head())

#Basic Data Exploration
print("Shape of Dataset;", df.shape)

print("\nDataset Information:")
print(df.info())

print("\nColumn Names:")
print(df.columns)

print("\nMissing Valus;")
print(df.isnull().sum())

print("\nSummary Statistics:")
print(df.describe())

#Data Cleaning
# Fill missing Age values with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill Embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace = True)

# Drop Cabin column (many missing values)
                      
df.drop('Cabin', axis=1, inplace=True)

print(df.isnull().sum())
                      
#Histograms for Numerical Features
df.hist(figsize=(12,8))
plt.tight_layout()
plt.show()
                      
#Boxplots for Outlier Detection
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
sns.boxplot(y=df['Age'])
plt.title("Age Boxplot")

plt.subplot(1,2,2)
sns.boxplot(y=df['Fare'])
plt.title("Fare Boxplot")

plt.tight_layout()
plt.show()
                      
#Survival Count
sns.countplot(x='Survived', data=df)
plt.title("Survival Distribution")
plt.show()

#Gender vs Survival
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Gender vs Survival")
plt.show()


#Passenger Class vs Surviva
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Passenger Class vs Survival")
plt.show()


#Correlation Matrix
numeric_df = df.select_dtypes(include=['number'])

plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(),
            annot=True,
            cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

#Pairplot
sns.pairplot(df[['Survived','Age','Fare','Pclass']])
plt.show()

#Age Distribution by Survival
plt.figure(figsize=(8,5))

sns.histplot(data=df,
             x='Age',
             hue='Survived',
             kde=True,
             bins=30)

plt.title("Age Distribution by Survival")
plt.show()                
