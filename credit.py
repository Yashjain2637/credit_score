import pandas as pd
import numpy as np
df=pd.read_csv('C:\\Users\\Lenovo\\Desktop\\test-paper\\credit_scoring - credit_scoring.csv')
print(df.head(3))

from sklearn.model_selection import train_test_split
print(df.info())

print(df.isnull().sum())

x = df.drop(columns=['Type of Loan'])
y = df['Type of Loan']

numerical_data = x.select_dtypes(exclude='object').columns
categorical_data = x.select_dtypes(include='object').columns

print(numerical_data)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.compose import ColumnTransformer

x_train , x_test , y_train , y_test = train_test_split(x,y, test_size = 0.2 , random_state=42)

transformer = ColumnTransformer(transformers=[
                           ('tnf1',StandardScaler(),numerical_data),
                           ('tnf2',OneHotEncoder(handle_unknown='ignore'),categorical_data)],
                            remainder='passthrough')

print(transformer.fit_transform(x_train).shape)