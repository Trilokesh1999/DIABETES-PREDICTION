#importing the dependencies 
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn import svm


#importing the dataset 

dataset=pd.read_csv(r'C:\Users\Trilogesh\Desktop\DIABETES PREDICTION\diabetes.csv')

#data analysis

print(dataset.shape)
print(dataset.head())
print(dataset.tail())
print(dataset.isnull().sum())
print(dataset.describe())
print(dataset['Outcome'].value_counts())

#spliting the data into target and feature data

x=dataset.drop(columns='Outcome',axis=1)
y=dataset['Outcome']

print(x)
print(y)

#Standarizing the dataset cause the column values differ too much

scaler=StandardScaler()
stand_data=scaler.fit_transform(x)
x=stand_data

print(x)

#spliting the data into training data and test data

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,stratify=y,random_state=3)
print(x.shape,x_train.shape,x_test.shape)


#traning the data into  supper vector machine model

model=svm.SVC(kernel='linear')
model.fit(x_train,y_train)


#findig the accuracy for my train data

x_train_prediction=model.predict(x_train)
x_train_accuracy=accuracy_score(x_train_prediction,y_train)
print(x_train_accuracy)


#finding the accuracy for my test data

x_test_prediction=model.predict(x_test)
x_test_accuracy=accuracy_score(x_test_prediction,y_test)
print(x_test_accuracy)


#creating a prediction function for the input which return the 

def predicting(data):
    data_num=np.asarray(data)
    data_reshape=data_num.reshape(1,-1)
    prediction=model.predict(data_reshape)
    return prediction

#taking input and predicting the output 


pregnancies=input("Pregnancies --> ")
glucose=input("Glucose --> ")
bloodpressure=input("Blood pressure --> ")
skinthickness=input("Skin Thickness --> ")
insulin=input("Insulin --> ")
bmi=input("BMI --> ")
dpf=input("Diabetes Pedigree Function --> ")
age=input("Age --> ")

n=(pregnancies,glucose,bloodpressure,skinthickness,insulin,bmi,dpf,age)
if predicting(n)== 0:
    print("Not Diabetic ")
else:
    print("Diabetic")