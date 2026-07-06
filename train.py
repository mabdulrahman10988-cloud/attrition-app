import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import confusion_matrix, classification_report
import joblib

df =pd.read_csv("https://raw.githubusercontent.com/nelson-wu/employee-attrition-ml/master/WA_Fn-UseC_-HR-Employee-Attrition.csv")
# print(df.shape)
# print(df.head())
# print(df["Attrition"].value_counts())
# print(df.nunique())
#Dropping Useless Coloumns
df=df.drop(["EmployeeCount","EmployeeNumber","Over18","StandardHours"],axis=1)
#Feautures
X=df.drop("Attrition",axis=1)
#Target
y=df["Attrition"].map({"Yes":1,"No":0})

# automatically find text columns (dtype = object) and number columns
categorical_cols = X.select_dtypes(include="object").columns.tolist()
numerical_cols = X.select_dtypes(include="number").columns.tolist()

#print("TEXT columns:", categorical_cols)
#print("NUMBER columns:", numerical_cols)
#checking if there are any missing values in the dataset
#print(df.isnull().sum())


preprocessor = ColumnTransformer([
    ("cats", OneHotEncoder(), categorical_cols),
    ("nums", StandardScaler(), numerical_cols)
])
pipe = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(random_state=42, class_weight="balanced"))
])
#Cross Validation
scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
print("Cross-val average:", scores.mean())
# --- split into train and test ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)# --- train the whole pipeline on raw data ---
pipe.fit(X_train, y_train)
# print("Training done!")
# print("Test accuracy:", pipe.score(X_test, y_test))

predictions = pipe.predict(X_test)

# print(confusion_matrix(y_test, predictions))
# print(classification_report(y_test, predictions))
# get the probability of leaving for each test employee
probs = pipe.predict_proba(X_test)[:, 1]

# flag as "leaver" if probability > 0.25 (instead of default 0.50)
custom_predictions = (probs > 0.25).astype(int)


print(confusion_matrix(y_test, custom_predictions))
print(classification_report(y_test, custom_predictions))

joblib.dump(pipe, "attrition_model.pkl")
print("Model saved!")
