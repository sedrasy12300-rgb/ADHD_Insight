import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split ,GridSearchCV ,StratifiedKFold,cross_validate
from sklearn.pipeline import Pipeline 
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score , confusion_matrix ,classification_report 


df = pd.read_csv("patient_info.csv",sep=";")


df["ACC_TIME"] =df["ACC_TIME"].fillna(0)
df["ACC_DAYS"] =df["ACC_DAYS"].fillna(0)
df["HRV_TIME"] =df["HRV_TIME"].fillna(0)
df["HRV_HOURS"] = df["HRV_HOURS"].fillna(0)
df["MED_Antidepr"] =df["MED_Antidepr"].fillna(0)
df["MED_Moodstab"] =df["MED_Moodstab"].fillna(0)
df["MED_Antipsych"] =df["MED_Antipsych"].fillna(0)
df["MED_Anxiety_Benzo"] =df["MED_Anxiety_Benzo"].fillna(0)
df["MED_Sleep"] =df["MED_Sleep"].fillna(0)
df["MED_Analgesics_Opioids"] =df["MED_Analgesics_Opioids"].fillna(0)
df["MED_Stimulants"] =df["MED_Stimulants"].fillna(0)



Text_columns =df.select_dtypes(include="object").columns
df=pd.get_dummies(df,columns=Text_columns,drop_first=True,dtype=int)


print(df.head(10))
print(df.info())
print(df.shape)
# print(df.columns.tolist())

x =df[["AGE","SEX","WURS","ASRS","MADRS","HADS_A","HADS_D","CT","SUBSTANCE","BIPOLAR","ANXIETY"]]
y =df["ADHD"]


x_train ,x_test ,y_train, y_test =train_test_split(x,y,test_size=0.2,random_state=42)

cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)



xgb_model =XGBClassifier(random_state=42)

pip =Pipeline([("imputer",(SimpleImputer(strategy="median"))),("model",XGBClassifier(random_state=42))])



prama_grid ={
    "model__max_depth" :[2,3,4,6],
    "model__n_estimators":[100,200,400,500]
}
grid =GridSearchCV(pip,param_grid=prama_grid,scoring="recall",cv=cv)

grid.fit(x_train,y_train)
y_grid =grid.predict(x_test)

joblib.dump(grid.best_estimator_,"adhd_model.pkl")
model =joblib.load("adhd_model.pkl")

print("beste stimator : ",grid.best_estimator_)
print("beste params : ",grid.best_params_)
print("beste score",grid.best_score_)


print(accuracy_score(y_test,y_grid))
print(confusion_matrix(y_test,y_grid))
print(classification_report(y_test,y_grid))

scores =cross_validate(grid,x_train,y_train,cv=cv,scoring=["accuracy","recall","precision","f1"])
for metric in scores:
    if metric.startswith("test_"):
        print(metric,scores[metric].mean())

importance =pd.DataFrame({
    "Future": x_train.columns,
    "Importance": grid.best_estimator_.named_steps["model"].feature_importances_
})

importance =importance.sort_values(by="Importance",ascending=False)

print(importance.head(20))