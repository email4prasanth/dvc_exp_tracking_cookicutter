# model building
from src.data.data_preprocessing import os, pd, np, yaml, save_data, read_params, split_data
import pickle
from sklearn.ensemble import RandomForestClassifier

def model_build(x_train: pd.DataFrame, y_train: pd.date_range, n_estimators:int) -> RandomForestClassifier:
    try:
        clf = RandomForestClassifier(n_estimators)
        clf.fit(x_train, y_train)
        return clf
    except Exception as e:
        print(f"Error in model building with x,y and estimators: {e}")        

def store_model(model: RandomForestClassifier, model_path:str):
    if model is None:
        raise ValueError("Refusing to save a None model")
    with open(model_path,"wb") as file:
        pickle.dump(model,file)
         
def main():
    params_data_path = "params.yaml"
    model_path = "model/model.pkl"
    try:
        params = read_params(params_data_path)
        n_estimators = params["model_building"]["n_estimators"]
        train_processed_data_path = r"./data/processed/train_processed_data.csv" # path
        train_processed_data = pd.read_csv(train_processed_data_path)
        x_train = train_processed_data.iloc[:,0:-1].values
        y_train = train_processed_data.iloc[:,-1].values
        model = model_build(x_train, y_train, n_estimators)
        store_model(model, model_path)
    except Exception as e:
        print(f"Error in building model: {e}")

if __name__ == "__main__":
    main()