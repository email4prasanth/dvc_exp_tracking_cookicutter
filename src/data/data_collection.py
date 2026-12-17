# data collction
import numpy as np
import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split

def read_params(params_file_path:str) -> dict:
    try:
        with open(params_file_path) as file:
             params = yaml.safe_load(file)
        return params
    except Exception as e:
            print(f"Error in reading params:{e}")

def split_data(data: pd.DataFrame,test_size:float) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
       return train_test_split(data,test_size=test_size, random_state=22)
    except Exception as e:
            print(f"Error in spliting data:{e}")

def save_data(data:pd.DataFrame, path:str):
    try:
         data.to_csv(path)
    except Exception as e:
                print(f"Error in saving data:{e}")
          

def main():
    data_file_path = r"data\water_potability.csv"
    params_file_path = "./params.yaml"
    raw_data_file_path = "./data/raw"
    try:
        # load data
        data = pd.read_csv(data_file_path)
        params = read_params(params_file_path)
        test_size = params["data_collection"]["test_size"]
        train_data, test_data =  split_data(data,test_size)
        # create raw data path to store
        os.makedirs(raw_data_file_path,exist_ok=True)
        save_data(train_data, os.path.join(raw_data_file_path, "train_raw_data.csv"))
        save_data(test_data, os.path.join(raw_data_file_path, "test_raw_data.csv"))

    except Exception as e:
        print(f"Error in data collection:{e}")


if __name__ == "__main__":
    main()