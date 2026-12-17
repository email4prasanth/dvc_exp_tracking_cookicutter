# data_preprocessing
from src.data.data_collection import os, yaml, np, pd, read_params, split_data, save_data

def missing_mean_value(data: pd.DataFrame) -> pd.DataFrame:
    try:
        for column in data:
            mean_value = data[column].mean()
            if data[column].isnull().any():
                data.fillna({column:mean_value})
        return data
            
    except Exception as e:
        print(f"Error in missing mean value:{e}")
def main():
    raw_data_path="data/raw"
    processed_data_path = "./data/processed"
    try:
        train_raw_data = pd.read_csv(os.path.join(raw_data_path, "train_raw_data.csv"))
        test_raw_data = pd.read_csv(os.path.join(raw_data_path, "test_raw_data.csv"))
        train_processed_data = missing_mean_value(train_raw_data)
        test_processed_data = missing_mean_value(test_raw_data)
        # create processed data path
        os.makedirs(processed_data_path)
        save_data(train_processed_data, os.path.join(processed_data_path,"train_processed_data.csv"))
        save_data(test_processed_data, os.path.join(processed_data_path,"test_processed_data.csv"))

    except Exception as e:
        print(f"Error in data preprocessing:{e}")

if __name__ == "__main__":
    main()