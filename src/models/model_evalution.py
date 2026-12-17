# model evaluation
from src.models.model_building import os, pd, np, pickle
import json
from sklearn.metrics import f1_score, accuracy_score, recall_score, precision_score
from dvclive import Live
def calulate_metrics(y_test, y_pred):
    with Live(save_dvc_exp=True) as live:
        metrics =  {
            'f1-score' : f1_score(y_test, y_pred),
            'acc-score' : accuracy_score(y_test, y_pred),
            'recall-score': recall_score(y_test, y_pred), 
            'prec-score': precision_score(y_test, y_pred)
        }
        for key, vlues in metrics.items():
            live(key, vlues)
        return metrics

def main():
    model_path = "model/model.pkl"
    metrics_path = "reports/metrics.json"
    try:
        test_model_data_path = r"./data/processed/test_processed_data.csv"
        test_model_data = pd.read_csv(test_model_data_path)
        x_test = test_model_data.iloc[:,0:-1].values
        y_test = test_model_data.iloc[:,-1].values
        y_pred = pickle.load(open(model_path, "rb")).predict(x_test)
        
        # store the metrics
        mertics = calulate_metrics(y_test, y_pred)
        with open(metrics_path, "w") as file: 
            json.dump(mertics, file, indent=4)
    except Exception as e:
        print (f"Error in model evaluation : {e}")

if __name__ == "__main__":
    main()