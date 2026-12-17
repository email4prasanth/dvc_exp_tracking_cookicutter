- 
```sh
dvc stage add --force `
-n data-collection `
-d .\src\data\data_preprocessing.py `
-o .\data\raw\ `
py .\src\data\data_preprocessing.py 
```
- update src\data\data_preprocessing.py with src.data.data_collection
```sh
 dvc stage add --force `
-n data-preprocessing `
-d .\data\raw\ `
-d .\src\data\data_preprocessing.py `
-o .\data\processed\ `
py -m src.data.data_preprocessing   
```
- update src\models\model_building.py with src.data.data_preprocessing
```sh
dvc stage add --force `
-n model-building `    
-d .\src\models\model_building.py `
-o .\model\model.pkl `               
py -m src.models.model_building
```
- update src\models\model_evalution.py with src.models.model_building 
```sh
dvc stage add --force `
-n model-evalution `
-d .\src\models\model_building.py `
-d .\model\model.pkl `
--metrics reports/metrics.json `
py -m src.models.model_evalution
```
- update
```sh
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
```
- https://github.com/email4prasanth/MLOps_Notes/blob/master/08.%20Experiments%20Tracking%20DVC.md