import pandas as pd
import numpy as np
import os
import pickle
import json
import yaml

from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score
from sklearn.ensemble import RandomForestClassifier
import logging
from dvclive import Live

logger=logging.getLogger('data_ingestion')
logger.setLevel('DEBUG')

console_handler=logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler=logging.FileHandler('data_ingestion.log')
file_handler.setLevel('ERROR')

formatter=logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_params(params_path):
    with open(params_path,'r') as file:
        params=yaml.safe_load(file)
    return params

def load_model(model_path:str)->RandomForestClassifier:
    try:
        raw_data_path=os.path.join(model_path,'model.pkl')
        with open(raw_data_path,'rb') as file:
            model=pickle.load(file)
            logger.debug('Model loaded successfully from path %s',model_path)
        return model
    except Exception as e:
        logger.error('Unexpected error occured during model loading %s',e)
        raise

def load_data(data_path:str)->pd.DataFrame:
    try:
        raw_data_path=os.path.join(data_path,'processed')
        test_df=pd.read_csv(os.path.join(raw_data_path,'test_pca.csv'))
        logger.debug('Data loaded successfully from path %s',data_path)
        return test_df
    except Exception as e:
        logger.error('Unexpected error occured during loading data %s',e)
        raise

def model_eval(model:RandomForestClassifier,test_df:pd.DataFrame)->dict:
    try:
        X_test=test_df.iloc[:,:-1].values
        y_test=test_df.iloc[:,-1].values
        y_pred=model.predict(X_test)
        logger.debug('Prediction done')

        acc=accuracy_score(y_test,y_pred)
        f1=f1_score(y_test,y_pred)
        recall=recall_score(y_test,y_pred)
        precision=precision_score(y_test,y_pred)
        logger.debug('Metrics calculated')

        eval_metrics={
            'accuracy_score':acc,
            'f1_score':f1,
            'recall_score':recall,
            'precision_score':precision
        }
        return eval_metrics
    except Exception as e:
        logger.error('Unexpected error occured during model evaluation %s',e)
        raise

def save_metrics(eval_metrics:dict,metric_path:str)->None:
    try:
        os.makedirs(metric_path, exist_ok=True)
        raw_data_path=os.path.join(metric_path,'metrics.json')
        with open(raw_data_path,'w') as file:
            json.dump(eval_metrics,file)
            logger.debug('metrics.json created successfully')
    except Exception as e:
        logger.error('Unexpected error occured during saving metrics %s',e)


def main():
    try:
        params=load_params(params_path='./params.yaml')
        model=load_model(model_path='./models')
        test_df=load_data(data_path='./data')
        eval_metrics=model_eval(model,test_df)
        save_metrics(eval_metrics,metric_path='./reports')
        logger.debug('Model evaluation step completed successfuly')

        with Live(save_dvc_exp=True) as live:
    
            live.log_metric('accuracy_score',eval_metrics['accuracy_score'])
            live.log_metric('f1_score',eval_metrics['f1_score'])
            live.log_metric('recall_score',eval_metrics['recall_score'])
            live.log_metric('precision_score',eval_metrics['precision_score'])

            for param,value in params.items():
                for key,val in value.items():
                    live.log_param(f'{param}_{key}',val)


    except Exception as e:
        logger.error('Unexpected error occured during model evaluation step')
        raise


if __name__=='__main__':
    main()