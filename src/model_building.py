import pandas as pd
import numpy as np
import os
import pickle
import yaml
import logging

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

from sklearn.ensemble import RandomForestClassifier

def load_yaml(yaml_path:str):
    try:
        with open(yaml_path,'r') as file:
            params=yaml.safe_load(file)
            logger.debug('params.yaml file loaded successfully from %s',yaml_path)
        return params
    except Exception as e:
        logger.error('Unexpected error occured durinh loading of yaml file %s',e)
        raise

def load_data(data_path:str)->tuple[pd.DataFrame,pd.DataFrame]:
    try:
        raw_data_path=os.path.join(data_path,'processed')
        train_df=pd.read_csv(os.path.join(raw_data_path,'train_pca.csv'))
        #test_df=pd.read_csv(os.path.join(raw_data_path,'test_pca.csv'))
        logger.debug('data loaded successfully from %s',data_path)
        return train_df
    except Exception as e:
        logger.error('Unexpected error occured during loading data %s',e)
        raise

def model_building(train_df:pd.DataFrame,**params_mb)->RandomForestClassifier:
    try:
        rf=RandomForestClassifier(**params_mb)
        X_train=train_df.iloc[:,:-1]
        y_train=train_df.iloc[:,-1]
        rf.fit(X_train,y_train)
        logger.debug('Model building successfully')
        return rf
    except Exception as e:
        logger.error('Unexpected error occured during model building %s',e)
        raise

def save_model(rf:RandomForestClassifier,data_path:str)->None:
    try:    
        os.makedirs(data_path, exist_ok=True)
        raw_data_path=os.path.join(data_path,'model.pkl')
        with open(raw_data_path,'wb') as file:
            pickle.dump(rf,file)
    except Exception as e:
        logger.error('Unexpected error occurred during saving of model %s',e)
        raise

def main():
    try:
        params=load_yaml(yaml_path='./params.yaml')
        train_df=load_data(data_path='./data')
        params_mb=params['model_building']
        rf=model_building(train_df,**params_mb)
        save_model(rf,data_path='./models')
        logger.debug('Model building stage completed successfully')
    except Exception as e:
        logger.error('Unexpected error occured during model_building stage')

if __name__=='__main__':
    main()