import pandas as pd
import numpy as np
import os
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

from sklearn.decomposition import PCA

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
        raw_data_path=os.path.join(data_path,'raw')
        train_data=pd.read_csv(os.path.join(raw_data_path,'train.csv'))
        test_data=pd.read_csv(os.path.join(raw_data_path,'test.csv'))
        logger.debug('data loaded successfully from %s',data_path)
        return train_data,test_data
    except Exception as e:
        logger.error('Unexpected error occured during loading data %s',e)
        raise

def data_processing(train_data:pd.DataFrame,test_data:pd.DataFrame,n_components:int)->tuple[pd.DataFrame,pd.DataFrame]:
    try:
        pca=PCA(n_components=n_components)
        X_train=train_data.iloc[:,:-1].values
        y_train=train_data.iloc[:,-1].values
        X_test=test_data.iloc[:,:-1].values
        y_test=test_data.iloc[:,-1].values
        train_df=pd.DataFrame(pca.fit_transform(X_train))
        train_df['placed']=y_train
        test_df=pd.DataFrame(pca.transform(X_test))
        test_df['placed']=y_test
        logger.debug('train_df and test_df formed successfully')
        return train_df,test_df
    except Exception as e:
        logger.error('Unexpected error occured during data_preprocess')
        raise

def save_data(train_df,test_df,data_path):
    try:
        raw_data_path=os.path.join(data_path,'processed')
        os.makedirs(raw_data_path, exist_ok=True)
        train_df.to_csv(os.path.join(raw_data_path,'train_pca.csv'))
        test_df.to_csv(os.path.join(raw_data_path,'test_pca.csv'))
        logger.debug('data saved successfully at %s',data_path)
    except Exception as e:
        logger.error('Unexpected error occured during saving data %s',e)
        raise

def main():
    try:
        params=load_yaml(yaml_path='./params.yaml')
        train_data,test_data=load_data(data_path='./data')
        n_components=params['feature_engineering']['n_components']
        train_df,test_df=data_processing(train_data,test_data,n_components)
        save_data(train_df,test_df,data_path='./data')
        logger.debug('data_ingestion step completed successfully')
    except Exception as e:
        logger.error('Unexpected error occured during data ingestion step')
        raise

if __name__=='__main__':
    main()