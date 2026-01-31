import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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

def load_yaml(yaml_path):
    try:
        with open(yaml_path,'r') as file:
            params=yaml.safe_load(file)
            logger.debug('params.yaml file loaded successfully from %s',yaml_path)
        return params
    except Exception as e:
        logger.error('Unexpected error occured during loading of yaml file %s',e)
        raise

def load_data(url:str)->pd.DataFrame:
    try:
        df=pd.read_csv(url)
        logger.debug('data loaded successfully from %s',url)
        return df
    except Exception as e:
        logger.error('Unexpected error occured during loading url %s',e)
        raise

def data_preprocess(df:pd.DataFrame,test_size:float)->tuple[pd.DataFrame,pd.DataFrame]:
    try:
        train_data,test_data=train_test_split(df,test_size=test_size,random_state=42)
        X_train=train_data.iloc[:,:-1].values
        y_train=train_data.iloc[:,-1].values
        X_test=test_data.iloc[:,:-1].values
        y_test=test_data.iloc[:,-1].values
        logger.debug('train test split successful')

        ss=StandardScaler()
        X_train_scaled=ss.fit_transform(X_train)
        X_test_scaled=ss.transform(X_test)
        logger.debug('standard scaler applied sucessfully')

        train_df=pd.DataFrame(X_train_scaled)
        train_df['placed']=y_train
        test_df=pd.DataFrame(X_test_scaled)
        test_df['placed']=y_test
        logger.debug('train_df and test_df formed successfully')
        return train_df,test_df
    except Exception as e:
        logger.error('Unexpected error occured during data_preprocess')
        raise

def save_data(train_data:pd.DataFrame,test_data:pd.DataFrame,data_path:str)->None:
    try:
        raw_data_path=os.path.join(data_path,'raw')
        os.makedirs(raw_data_path, exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path,'train.csv'),index=False)
        test_data.to_csv(os.path.join(raw_data_path,'test.csv'),index=False)
        logger.debug('data saved successfully at %s',data_path)
    except Exception as e:
        logger.error('Unexpected error occured during saving data %s',e)
        raise

def main():
    try:
        params=load_yaml(yaml_path='./params.yaml')
        url = 'https://raw.githubusercontent.com/campusx-official/toy-datasets/main/student_performance.csv'
        df=load_data(url)

        test_size=params['data_ingestion']['test_size']
        train_data,test_data=data_preprocess(df,test_size)

        save_data(train_data,test_data,data_path='./data')
        logger.debug('data_ingestion step completed successfully')
    except Exception as e:
        logger.error('Unexpected error occured during data ingestion step')
        raise

if __name__=='__main__':
    main()
    