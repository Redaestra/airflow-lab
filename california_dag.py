import sys
import os
from datetime import datetime, timedelta
from airflow import DAG


current_dag_folder = os.path.dirname(os.path.abspath(__file__))
if current_dag_folder not in sys.path:
    sys.path.insert(0, current_dag_folder)


from california_funcs import download_data_func, clear_data_func, train_model_func

try:
    from airflow.providers.standard.operators.python import PythonOperator
except ImportError:
    from airflow.operators.python import PythonOperator

default_args = {
    'owner': 'alexandr',
    'retries': 0,
    'retry_delay': timedelta(minutes=1),
}

with DAG(
    dag_id='california_housing_split_files',
    default_args=default_args,
    description='Lab work: Split files structure',
    start_date=datetime(2023, 1, 1),
    schedule=None,
    catchup=False,
    tags=['lab_mlops']
) as dag:

    task_download = PythonOperator(
        task_id='download_data',
        python_callable=download_data_func
    )

    task_clear = PythonOperator(
        task_id='clear_data',
        python_callable=clear_data_func
    )

    task_train = PythonOperator(
        task_id='train_model',
        python_callable=train_model_func
    )

    task_download >> task_clear >> task_train