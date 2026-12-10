from airflow import DAG
from airflow.operators.python_operator import PythonOperator 
from airflow.operators.dummy_operator import DummyOperator 
from datetime import datetime, timedelta
import pandas as pd
from pandas import json_normalize 
import requests


# ----------------------------- Python Functions -----------------------

def fetch_divar_cities(): 
    url = "https://api.divar.ir/v1/places/cities"
    response = requests.get(url)
    data = response.json()

    df = json_normalize(data["cities"])
    df_columns = df[[
        "id", 
        "name", 
        "slug", 
        "radius", 
        "default_location.latitude", 
        "default_location.longitude"
    ]]

    df_columns = df_columns.rename(columns = {
        "id": "ID", 
        "name" : "Name", 
        "slug" : "Slug", 
        "radius" : "Radius", 
        "default_location.latitude": "Latitude", 
        "default_location.longitude" : "Longitude"
    }) 
    df_columns.to_csv('/home/vahid/tmp/divar_cities.csv', index=False, encoding='utf-8')  


default_args = {
    "owner" : "Vahid Ghorbani", 
    "depends_on_past": False, 
    "start_date": datetime(2026,11,26, 0,0,0), 
    "email": ["VahidGhorbani@hotmaill.com"], 
    "retries": 2, 
    "retry_delay": timedelta(minutes=1)
}

dag = DAG(
            "Get_Cities_Python", 
            default_args = default_args, 
            schedule_interval = "*/10 * * * *", 
            catchup = False
)

# ------------------------------ Operators ---------------------------------

get_city_list_python = PythonOperator(
    task_id = "Get_Divar_Cities_Python", 
    python_callable= fetch_divar_cities,
    dag = dag
)

task_dummy = DummyOperator(task_id="Dummy_Operator", dag=dag)


# task_1, task_2, task_3, task_4
# task_1 >> [task_2, task_3] >> task_4

get_city_list_python >> task_dummy