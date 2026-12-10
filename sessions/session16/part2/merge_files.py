from airflow import DAG
from airflow.operators.python_operator import PythonOperator 
from airflow.operators.bash_operator import BashOperator 
from datetime import datetime, timedelta
import pandas as pd
import csv 

# -----------------------------------------------------------------

default_args = {
    "owner" : "Vahid Ghorbani", 
    "depends_on_past": False, 
    "start_date": datetime(2026,11,26,0,0,0),
    "retries":3,
    "retry_delay": timedelta(minutes=5), 
    "email": ["VahidGhorbani@hotmail.com"]
}

# Global Variable 

source = "/home/vahid/merge"
destination = "/home/vahid/destination"

dag = DAG(
        "Merge_Files", 
        default_args = default_args, 
        schedule_interval = "*/15 * * * *", 
        catchup= False, 
        template_searchpath="/home/vahid/scripts"
)

# ------------------------------ Python Function -------------------------------------------------------

def convert_files_to_csv(**kwargs):
    with open(f'{source}/combined.txt') as fin, open(f'{destination}/destination.csv', mode='w') as fout: 
        reader = csv.reader(fin, delimiter='\t')
        writer = csv.writer(fout, delimiter=',')

        fout.write("From,Currency,DateTime,To \n")
        writer.writerows(reader)

def end_of_operation(): 
    print("The Operation Completed Successfully! ")

# ------------------------------- Operators -----------------------------------------------
combine_txt_files = BashOperator(
    task_id = "Combine-TXT-Files", 
    bash_command = "combine_txt_files.sh", 
    dag=dag
)

convert_to_csv = PythonOperator(
    task_id = "Convert_Hourly_TXT_TO_CSV", 
    python_callable = convert_files_to_csv, 
    provide_context=True, 
    dag = dag
)

completion_operation = PythonOperator(
    task_id = "CompletionOperation", 
    python_callable = end_of_operation, 
    dag=dag 
)

# ------------------------------- DAG Structure -----------------------------------

combine_txt_files >> convert_to_csv >> completion_operation





