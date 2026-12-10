from airflow import DAG
from airflow.operators.bash_operator import BashOperator 
from airflow.operators.dummy_operator import DummyOperator
from datetime import datetime, timedelta

default_args = {
    "owner" : "Vahid Ghorbani", 
    "depends_on_past": False, 
    "start_date": datetime(2026,11,26, 0,0,0), 
    "email": ["VahidGhorbani@hotmaill.com"], 
    "retries": 2, 
    "retry_delay": timedelta(minutes=1)
}

dag = DAG("Get_City_List", default_args= default_args, schedule_interval="*/5 * * * *", catchup= False)

get_city_list = BashOperator(
    task_id = "Get_Divar_City_List", 
    bash_command = '''/usr/bin/curl -s -H 'User-Agent:Mozilla/5.0' https://api.divar.ir/v1/places/cities | /usr/bin/jq -r '"ID,Name,Slug,Radius,Latitude,Longitude", (.cities[] | [.id, .name, .slug, .radius, .default_location.latitude, .default_location.longitude] | @csv)' > /home/vahid/source/divar_cities.csv
''', dag = dag
)

task_dummy = DummyOperator(task_id="Dummy_Operator", dag= dag )

# DAG Structure
# Sequential  

get_city_list >> task_dummy


