# CRISP
from unittest import result
from zoneinfo import reset_tzpath

import joblib
# Business Understanding
# Data Understanding
# Data Preparation
# Modeling
# Deployment => joblib, pickle


# region Import Libraries

# NLTK => Natural Language ToolKit
# NLP

import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfTransformer, CountVectorizer
from nltk.corpus import stopwords
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
import string

_SESSION = Path(__file__).resolve().parent
# Same TSV as Session 9; columns are label and message, no header row.
_SMS = _SESSION.parent / "session9" / "datasets" / "SMSSpamCollection"

# endregion

# C:\Users\User\AppData\Roaming\nltk_data

# nltk.download('stopwords')
# nltk.download('punkt')
# nltk.download('wordnet')

# nltk.download('all')

# df = pd.read_csv('files/SMSSpamCollection', delimiter='\t')
df = pd.read_csv(_SMS,
                 sep='\t',
                 # header=None
                 names=['Label', 'Message']
                 )

# delimiter, separator = ','
# print(df)

# Feature Extraction: Unstructured
# CNN

# دارد؟ آیا تعداد کاراکترها رابطه مستقیمی با ham یا Spam

# print(df.columns)
# df.add("lenOfMessage") # Alvandi
# print(df.columns)

# df["Vahid"] = "Vahid Ghorbani"
# print(df.head(10).to_string())

# df["LenOfMessage"] = len(df["Message"])

# df["LenOfMessage"] = df["Message"].apply(len)
# print(df.head(10).to_string())
#
# sns.histplot(data=df, x="LenOfMessage", hue="Label")
# plt.xlim(400,600)
# plt.ylim(0,20)
# plt.show()
#
# print(df["Label"].value_counts())

# print(df.nlargest(5, "LenOfMessage"))

# print(df.query("LenOfMessage == 910").to_string())

'''
For me the love should start with attraction.
i should feel that I need her every time around me.
she should be the first thing which comes in my thoughts.
I would start the day and end it with her.
she should be there every time I dream.
love will be then when my every breath has her name.
my life should happen around her.
my life will be named to her.
I would cry for her.
will give all my happiness and take all her sorrows.
I will be ready to fight with anyone for her.
I will be in love when I will be doing the craziest things for her.
love will be when I don't have to proove anyone that my girl is the most beautiful lady on the whole planet.
I will always be singing praises for her.
love will be when I start up making chicken curry and end up makiing sambar.
life will be the most beautiful then.will get every morning and thank god for the day because she is with me.
I would like to say a lot..will tell later.. 
'''


# همگن
# Text Processing => تمامی حروف کوچک شود

def text_process(mess: str):
    mess = mess.lower()
    nopunct = [char for char in mess if char not in string.punctuation]
    # ['p', 'r', 'o', 'd', 'u', 'c', 't', 'm', '1', '1', '0']
    nopunct = ''.join(nopunct)
    return [word for word in nopunct.split() if word not in stopwords.words('english')]


# import string
# print(string.punctuation) # !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
# List Comprehensive

# product_name = "Product_M110"
# print(text_process(product_name))

# هر افراطی، تفریطی بدنبال دارد و بالعکس

# Code => BOW


# salammmmmmm khoooooobiiiiiiiiii?
# wordnet

bow = CountVectorizer(analyzer=text_process).fit(df["Message"])
df_bow = bow.transform(df["Message"])

# print(df_bow)
# VectorDB
# مصالحه
# spam,ham

# TFIDF
tfidf_transformer = TfidfTransformer().fit(df_bow)
df_bow_tfidf =  tfidf_transformer.transform(df_bow)
# Model
# Best Practice => Naive Bays
# Classification:
spam_detector = MultinomialNB().fit(df_bow_tfidf, df["Label"])
# all_prediction = spam_detector.predict(df_bow_tfidf)
# print(all_prediction)
# pipeline
# function => output => input
# orchestration
# pipeline
# text_process
# bow
# tfidf
# nb

# pipeline = Pipeline([
#     ("bow", CountVectorizer(analyzer=text_process)),
#     ("tfidf", TfidfTransformer()),
#     ("classifier", MultinomialNB()),
# ])
#
# pipeline.fit(df["Message"], df["Label"])


# prediction
    # Singleton Prediction
    # Batch Prediction

# def singleton_prediction(message_text:str):
#     prediction = pipeline.predict([message_text])
#     probability = pipeline.predict_proba([message_text])
#     if prediction[0] == 'spam':
#         result = 'spam'
#     else:
#         result = 'ham'
#
#     print(f"Text:{message_text} \n\t prediction: {result} \n\t"
#           f"probability: Ham: {probability[0][0]:.2f} \n\t"
#           f"probability: Spam: {probability[0][1]:.2f}")
#
# sample1_text:str = "CONGRATULATIONS! You won a free iPhone. Click here to claim your prize now!"
# sample2_text:str = "Hey, are we still meeting for dinner at 8pm?"
# sample3_text:str = "URGENT: Your bank account has been suspended. Verify your details immediately at http://fakebank.com"


# singleton_prediction(sample1_text)
# print('-' * 100)
# singleton_prediction(sample2_text)
# print('-' * 100)
# singleton_prediction(sample3_text)

# Deployment

# pip install joblib --upgrade

from joblib import dump
# print(joblib.__version__)
(_SESSION / 'model').mkdir(exist_ok=True)
joblib.dump(spam_detector, _SESSION / 'model' / 'spam_detector.joblib', compress=3)

import pickle
with open(_SESSION / 'model' / 'spam_detector.pkl', 'wb') as model_file:
    pickle.dump(spam_detector, model_file)









