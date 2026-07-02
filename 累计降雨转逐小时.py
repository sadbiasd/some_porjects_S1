# -*- coding：utf-8 -*-
import datetime
import math
import pandas as pd
import numpy as np


pre_ = pd.read_csv(r'D:\pythonProject5\提取逐时数据\58252.csv', index_col=0, encoding='gbk')
pre_.index = pd.to_datetime(pre_.index)
print(pre_)

tr_ = pd.date_range(start=f'{2017}-{1}-{1} 00:00:00', end=f'{2017}-{12}-{31} 23:00:00', freq='h')
pre_ = pre_.loc[tr_,:]
pre_.fillna(0, inplace=True)
print(pre_)
