# -*- coding：utf-8 -*-
import math
import numpy as np
import pandas as pd
import os
import calendar

dir1, dir2 = r'D:\yilw\pythonProject5\秋雨数据\秋雨数据\北区站点', r'D:\yilw\pythonProject5\秋雨数据\秋雨数据\南区站点'
di_l1, fi_l2 = os.listdir(dir1), os.listdir(dir2)
# for yri in range(1980, 2021):
#     for mni in range(1, 13):
#         for di in range(1, calendar.monthrange(yri, mni)[1] + 1):
date_range = pd.date_range(start=f'{1980}-{1}-{1}', end=f'{2020}-{12}-{31}', freq='d')
df_new = pd.DataFrame()
for fi in fi_l2:
    df = pd.read_csv(os.path.join(dir2, fi), header=0, index_col=0)
    df.index = pd.to_datetime(df.index)
    dfi = df.loc[date_range,:]
    dfi[dfi['pre'] == -999] = np.nan
    sta_num = int(os.path.splitext(fi)[0])
    df_new[sta_num] = dfi['pre'].values
for fi in di_l1:
    df = pd.read_csv(os.path.join(dir1, fi), header=0, index_col=0)
    df.index = pd.to_datetime(df.index)
    dfi = df.loc[date_range,:]
    dfi[dfi['pre'] == -999] = np.nan
    # if not dfi2.empty:
    #     print(dfi2['pre'])
    sta_num = int(os.path.splitext(fi)[0])
    df_new[sta_num] = dfi['pre'].values
df_new.index = date_range
print(df_new)
df_new1 = df_new.mean(axis=1, skipna=True)
print(df_new1)
df_new2 = df_new1[df_new1.values >= 30]
print(df_new2)
df_new1.to_csv(r'D:\yilw\pythonProject5\秋雨数据\站点平均雨量.csv')
df_new2.to_csv(r'D:\yilw\pythonProject5\秋雨数据\暴雨事件.csv')