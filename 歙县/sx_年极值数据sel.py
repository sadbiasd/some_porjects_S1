# -*- coding：utf-8 -*-
import datetime
import pandas as pd
import numpy as np


pre_df= pd.read_excel(r'D:\pythonProject5\歙县\副本新安江流域-逐时降雨 1951-2024.xlsx', index_col=0, usecols=['tm', '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'])#'屯溪','黄备','王村',  新安江区间以上  '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'
                                                                                                                                                        #主城区  '潜口','临溪','呈川','溪头','许村','渔梁'
pre_df.index = pd.to_datetime(pre_df.index)
pre_df.index = pre_df.index.round("1s")
pre_df1 = pre_df.replace('*',np.nan)

def rolling_selmax(mn1,mn2,perds):
    tr1 = pd.date_range(start=f'{1965}-{mn1}-{1} 00:00:00', end=f'{2024}-{mn2}-{31} 23:00:00', freq='h')
    tr = tr1[tr1.month.isin([_ for _ in range(mn1, mn2+1)])]
    pre_da = pre_df1.loc[tr,:]
    pre_rolling_ = pre_da.rolling(perds).sum()

    return pre_rolling_

pre_roll_df = rolling_selmax(5,7,1)
