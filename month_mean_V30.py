# -*- coding:utf-8 -*-
import pandas as pd
import numpy as np

def cal_month_mean(df, col_range,c=1):
    #clean_data
    for ci in col_range:
        dai = df.loc[:,ci].astype(str)
        mask_ = dai.str.match(r'^\d{5}$')
        df.loc[:,ci][mask_] = np.nan
    #month_mean
    if c == 1:
        df_mean = df.groupby(['年','月']).mean()/10
    elif c ==2:
        df_mean = df.groupby(['年', '月']).sum()/10
    df_mean.loc[:,col_range] = round(df_mean.loc[:,col_range],3)
    return df_mean

# df = pd.read_csv(r'D:\25_研究生文件\51655\51655_tem.csv',index_col=0, names=['1','2','3','4','年','月','5','col1','col2','col3','7','8','9'])
# print(df)
# df.drop(['2','3','4','5','7','8','9'],axis=1,inplace=True)
# df_mean = cal_month_mean(df,['col1','col2','col3'])
# print(df_mean)
# df_mean.to_csv(r'D:\25_研究生文件\51655\51655_temmean.csv')

def random_list_generation(raw_l, requirement):
    random_list1 = np.random.uniform(0,1,len(raw_l))
    random_list1 = np.array([float(f"{x:.2f}") for x in random_list1])
    if requirement == 0:
        for i in range(len(raw_l)):
            if raw_l[i] == 0:
                random_list1[i] = 0
            elif 10000<= raw_l[i] <= 99999:
                random_list1[i] = 0
            elif raw_l[i] == 999:
                random_list1[i] = 0
    elif requirement == 1:
        for i in range(len(raw_l)):
            if 10000<= raw_l[i] <= 99999:
                random_list1[i] = 0
    random_list2 = [i1 if (10000<= i1 <= 99999) or (i1==999) else i1/10 for i1 in raw_l] + random_list1
    return random_list2, random_list1


df = pd.read_csv(r'E:\pythonProject5\红河站\56975_pre.csv', names=['区站号','纬度','经度','海拔','年','月','日','1','2','日降水量','3','4','5'])
print(df)
df.drop(['区站号','纬度','经度','海拔','1','2','3','4','5'],axis=1,inplace=True)
df['日降水量'], random_l = random_list_generation(df['日降水量'].values,0)
df.to_csv(r'E:\pythonProject5\红河站\日降水量.csv', encoding='gbk')
print(df)
random_df = pd.DataFrame(random_l)
random_df.to_csv(r'E:\pythonProject5\红河站\日降水量随机数序列.csv')