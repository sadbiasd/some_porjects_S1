# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import scipy.stats as stats
import matplotlib.pyplot as plt

dir_ = r'/data1/data/SURF_CLI_CHN_MUL_DAY_V3.0/datasets/Yunnan/pre/'
file_ = os.listdir(dir_)
sta_l = [['56594.csv','56596.csv','56684.csv'],['59205.csv','56987.csv','56886.csv'],['56952.csv','56954.csv','56854.csv'],['56752.csv','56745.csv','56548.csv'],['56880.csv','56876.csv','56761.csv']]
locate_l = ['pre_northeast','pre_southeast','pre_southwest','pre_northwest','pre_midd']
#print(file_)
data_ = np.zeros((3,61))
x = [t for t in range(1960,2021)]
for ind_2, (sta_,locate_) in enumerate(zip(sta_l, locate_l)):
#for ind_1, f_ in enumerate(file_):
    for ind_1, f_ in enumerate(sta_):
        df_i = pd.read_csv(os.path.join(dir_,f_),names=['sta','1','2','3','yr','mn','day','pre_1','pre_2','pre_3','4','5','6'])
        df_i['pre_3'] = df_i['pre_3'].apply(lambda x: 0 if 10000 <= x <= 99999 and str(x).startswith('3') else x)
        #print(df_i)
        #yr_ = np.unique(df_i.iloc[:,4].values)
        #print(yr_)
        for ind_, yr_i in enumerate(x):
            row_i = df_i[df_i.iloc[:,4] == yr_i]
            if row_i.empty:
                data_[ind_1,ind_] = np.nan
            else:
                da_i = row_i.iloc[:,9].values / 10
                da_i2 = np.sum(da_i)
                #print(row_i['pre_3'].values,da_i, da_i2)
                data_[ind_1,ind_] = da_i2

#求平均；线性回归趋势；画图&分区
    sta_mean = np.nanmean(data_,axis=0)
    model1 = LinearRegression()
    x_ = np.array([t for t in range(1960,2021)]).reshape(-1,1)
    s_ = StandardScaler()
    y_ = s_.fit_transform(sta_mean.reshape(-1,1)).flatten()
    model1.fit(x_,y_)
    inter_ = model1.intercept_
    slope_ = model1.coef_[0]
    R_ = model1.score(x_,y_)
    slope1, intercept1, r_value1, p_value1, std_err1 = stats.linregress(x_.flatten(), y_)
    Y_ = model1.predict(x_)
    # 反标准化 y_pred 以便绘图
    y_re = s_.inverse_transform(Y_.reshape(-1, 1)).flatten()
    #print(sta_mean,Y_)

    fig = plt.figure(figsize=(8,6))
    plt.plot(x_,y_re,color='red')
    plt.plot(x_,sta_mean,color='black',marker='o')
    plt.xlabel('year')
    plt.ylabel('pre/mm')
    if p_value1 <= 0.05:
        equation_ = f'y = {slope_: .2f}*x+{inter_: .2f} **'
    elif 0.05 <= p_value1 <= 0.1:
        equation_ = f'y = {slope_: .2f}*x+{inter_: .2f} *'
    elif p_value1 >= 0.1:
        equation_ = f'y = {slope_: .2f}*x+{inter_: .2f}'
    plt.text(0.95, 0.95, equation_, ha='right', va='top', transform=plt.gca().transAxes, fontsize=12, color='black',
              bbox=dict(facecolor='white', edgecolor='none', alpha=0.65))
    plt.savefig(os.path.join('/data1/data/SURF_CLI_CHN_MUL_DAY_V3.0/datasets/Yunnan/','%s.png'%(locate_)))
    plt.show()