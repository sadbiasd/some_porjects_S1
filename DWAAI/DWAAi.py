# -*- coding：utf-8 -*-
import datetime
import pandas as pd
import numpy as np
import os
from collections import Counter
from scipy.stats import spearmanr
import re
import xarray as xr
import calendar

#处理数据中异常值，同时形成一列“年月日”,形成array
def deal_data(df, start_yr, end_yr, start_mn, end_mn,start_d,end_d, daysofyr, opt=1):
    arr = np.zeros((end_yr - start_yr + 1, daysofyr))
    df.loc[(df['pre3'] >= 10000) & (df['pre3'] <= 99999), 'pre3'] = 0
    df.loc[df['pre3'] == -999, 'pre3'] = 0
    if opt == 2:#旱转涝，日期同年
        mn1 = df['mn'].values[0]
        if mn1 < 6:
            yr1 = df['yr'].values[0]
        else:
            yr1 = df['yr'].values[0] + 1
        for yri in range(start_yr, end_yr + 1):
            print(yri)
            if yri < yr1:
                arr[yri - start_yr, :] = np.nan
            else:
                date_ran = pd.daterange(start=f'{yri}-{start_mn}-{start_d}',end=f'{yri}-{end_mn}-{end_d}', freq='D')
                dfi = df.loc[date_ran]#df[df['yr'].isin([yri]) & df['mn'].isin([mni for mni in range(start_mn, end_mn + 1)])]
                if len(dfi) == daysofyr:
                    arr[yri-start_yr,:] = np.array(dfi['pre3'].values / 10)
                elif len(dfi) < daysofyr:
                    for mni in range(start_mn, end_mn + 1):
                        for di in range(1, calendar.monthrange(yri, mni)[1] + 1):
                            date, first_date, end_date = datetime.date(yri, mni, di), datetime.date(yri, start_mn, start_d),datetime.date(yri, end_mn, end_d)
                            date_delta = date - first_date
                            if first_date <= date <= end_date:
                                if mni in dfi['mn'].values and di in dfi['day'].values:
                                    dfi2 = df[df['yr'].isin([yri]) & df['mn'].isin([mni]) & df['day'].isin([di])]
                                    arr[yri - start_yr, date_delta.days] = np.array(dfi2['pre3'].values / 10)
                                else:
                                    arr[yri - start_yr, date_delta.days] = np.nan
    elif opt == 1:#涝转旱，旱有一部分在来年，2020年就算到12.31
        mn1 = df['mn'].values[0]
        if mn1 < 6:
            yr1 = df['yr'].values[0]
        else:
            yr1 = df['yr'].values[0] + 1
        for yri in range(start_yr, end_yr + 1):
            print(yri)
            if yri < yr1:
                arr[yri - start_yr, :] = np.nan
            else:
                if yri != 2020:
                    date_ran = pd.daterange(start=f'{yri}-{start_mn}-{start_d}', end=f'{yri+1}-{end_mn}-{end_d}',freq='D')
                    dfi = df.loc[date_ran]
                    if len(dfi) == daysofyr:
                        arr[yri - start_yr, :] = np.array(dfi['pre3'].values / 10)
                    elif len(dfi) < daysofyr:
                        for mni in range(start_mn, end_mn + 1):
                            for di in range(1, calendar.monthrange(yri, mni)[1] + 1):
                                date, first_date, end_date = datetime.date(yri, mni, di), datetime.date(yri, start_mn,
                                                                                                        start_d), datetime.date(
                                    yri, end_mn, end_d)
                                date_delta = date - first_date
                                if first_date <= date <= end_date:
                                    if mni in dfi['mn'].values and di in dfi['day'].values:
                                        dfi2 = df[df['yr'].isin([yri]) & df['mn'].isin([mni]) & df['day'].isin([di])]
                                        arr[yri - start_yr, date_delta.days] = np.array(dfi2['pre3'].values / 10)
                                    else:
                                        arr[yri - start_yr, date_delta.days] = np.nan
                elif yri == 2020:
                    date_ran = pd.daterange(start=f'{yri}-{start_mn}-{start_d}', end=f'{yri + 1}-{12}-{31}',freq='D')
                    dfi = df.loc[date_ran]
                    if len(dfi) == 219:
                        arr[yri - start_yr, :219] = np.array(dfi['pre3'].values / 10)
                        arr[yri - start_yr, 219:] = np.nan
                    elif len(dfi) < 219:
                        for mni in range(start_mn, 13):
                            for di in range(1, calendar.monthrange(yri, mni)[1] + 1):
                                date, first_date, end_date = datetime.date(yri, mni, di), datetime.date(yri, start_mn,start_d), datetime.date(yri, 12, 31)
                                date_delta = date - first_date
                                if first_date <= date <= end_date:
                                    if mni in dfi['mn'].values and di in dfi['day'].values:
                                        dfi2 = df[df['yr'].isin([yri]) & df['mn'].isin([mni]) & df['day'].isin([di])]
                                        arr[yri - start_yr, date_delta.days] = np.array(dfi2['pre3'].values / 10)
                                    else:
                                        arr[yri - start_yr, date_delta.days] = np.nan
                        arr[yri - start_yr, 219:] = np.nan
        
    return arr, yr1

def cal_after_window(series, max_window=10):
    n = len(series)
    result = np.zeros(n)

    for i in range(n):
        remaing = n - i - 1

        if remaing != 0:
            post_window = max(max_window, remaing)
            result[i]  =series.iloc[i+1:i+1+post_window].sum()
        else:
            result[i] = np.nan
    return pd.Series(result)

def cal_spa(arr1, window1, window2, yr1, start_yr, end_yr, daysofyr, b_a=0):#0表示前期   start_mn, end_mn,
    arr = np.zeros((end_yr - start_yr + 1, daysofyr))
    for yri in range(start_yr, end_yr+1):
        if yri < yr1:
            arr[yri - start_yr:, :] = np.nan
        else:
            arri = arr1[yri-start_yr,:]
            dfi = pd.Series(arri.ravel())
            if b_a == 0:
                df_rolli = dfi.rolling(window=window1).sum()
                arr[yri-start_yr:,:] = df_rolli[window1-1:-window2].to_numpy()
            elif b_a == 1:#从T往后推windows日，不包括T
                #先做window可变的,根据后续结果决定不做可变的
                df_rolli1 = dfi.rolling(window=window2).sum().shift(-window2)#[:-window]
                #df_rolli = cal_after_window(dfi, max_window=window)
                arr[yri-start_yr:,:] = df_rolli1[window1-1:-window2].to_numpy()

    # df1.index = pd.date_range(start=f'{start_yr}-{start_mn}-{1}', end=f'{end_yr}-{end_mn}-{30}', freq='d')
    # daterang = pd.date_range(start=f'{1960}-{5}-{1}', end=f'{1960}-{11}-{30}', freq='d')
    # for di in daterang:
    #     mni, dayi = di.month, di.day
    #     standard_range = [dt.datetime(year=yri, month=mni, day=dayi) for yri in range(start_yr, end_yr+1)]
    arr_mean, arr_std = arr.mean(axis=0), arr.std(axis=0)
    arr2 = (arr - arr_mean) / arr_std
    return arr2

def cal_api(arr, k):#暂取t为30天
    aapi_ = sum([arr[i]*k**(-i) for i in range(-(len(arr)), 0)])
    return aapi_

def k_optimal(arr_pre, yr1, start_yr, end_yr, daysofyr):#start_mn, end_mn, k的arr_pre可能需要另起一个提前30天的
    best_kl = []
    arr1 = arr_pre.copy()
    arr2, arr_api = np.zeros((end_yr - start_yr + 1, daysofyr)), np.zeros((end_yr - start_yr + 1, daysofyr))
    # for yri in range(start_yr, end_yr + 1):
    #     #dfi = df[df['年'].isin([yri]) & df['月'].isin([mni for mni in range(start_mn, end_mn + 1)])]
    #     arri = arr_pre[yri - start_yr,:]
    #     dfi = pd.Series(arri.ravel())
    #     arr1[yri - start_yr,:] = arri
    for yri in range(start_yr, end_yr + 1):
        if yri < yr1:
            arr_api[yri - start_yr:, :] = np.nan
            arr2[yri - start_yr:, :] = np.nan
        else:
            best_k = 0
            rsme, mae = np.inf,np.inf
            for ki in np.arange(0.85, 0.981, 0.01):#0.981
                for di in range(daysofyr+30):
                    if di < 30:
                    #     arr_api[yri - start_yr, di] = arr1[yri - start_yr, di]
                    #     arr2[yri - start_yr, di] = arr1[yri - start_yr, di]
                    # elif di <= 30:
                    #     arr_api[yri - start_yr,di] = cal_api(arr1[yri - start_yr, :di], ki)
                    #     arr2[yri - start_yr, di] = arr_api[yri - start_yr, di] - ki * arr_api[yri - start_yr, di-1]
                        continue
                    elif di >= 30:
                        arr_api[yri - start_yr, di-30] = cal_api(arr1[yri - start_yr, di-30:di], ki)
                        arr2[yri - start_yr, di-30] = arr_api[yri - start_yr, di-30] - ki * arr_api[yri - start_yr, di-30 - 1]
                rsmei = np.sqrt(np.mean((arr2[yri-start_yr,:] - arr1[yri - start_yr,:])**2))
                #maei = np.mean(np.abs((arr2[yri-start_yr:,] - arr1[yri - start_yr:,])))
                if rsmei < rsme:
                    rsme = rsmei
                    best_k = ki
            best_kl.append(best_k)

    final_k = np.median(best_kl)
    final_api = np.zeros((end_yr - start_yr + 1, daysofyr))
    for yri in range(start_yr, end_yr + 1):
        if yri < yr1:
            final_api[yri - start_yr:, :] = np.nan
        else:
            for di in range(daysofyr+30):
                if di == 0:
                    continue
                #     final_api[yri - start_yr, di] = arr1[yri - start_yr, di]
                # elif di <= 30:
                #     final_api[yri - start_yr,di] = cal_api(arr1[yri - start_yr, :di], final_k)
                elif di > 30:
                    final_api[yri - start_yr, di-30] = cal_api(arr1[yri - start_yr, di-30:di], final_k)

    arr_api_mean, arr_api_std = final_api.mean(axis=0), final_api.std(axis=0)
    final_api_st = (final_api - arr_api_mean) / arr_api_std
    return final_k, final_api, final_api_st#后面run的时候，形成一个k的字典

def sel_a(arra, arrb, d_w=0):
    arr1 = np.full_like(arra, np.nan)
    a_l = []
    for a in np.arange(1, 1.5, 0.1):
        arr2 = np.full_like(arra, np.nan)
        if d_w == 0:
            mask = (arra > 0) & (arrb < 0)
        elif d_w == 1:
            mask = (arra < 0) & (arrb > 0)
        arr1[mask] = arrb[mask] - arra[mask]
        arr2[mask] = (arrb[mask] - arra[mask]) * (np.abs(arra[mask]) + np.abs(arrb[mask])) * (a ** (-(np.abs(arra[mask]+arrb[mask]))))
        valid_arr = np.flatnonzero(mask)#np.where(mask)[0]
        n_sample = min(10, len(valid_arr))
        sel_arr_indi_ = np.random.choice(valid_arr, n_sample, replace=False)
        sel_row, sel_col = np.unravel_index(sel_arr_indi_, arr1.shape)
        sel_arr1, sel_arr2 = arr1[sel_row, sel_col], arr2[sel_row, sel_col]
        corr_, p_ = spearmanr(sel_arr1, sel_arr2)
        if corr_ >= 0.99:
            a_l.append(a)
    return a_l

def cal_K(spai_arr):
    k = 0
    for i in range(1,len(spai_arr)):
        k += (spai_arr[i] - spai_arr[0])/ i
    return k

def cal_dwaai(spa_arrb, spa_arra, spai_arr, a, yr1, start_yr, end_yr, daysofyr, afterdays):
    arr, hurry_arr, turn_arr = np.zeros((end_yr - start_yr + 1, daysofyr)), np.zeros((end_yr - start_yr + 1, daysofyr)), np.zeros((end_yr - start_yr + 1, daysofyr))
    for yri in range(start_yr, end_yr + 1):
        if yri < yr1:
            arr[yri - start_yr,:] = np.nan
            hurry_arr[yri - start_yr, :] = np.nan
            turn_arr[yri - start_yr, :] = np.nan
        else:
            for di in range(daysofyr):
                spa_bi, spa_ai = spa_arrb[yri-start_yr,di], spa_arra[yri-start_yr,di]
                if di < daysofyr - afterdays:
                    K = cal_K(spai_arr[yri-start_yr,di:di+afterdays+1])
                elif daysofyr - afterdays <= di < daysofyr + afterdays-1:
                    K = cal_K(spai_arr[yri - start_yr, di:])
                elif di == daysofyr - 1:
                    K = 0

                arr[yri - start_yr, di] = (K + (spa_ai - spa_bi)*(np.abs(spa_ai)+np.abs(spa_bi))) * (a**((-1)*np.abs(spa_ai + spa_bi)))
                hurry_arr[yri - start_yr, di] = K * (a ** ((-1) * np.abs(spa_ai + spa_bi)))
                turn_arr[yri - start_yr, di] = (spa_ai - spa_bi)*(np.abs(spa_ai)+np.abs(spa_bi)) * (a**((-1)*np.abs(spa_ai + spa_bi)))
    return arr, hurry_arr, turn_arr#可以计算arr中各个范围的值占比考虑轻度、中度、重度事件

#def statistic_character():




if __name__ == '__main__':
    dir = '/data1/data/SURF_CLI_CHN_MUL_DAY_V3.0/datasets/sichuan_pre'
    fi_list = os.listdir(dir)
    k_dic, a_dic = {}, {}
    for ind1, fi in enumerate(fi_list):
        if re.match(r'^\d{5}\.csv$', fi):
            print(fi)
            sta_num = os.path.splitext(fi)[0]
            df = pd.read_csv(os.path.join(dir,fi), header=None,names=['sta', 'lat', 'lon', 'altitude', 'yr', 'mn', 'day', 'pre1', 'pre2', 'pre3', '1', '2', '3'])
            arr_pre, yr1 = deal_data(df,1960, 2020,5,1,28,13,230)
            spa_arrb, spa_arra = cal_spa(arr_pre, 5,44, yr1,1960, 2020, 183), cal_spa(arr_pre, 5,44, yr1,1960, 2020, 183, b_a=1)#前期为旱后期为涝
            arr_pre_fork, yr1_k = deal_data(df, 1960, 2020, 5, 11, 1, 30, 213, opt=2)
            k_opt, api_arr, apist_arr = k_optimal(arr_pre_fork, yr1_k,1960,2020, 183)
            #k_dic['sta'] = k_opt
            a_l = sel_a(spa_arra, spa_arrb, d_w=1)
            a_dic[sta_num] = a_l
            # dwaai_arr, hurry_Arr, turn_arr = cal_dwaai(spa_arrb, spa_arra, apist_arr, 1,1961, 2020, 183, 10)
            # print(k_opt)
            # print(np.nanmin(dwaai_arr))
            # print(turn_arr)
    all_a = a_dic.values()
    counts_a = Counter([i2 for item in all_a for i2 in item if item])
    most_a = counts_a.most_common(1)[0][0]
    print(most_a)
    
    #most_a=1
    sta_dwaai_arr, sta_hurry_Arr, sta_turn_Arr = np.full((len(fi_list)-1, 61, 183), np.nan), np.full((len(fi_list)-1, 61, 183), np.nan), np.full((len(fi_list)-1, 61, 183), np.nan)
    sta_numl = []
    fi_li = [ fi for fi in fi_list if re.compile(r'^\d{5}\.csv$').match(fi)]
    for ind1, fi in enumerate(fi_li):
        if re.match(r'^\d{5}\.csv$', fi):
            df = pd.read_csv(os.path.join(dir,fi), header=None,names=['sta', 'lat', 'lon', 'altitude', 'yr', 'mn', 'day', 'pre1', 'pre2', 'pre3', '1', '2', '3'])
            sta_num = os.path.splitext(fi)[0]
            arr_pre, yr1 = deal_data(df,1960, 2020,5,1,28,13,230)
            spa_arrb, spa_arra = cal_spa(arr_pre, 5,44, yr1,1960, 2020, 183), cal_spa(arr_pre, 5,44, yr1,1960, 2020, 183, b_a=1)#前期为旱后期为涝
            arr_pre_fork, yr1_k = deal_data(df, 1960, 2020, 5, 11, 1, 30, 213, opt=2)
            k_opt, api_arr, apist_arr = k_optimal(arr_pre_fork, yr1_k,1960,2020, 183)
            dwaai_arr, hurry_Arr, turn_arr = cal_dwaai(spa_arrb, spa_arra, apist_arr, most_a, yr1,1960, 2020, 183, 44)
            print(np.nanmax(dwaai_arr))
            sta_dwaai_arr[ind1,:,:], sta_hurry_Arr[ind1,:,:], sta_turn_Arr[ind1,:,:] = dwaai_arr, hurry_Arr, turn_arr
            sta_numl.append(sta_num)
    sta_ds = xr.DataArray(sta_dwaai_arr,dims=['sta','yr','days'], coords={'sta':sta_numl, 'yr':[i for i in range(1960,2021)], 'days':[di for di in range(1,184)]}, name='dwaai')
    turn_ds = xr.DataArray(sta_turn_Arr, dims=['sta', 'yr', 'days'],coords={'sta': sta_numl, 'yr': [i for i in range(1960, 2021)],'days': [di for di in range(1, 184)]}, name='turn')
    hurry_ds = xr.DataArray(sta_hurry_Arr, dims=['sta', 'yr', 'days'],coords={'sta': sta_numl, 'yr': [i for i in range(1960, 2021)],'days': [di for di in range(1, 184)]}, name='hurry')
    sta_ds.to_netcdf(os.path.join(dir,'/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/pythonProject5/drought_flood/wtd_dwaai0615.nc'))
    turn_ds.to_netcdf(os.path.join(dir,'/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/pythonProject5/drought_flood/wtd_turn0615.nc'))
    hurry_ds.to_netcdf(os.path.join(dir,'/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/pythonProject5/drought_flood/wtd_hurry0615.nc'))
    
    #统计不同程度的事件，可以从不同dwaaai数值，标为1，2，3即可，旱转涝（不同程度，四幅子图）、涝转旱（不同程度，四幅子图）次数、程度再加上趋势，共四幅图。