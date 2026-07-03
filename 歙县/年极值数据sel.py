# -*- coding：utf-8 -*-
import datetime
import math
import pandas as pd
import numpy as np
import itertools
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import linregress
import matplotlib.pyplot as plt
import glob
import cartopy.crs as ccrs
import cartopy.feature as cf
import geopandas as gpd
import scipy.signal as sig
from scipy.ndimage import gaussian_filter1d

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']

# pre_df= pd.read_excel(r'D:\pythonProject5\歙县\副本新安江流域-逐时降雨 1951-2024.xlsx', index_col=0, usecols=['tm', '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'])#'屯溪','黄备','王村',  新安江区间以上  '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'
#                                                                                                                                                         #主城区  '潜口','临溪','呈川','溪头','许村','渔梁'
# pre_df.index = pd.to_datetime(pre_df.index)
# pre_df.index = pre_df.index.round("1s")
# pre_df1 = pre_df.replace('*',np.nan)
#
#
# pre_df_14= pd.read_excel(r'D:\pythonProject5\歙县\副本新安江流域-逐时降雨 1951-2024.xlsx', index_col=0, usecols=['tm', '屯溪','潜口','洽舍','临溪', '黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁'])#'屯溪','黄备','王村',  新安江区间以上  '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'
#                                                                                                                                                         #主城区  '潜口','临溪','呈川','溪头','许村','渔梁'
# pre_df_14.index = pd.to_datetime(pre_df_14.index)
# pre_df_14.index = pre_df_14.index.round("1s")
# pre_df_141 = pre_df_14.replace('*',np.nan)
#
# typhoon_df = pd.read_csv(r'D:\pythonProject5\歙县\work_file\8-9月\ibtracs.since1980.list.v04r01.csv', index_col=0)

# # 定义辅助函数检查数值有效性
# def is_valid_wind(value):
#     """检查风速值是否有效（可转为float且非空）"""
#     if pd.isna(value) or value == '':
#         return False
#     try:
#         float(value)
#         return True
#     except (ValueError, TypeError):
#         return False
#
# def get_typhoon_date(singletyphoon_df, perds, flag):
#     singletyphoon_dic = {}
#     singletyphoon_df.index = pd.to_datetime(singletyphoon_df.index)
#
#     eastsea_lon, eastsea_lat = (115,123), (20,35)
#     singletyphoon_df_toland = singletyphoon_df[(singletyphoon_df['DIST2LAND'] == 0) & (singletyphoon_df['LAT'].between(*eastsea_lat)) & (singletyphoon_df['LON'].between(*eastsea_lon))]
#     singletyphoon_df_fromland = singletyphoon_df[singletyphoon_df['DISTANCE'] <= 2000]
#     singletyphoon_df_nearest = singletyphoon_df.loc[singletyphoon_df['DISTANCE'].idxmin(), ]
#
#     result_df = pd.DataFrame()
#     cutoff_date = pd.Timestamp("2024-10-31")  # 截止日期（包含 2024-10）
#     if singletyphoon_df.index.max() <= cutoff_date:
#     #if (singletyphoon_df_fromland.index[0].year == 2024 and singletyphoon_df_fromland.index[0].month <= 10) or (singletyphoon_df_fromland.index[0].year != 2024):
#         singletyphoon_dic['年'], singletyphoon_dic['月'], singletyphoon_dic['台风'] = singletyphoon_df_fromland.index[0].year, singletyphoon_df_fromland.index[0].month, singletyphoon_df_fromland['NAME'].values[0]
#         singletyphoon_dic['开始时间'], singletyphoon_dic['结束时间'] = singletyphoon_df.index[0], singletyphoon_df.index[-1]
#         if singletyphoon_df_toland.empty:
#             singletyphoon_dic['登陆时间'] = None
#             #singletyphoon_dic['最近陆时间'], singletyphoon_dic['最近陆强度'] = singletyphoon_df_nearest.name, singletyphoon_df_nearest['WMO_WIND']
#             if is_valid_wind(singletyphoon_df_nearest['WMO_WIND']):
#                 singletyphoon_dic['强度'] = float(singletyphoon_df_nearest['WMO_WIND'])
#             else:
#                 # 4. 最后尝试从陆地数据获取最小值
#                 try:
#                     land_wind = pd.to_numeric(singletyphoon_df_fromland['WMO_WIND'], errors='coerce')
#                     print(land_wind)
#                     if not land_wind.isna().all():
#                         singletyphoon_dic['强度'] = np.nanmin(land_wind)
#                     else:
#                         singletyphoon_dic['强度'] = None  # 所有尝试都失败
#                 except:
#                     singletyphoon_dic['强度'] = None
#         else:
#             singletyphoon_dic['登陆时间'] = singletyphoon_df_toland.index[0]
#             # #print(singletyphoon_df_toland['WMO_WIND'].values)
#             # try:
#             #     float(singletyphoon_df_toland['WMO_WIND'].values[0])#只能判断个值
#             # #if pd.notna(singletyphoon_df_toland['WMO_WIND'].values[0]):
#             #     singletyphoon_dic['强度'] = singletyphoon_df_toland['WMO_WIND'].values[0]
#             #     #singletyphoon_dic['最近陆时间'], singletyphoon_dic['最近陆强度'] = None, None
#             # except(ValueError, TypeError):#else:
#             #     #has_valid_number = False
#             #     # 尝试将列转为数值，捕获可能的异常
#             #     try:
#             #         # 尝试转为 float，如果全无效则触发 ValueError
#             #         numeric_series = pd.to_numeric(df['WMO_WIND'], errors='raise')
#             #         #has_valid_number = True  # 如果没报错，说明至少有一个有效值
#             #         singletyphoon_dic['强度'] = np.nanmax(numeric_series)
#             #         #singletyphoon_dic['最近陆时间'], singletyphoon_dic['最近陆强度'] = None, None
#             #     except(ValueError, TypeError):# (ValueError, TypeError)
#             #         #singletyphoon_dic['登陆强度'] = None
#             #         try:
#             #             float(singletyphoon_df_nearest['WMO_WIND'])
#             #             #singletyphoon_dic['最近陆时间'], singletyphoon_dic['最近陆强度'] = None, singletyphoon_df_nearest['WMO_WIND']
#             #             singletyphoon_dic['强度'] = singletyphoon_df_nearest['WMO_WIND']
#             #         except(ValueError, TypeError):
#             #             #singletyphoon_dic['最近陆时间'], singletyphoon_dic['最近陆强度'] = None, np.nanmin(singletyphoon_df_fromland['WMO_WIND'].values)
#             #             singletyphoon_dic['强度'] = np.nanmin(singletyphoon_df_fromland['WMO_WIND'].values)
#             # 主逻辑
#             # 1. 首先尝试从登陆点数据获取第一个有效值
#             if len(singletyphoon_df_toland['WMO_WIND']) > 0 and is_valid_wind(singletyphoon_df_toland['WMO_WIND'].values[0]):
#                 singletyphoon_dic['强度'] = float(singletyphoon_df_toland['WMO_WIND'].values[0])
#
#             # 2. 如果第一个值无效，尝试从登陆点整列获取最大值
#             elif not singletyphoon_df_toland['WMO_WIND'].empty:
#                 try:
#                     numeric_series = pd.to_numeric(singletyphoon_df_toland['WMO_WIND'], errors='coerce')
#                     if not numeric_series.isna().all():
#                         singletyphoon_dic['强度'] = np.nanmax(numeric_series)
#                     else:
#                         # 3. 如果整列无效，尝试从最近陆点获取
#                         if is_valid_wind(singletyphoon_df_nearest['WMO_WIND']):
#                             singletyphoon_dic['强度'] = float(singletyphoon_df_nearest['WMO_WIND'])
#                         else:
#                             # 4. 最后尝试从陆地数据获取最小值
#                             try:
#                                 land_wind = pd.to_numeric(singletyphoon_df_fromland['WMO_WIND'], errors='coerce')
#                                 print(land_wind)
#                                 if not land_wind.isna().all():
#                                     singletyphoon_dic['强度'] = np.nanmin(land_wind)
#                                 else:
#                                     singletyphoon_dic['强度'] = None  # 所有尝试都失败
#                             except:
#                                 singletyphoon_dic['强度'] = None
#                 except:
#                     singletyphoon_dic['强度'] = None
#             else:
#                 singletyphoon_dic['强度'] = None
#
#         typhoon_cha = pd.DataFrame([singletyphoon_dic])
#
#         if flag == 0:#各站最大
#             tr1 = pd.date_range(start=singletyphoon_df_fromland.index[0], end=singletyphoon_df.index[-1], freq='h')
#             pre_da = pre_df_141.loc[tr1, :]
#             pre_rolling_ = pre_da.rolling(perds).sum()
#             max_ = pre_rolling_.max()
#             result_df = pd.concat([typhoon_cha, max_.to_frame().T], axis=1)
#
#         elif flag == 1:#区域最大
#             tr2 = pd.date_range(start=singletyphoon_df_fromland.index[0], end=singletyphoon_df.index[-1], freq='h')
#             pre_da = pre_df_141.loc[tr2, :]
#             pre_rolling_ = pre_da.rolling(perds).sum()
#             max24 = pre_rolling_.max()
#             max24_tm = []
#             for cl in pre_rolling_.columns:
#                 max24_tm.append(pre_rolling_[pre_rolling_[cl] == max24[cl]].index)
#             alltime24 = list(itertools.chain.from_iterable(max24_tm))
#             time_max24 = pd.Series(alltime24).mode().tolist()  # .value_counts().idxmax()
#             if len(time_max24) == 1:
#                 time_range24 = pd.date_range(end=time_max24[0], periods=perds, freq='h')
#                 pre24 = pre_df_141.loc[time_range24, :].sum()
#                 print(pre24)
#                 result_df = pd.concat([typhoon_cha, pre24.to_frame().T], axis=1)
#                 result_df['tm'] = time_max24[0]
#             elif len(time_max24) > 1:
#                 pre_meanl = []
#                 for ti in time_max24:
#                     time_range24_sub = pd.date_range(end=ti, periods=perds, freq='h')
#                     pre24_sub = pre_df_141.loc[time_range24_sub, :].sum()
#                     pre24sub_mean = pd.DataFrame(pre24_sub).mean()
#                     pre_meanl.append(pre24sub_mean)
#                 idx_ = np.array(pre_meanl).argmax()
#                 time_range24 = pd.date_range(end=time_max24[idx_], periods=perds, freq='h')
#                 pre24 = pre_df_141.loc[time_range24, :].sum()
#                 print(pre24)
#                 result_df = pd.concat([typhoon_cha, pre24.to_frame().T], axis=1)
#                 result_df['tm'] = time_max24[idx_]
#
#     return  result_df

# csv_files = glob.glob(r'D:\pythonProject5\歙县\work_file\8-9月\典型台风分类\小于1000km台风\*.csv')# r'D:\pythonProject5\歙县\work_file\8-9月\典型台风降雨(2)'
# typhoon_extrain_df = pd.DataFrame()
# for f in csv_files:
#     print(f)
#     df = pd.read_csv(f, index_col=0)
#     result_df = get_typhoon_date(df,24,1)
#     typhoon_extrain_df = pd.concat([typhoon_extrain_df,result_df])
# print(typhoon_extrain_df)
# typhoon_extrain_df.to_csv(r'D:\pythonProject5\歙县\work_file\8-9月\各台风对应24h区域极值降雨0711.csv',index=False)

# typhoonrain_df = pd.read_csv(r'D:\pythonProject5\歙县\work_file\8-9月\各台风对应1h极值降雨.csv',index_col=0, usecols=['年','屯溪','潜口','洽舍','临溪', '黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁'])
# yrain_df = pd.DataFrame()
# for yr in range(1980,2025):
#     rain_yr = typhoonrain_df[typhoonrain_df.index == yr]
#     max_ = rain_yr.max()
#     yrain_df = pd.concat([yrain_df, max_.to_frame().T])
# yrain_df.index = [_ for _ in range(1980,2025)]
# yrain_df.to_csv(r'D:\pythonProject5\歙县\work_file\8-9月\台风对应1h极值降雨.csv')

# pre_df1['练江流域均值'] = pre_df1.mean(axis=1, skipna=True)
# def rolling_selmax(perds):
#     df_max = pd.DataFrame()
#     for yr in range(1965, 2025):
#         tr1 = pd.date_range(start=f'{yr}-{6}-{15} 00:00:00', end=f'{yr}-{7}-{10} 23:00:00', freq='h')
#         #tr = tr1[tr1.month.isin([_ for _ in range(8, 9 + 1)])]
#         pre_da = pre_df1.loc[tr1, :]
#         pre_rolling_ = pre_da.rolling(perds).sum()
#         max_ = pre_rolling_.max()
#         df_max = pd.concat([df_max, max_.to_frame().T])
#     return df_max
# df_max14 = rolling_selmax(1)
# df_max14.to_csv(r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\练江流域极值降水逐年滑动平均\练江流域1965-2024_梅雨季1时年最大暴雨雨量0715.csv')
#
# def rolling_max_meiyu(perds):
#     pre_max_df = pd.DataFrame()
#     pre_rolling_df = pd.DataFrame()
#     for yr in range(1965, 2025):
#         tr2 = pd.date_range(start=f'{yr}-{8}-{1} 00:00:00', end=f'{yr}-{9}-{30} 23:00:00', freq='h')
#         pre_da = pre_df_141.loc[tr2, :]
#         pre_rolling_ = pre_da.rolling(perds).sum()
#         pre_rolling_df = pd.concat([pre_rolling_df, pre_rolling_])
#         #rolling_max = pre_rolling_[tr2,:]
#         max24 = pre_rolling_.max()
#         max24_tm = []
#         for cl in pre_rolling_.columns:
#             max24_tm.append(pre_rolling_[pre_rolling_[cl] == max24[cl]].index)
#         alltime24 = list(itertools.chain.from_iterable(max24_tm))
#         time_max24 = pd.Series(alltime24).mode().tolist()#.value_counts().idxmax()
#         # print(alltime24)
#         # print(time_max24)
#         if len(time_max24) == 1:
#             time_range24 = pd.date_range(end=time_max24[0], periods=perds, freq='h')
#             pre24 = pre_df_141.loc[time_range24,:].sum()
#             print(pre24)
#             pre_max_df = pd.concat([pre_max_df, pre24.to_frame().T])
#         elif len(time_max24) > 1:
#             pre_meanl = []
#             for ti in time_max24:
#                 time_range24_sub = pd.date_range(end=ti, periods=perds, freq='h')
#                 pre24_sub = pre_df_141.loc[time_range24_sub, :].sum()
#                 pre24sub_mean = pd.DataFrame(pre24_sub).mean()
#                 pre_meanl.append(pre24sub_mean)
#             idx_ = np.array(pre_meanl).argmax()
#             time_range24 = pd.date_range(end=time_max24[idx_], periods=perds, freq='h')
#             pre24 = pre_df_141.loc[time_range24, :].sum()
#             print(pre24)
#             pre_max_df = pd.concat([pre_max_df, pre24.to_frame().T])
#     print(pre_max_df)
#     return pre_rolling_df, pre_max_df
# pre_roll1, pre_max1 = rolling_max_meiyu(24)
# pre_max1.to_csv(r'D:\pythonProject5\歙县\work_file\8-9月\极值暴雨\练江区域1965-2024_台风季24时年最大暴雨雨量0701.csv')
#pre_roll1.to_csv(r'D:\pythonProject5\歙县\work_file\8-9月\极值暴雨\1965-2024_台风季1逐时滑动累计雨量0611.csv')


#pre_max_df = pd.read_csv(r'D:\pythonProject5\歙县\work_file\逐时滑动\5-7月\1965-2024_5-7月24时年最大暴雨雨量0611.csv')
def time_squence(l,y_s, n,ti, start_yr, sofar_yr1,sofar_yr, wins,savefig):
    fig1, ax1 = plt.subplots(1, 1, figsize=(6, 6))
    yr_l = [_ for _ in range(start_yr,2025)]
    yr_l1 = [_ for _ in range(2000,2025)]
    mi, si, mi90, si90 = LinearRegression(), StandardScaler(), LinearRegression(), StandardScaler()
    y_, x_ = si.fit_transform(np.array(l)[sofar_yr1:].reshape(-1, 1)).flatten(), np.array(yr_l).reshape(-1, 1)
    y_90, x_90 = si90.fit_transform(np.array(l)[sofar_yr:].reshape(-1, 1)).flatten(), np.array(yr_l1).reshape(-1, 1)
    mi.fit(x_, y_)
    inter_, slope_ = mi.intercept_, mi.coef_[0]
    y_1 = mi.predict(x_)
    y_2 = si.inverse_transform(y_1.reshape(-1, 1)).flatten()
    mi90.fit(x_90, y_90)
    inter_90, slope_90 = mi90.intercept_, mi90.coef_[0]
    y_1_90 = mi90.predict(x_90)
    y_2_90 = si90.inverse_transform(y_1_90.reshape(-1, 1)).flatten()
    slope1, intercept1, r_value1, p_value1, std_err1 = linregress(x_.flatten(), y_)
    slope1_90, intercept1_90, r_value1_90, p_value1_90, std_err1_90 = linregress(x_90.flatten(), y_90)
    ax1.plot(yr_l, l[sofar_yr1:], color='k', marker='o', markersize=3)
    ax1.plot(yr_l, y_2, color='tab:red')
    ax1.plot(yr_l1, y_2_90, color='tab:purple')
    if p_value1 <= 0.1:
        equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} *'#f'y1 = {slope_: .2f}x+{inter_: .2f} * \np_value = {p_value1: .2f}'
    elif p_value1 >= 0.1:
        equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} '#f'y1 = {slope_: .2f}x+{inter_: .2f} \np_value = {p_value1: .2f}'
    ax1.text(0.05, 0.98, equation_1, ha='left', va='top', transform=ax1.transAxes, fontsize=10, color='tab:red')#, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
    if p_value1_90 <= 0.1:
        equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} *'#f'y2 = {slope_90: .2f}x+{inter_90: .2f} * \np_value = {p_value1_90: .2f}'
    elif p_value1_90 >= 0.1:
        equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} '#f'y2 = {slope_90: .2f}x+{inter_90: .2f} \np_value = {p_value1_90: .2f}'
    ax1.text(0.05, 0.93, equation_2, ha='left', va='top', transform=ax1.transAxes, fontsize=10, color='tab:purple')#
    if n == 0:
        for i in range(ti):
            dai2 = l[sofar_yr1+i*5: sofar_yr1+i*5+5]
            mean = np.mean(dai2)
            ax1.hlines(mean, yr_l[i*5], yr_l[i*5+4], color='tab:blue')
    elif n == 1:
        for i in range(ti):
            if i == 0:
                dai2 = l[sofar_yr1+i*5: sofar_yr1+i*5+3]
                mean = np.mean(dai2)
                ax1.hlines(mean, yr_l[i * 5], yr_l[i * 5 + 2], color='tab:blue')
            elif i != 0:
                dai2 = l[sofar_yr1 + i * 5-2: sofar_yr1 + i * 5 + 3]
                mean = np.mean(dai2)
                ax1.hlines(mean, yr_l[i * 5-2], yr_l[i * 5 + 2], color='tab:blue')
    #加滑动平均
    series = pd.Series(l[sofar_yr1:])
    rolling_series = series.rolling(window=wins, min_periods=1).mean().tolist()
    #smoothed = sig.savgol_filter(rolling_series, window_length=wins, polyorder=3)
    smoothed = gaussian_filter1d(rolling_series, sigma=1.5)
    ax1.plot(yr_l,smoothed,color='tab:brown', label='逐%d年滑动平均'%(wins))
    ax1.text(0.05, 0.90, '— 逐%d年滑动平均'%(wins), ha='left', va='top', transform=ax1.transAxes, fontsize=10, color='tab:brown')

    ax1.set_xlabel('年份', fontsize=12)
    ax1.set_ylabel('%s'%y_s, fontsize=12)
    ax1.grid(True,linestyle='--',alpha=0.3)
    # max_val = np.nanmax(l)
    # ax1.set_yticks([_ for _ in range(0, math.ceil(max_val)+ 1, 1)])
    fig1.savefig('%s'%savefig, dpi=300)
    #plt.show()
    return slope1, p_value1,slope1_90,p_value1_90


# pre_max_df = pd.read_csv(r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\练江流域极值降水逐年滑动平均\练江流域1965-2024_梅雨季24时年最大暴雨雨量0715.csv', encoding='utf-8',usecols=['练江流域均值'])
# print(pre_max_df.columns)
# slope_l, p_l = [], []
# slope90_l, p90_l = [], []
# for ci in pre_max_df.columns:
#     print(ci)
#     sta_pre_max = pre_max_df[ci].values
#     if ci != '临溪':
#         s1,p1,s90,p90 = time_squence(sta_pre_max,'降雨量/mm',0, 9, 1980,15, 35,5, r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\练江流域极值降水逐年滑动平均\逐5年\%s梅雨24时降雨趋势0714.jpg'%(ci))
#     else:
#         s1, p1, s90, p90 = time_squence(sta_pre_max, '降雨量/mm',1, 8, 1987, 22,35,5, r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\练江流域极值降水逐年滑动平均\逐5年\%s梅雨24时降雨趋势0714.jpg'%(ci))
#     slope_l.append(s1), p_l.append(p1), slope90_l.append(s90),p90_l.append(p90)
# shp_1 = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
# lat_, lon_ = [29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75, 30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.53, 118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
# #[118.29,118.2,118.53,118.73,118.51,118.4,118.47,118.25,118.32,118.64,118.44],[29.87,29.95,29.99,30.14,30.11,29.95,30.01,30.05,30,30.16,29.86]
# sl,pl = [slope_l, slope90_l], [p_l, p90_l]
# for ini, slopei in enumerate(sl):
#     fig_, ax_ = plt.subplots(1, 1, figsize=(6, 6), subplot_kw={'projection': ccrs.PlateCarree()})
#     size = np.abs(slopei) / np.max(np.abs(slopei)) * 100#0.1
#     print(size)
#     for ind_3, (si, pi) in enumerate(zip(sl[ini], pl[ini])):
#         print(lon_[ind_3], lat_[ind_3])
#         ax_.set_extent([118, 119, 29.5, 30.3], crs=ccrs.PlateCarree())  # 20 85 40 115
#         ax_.set_xticks([118, 118.5, 119])
#         ax_.set_xticklabels(['118°E', '118.5°E', '119°E'], fontsize=12)
#         ax_.set_yticks([29.5, 29.9, 30.3])
#         ax_.set_yticklabels(['29.5°N', '29.9°N', '30.3°N'], fontsize=12)
#         shp1_feature = cf.ShapelyFeature(shp_1.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=1)
#         ax_.add_feature(shp1_feature)
#         if si > 0:
#             if pi <= 0.1:
#                 ax_.scatter(lon_[ind_3], lat_[ind_3], s=size[ind_3], marker='^', color='#fa4224', edgecolor='k',zorder=2)
#             else:
#                 ax_.scatter(lon_[ind_3], lat_[ind_3], s=size[ind_3], marker='^', facecolor='none', edgecolor='k',zorder=2)
#         else:
#             if pi <= 0.1:
#                 ax_.scatter(lon_[ind_3], lat_[ind_3], s=size[ind_3], marker='v', color='#069af3', edgecolor='k',zorder=2)
#             else:
#                 ax_.scatter(lon_[ind_3], lat_[ind_3], s=size[ind_3], marker='v', facecolor='none', edgecolor='k',zorder=2)
#         #ax_.set_title(figi_num[ind_2], loc='left', fontsize=14)
#     # 定义 4 种不同的标记样式
#     markers = ['^', 'v', '^', 'v']  # 圆形、方形、三角形、菱形
#     labels = ['上升显著', '下降显著', '上升不显著', '下降不显著']  # 对应图例名称
#     colors = ['#fa4224', '#069af3', 'none', 'none']  # 颜色
#     color1 = ['#fa4224', '#069af3', '#fa4224', '#069af3']  # 颜色
#     # **手动创建用于图例的 scatter 对象**
#     legend_handles = [plt.Line2D([0], [0], marker=markers[i], color='k',linestyle='None', markerfacecolor=colors[i], markersize=8, label=labels[i]) for i in [0,2,1,3]]#取消横线,
#     # 添加图例
#     fig_.legend(handles=legend_handles, ncol=1, loc='lower left', fontsize=8, bbox_to_anchor=(0.12,0.2))
#     fig_.savefig(r'D:\pythonProject5\歙县\work_file\各站暴雨\梅雨季暴雨中心频率趋势分布图%s.jpg'%(ini), dpi=300)
#     #plt.show()