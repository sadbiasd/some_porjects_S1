# -*- coding：utf-8 -*-
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as cc
import cartopy.feature as cf
import geopandas as gpd
from shapely.geometry import Point, MultiPoint, Polygon
from shapely.ops import voronoi_diagram
from shapely.vectorized import contains
from scipy.interpolate import Rbf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import linregress
from scipy.spatial import Voronoi
import itertools

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']

pre_df= pd.read_excel(r'D:\pythonProject5\歙县\副本新安江流域-逐时降雨 1951-2024.xlsx', index_col=0, usecols=['tm', '屯溪','潜口','洽舍','临溪', '黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁'])#'
# 新安江区间以上  '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'    #主城区  '潜口','临溪','呈川','溪头','许村','渔梁'
pre_df.index = pd.to_datetime(pre_df.index)
pre_df.index = pre_df.index.round("1s")
pre_df1 = pre_df.replace('*',np.nan)
# #summer_pre = pre_df[pre_df.index.month.isin([6,7,8])]
# #以逐小时资料提取各年年极值
# def max_prec_of_yr (mn1, mn2, perds, sta_num):
#     date_df = pd.read_excel(r'D:\pythonProject5\歙县\计算区域年极值暴雨\区域年极值暴雨确定日期72h0608.xlsx')
#     prec_l, time_l = [], []
#     sta_pre_np, sta_center_np = np.zeros((60, 11)), np.zeros((60, 11))
#     for indi, di in enumerate(date_df['date']):
#         print(di, type(di))
#         start_date, end_date = di - pd.Timedelta(days=1), di + pd.Timedelta(days=1)
#         tr = pd.date_range(start=f'{start_date.year}-{start_date.month}-{start_date.day} 00:00:00', end=f'{end_date.year}-{end_date.month}-{end_date.day} 23:00:00', freq='h')
#         prec_yr = pre_df1.loc[tr,:].mean(axis=1)
#         rolling_ = prec_yr.rolling(perds).sum()
#         max_ = rolling_.idxmax()
#         print(max_)
#         #ti_max, prec_max = tr[max_], rolling_[max_]
#         prec_max = rolling_.loc[max_]
#         prec_l.append(prec_max), time_l.append(max_)
#         tr1 = pd.date_range(end=max_, periods=perds, freq='h')
#         center_l, sta_pre_l = [0]*sta_num, [0]*sta_num
#         for ti in tr1:
#             dai = pre_df1.loc[ti, :]
#             sta_pre_l += dai.values
#             max_idx_ = np.argmax(dai.values.astype(float))
#             center_l[max_idx_] += 1
#         sta_pre_np[indi,:], sta_center_np[indi,:] = sta_pre_l, center_l #yr-1965
#     max_prec_df = pd.DataFrame({'time': time_l, 'prec': prec_l})
#     center_df = pd.DataFrame(sta_center_np, columns=['潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'], index = [_ for _ in range(1965, 2025)])# 全区：'潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'
#     sta_pre_df = pd.DataFrame(sta_pre_np, columns=['潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'], index = [_ for _ in range(1965, 2025)])
#     max_prec_df.to_csv(r'D:\pythonProject5\歙县\计算区域年极值暴雨\%d站%d_%dmnth%dh已确定日期的极值暴雨结束时间0608.csv'%(sta_num,mn1, mn2,perds))#已确定日期的
#     center_df.to_csv(r'D:\pythonProject5\歙县\计算区域年极值暴雨\%d站%d_%dmnth%dh已确定日期的极值暴雨中心频率0608.csv' % (sta_num, mn1, mn2, perds))
#     sta_pre_df.to_csv(r'D:\pythonProject5\歙县\计算区域年极值暴雨\%d站%d_%dmnth%dh已确定日期的极值暴雨各站雨量0608.csv' % (sta_num, mn1, mn2, perds))
# #max_prec_of_yr(6,7, 24, 11)
# #以逐小时资料提取3-12h年极值对应最大1h
# def max_1hpre_of_maxprec(perds,sta_num, mn1,mn2):
#     pretm_df = pd.read_csv(r'D:\pythonProject5\歙县\计算区域年极值暴雨\%d站%d_%dmnth%dh已确定日期的极值暴雨结束时间0608.csv'%(sta_num,mn1, mn2,perds), index_col=0)
#     max_1h_tm = []
#     for ti in pretm_df['time']:
#         tr = pd.date_range(end=ti, periods=perds, freq='h')
#         prec_h = pre_df1.loc[tr,:].mean(axis=1)
#         max_ = prec_h.idxmax()
#         print(max_)
#         max_1h_tm.append(max_)
#         max_tm_df = pd.DataFrame({'1h_time': max_1h_tm})
#         max_tm_df.to_csv(r'D:\pythonProject5\歙县\计算区域年极值暴雨\%d站%d_%dmnth%dh已确定的极值暴雨各时间段内最大1h0608.csv'%(sta_num,mn1, mn2,perds))
# #max_1hpre_of_maxprec(12,11,6,7)

# #提取24年年极值
# time_range2 = pd.date_range(start='2024-4-1 17:00:00', end='2024-10-28 03:00:00', freq='h')#
# pre_df_24 = pre_df.loc[time_range2,:]
# pre24_numeric = pre_df_24.replace('*', 0)
# rolling_24 = pre24_numeric.rolling(24).sum()
# max24 = rolling_24.max()
# max24_tm = []
# for cl in rolling_24.columns:
#     max24_tm.append(rolling_24[rolling_24[cl] == max24[cl]].index)
# alltime24 = list(itertools.chain.from_iterable(max24_tm))
# time_max24 = pd.Series(alltime24).mode().tolist()#.value_counts().idxmax()
# # print(alltime24)
# # print(time_max24)
# if len(time_max24) == 1:
#     time_range24 = pd.date_range(end=time_max24[0], periods=24, freq='1h')
#     pre24 = pre_df.loc[time_range24,:].sum()
# elif len(time_max24) > 1:
#     pre_meanl = []
#     for ti in time_max24:
#         time_range24_sub = pd.date_range(end=ti, periods=24, freq='1h')
#         pre24_sub = pre_df.loc[time_range24_sub, :].sum()
#         pre24sub_mean = pd.DataFrame(pre24_sub).mean()
#         pre_meanl.append(pre24sub_mean)
#     idx_ = np.array(pre_meanl).argmax()
#     time_range24 = pd.date_range(end=time_max24[idx_], periods=24, freq='1h')
#     pre24 = pre_df.loc[time_range24, :].sum()
# print(time_range24)
# extral_df = pd.read_excel(r'D:\pythonProject5\歙县\20250219-年极值序列分析结果\站点降水年极值\站点年最大24小时降雨量.xlsx', index_col=0,usecols=['year','潜口max','洽舍max','伏岭下max','大源max','呈川max','溪头max','新田max','许村max','杨溪max','渔梁max'])  #'屯溪max','黄备max','王村max',
# extral_tm = pd.read_excel(r'D:\pythonProject5\歙县\20250219-年极值序列分析结果\站点降水年极值\站点年最大24小时降雨量.xlsx', index_col=0,usecols=['year','潜口max-tm','洽舍max-tm','伏岭下max-tm','大源max-tm','呈川max-tm','溪头max-tm','新田max-tm','许村max-tm','杨溪max-tm','渔梁max-tm'])#'屯溪max-tm','黄备max-tm','王村max-tm',
# time_range_extral, max_end_time = [], []
# #extral_tm = pd.to_datetime(extral_tm)
# center_npi, pre_npi = np.zeros((59,10)), np.zeros((59,10))
# for yi in range(1965,2024):
#     ri = extral_tm.loc[yi,:]
#     most_common_tm = ri.value_counts().idxmax()
#     #print(most_common_tm)
#     max_end_time.append(most_common_tm)
#     tr1 = pd.date_range(end=most_common_tm, periods=24, freq='1h')
#     center_cnt1 = [0] * 10
#     pre_l = [0]*10
#     for t1 in tr1:
#         time_range_extral.append(t1)
#         dai = pre_df.loc[t1, :]
#         # dai_numeric = dai.replace('*', np.nan).dropna()
#         dai_numeric = dai.replace('*', 0).dropna()
#         max_sta_ind = np.argmax(dai_numeric.values.astype(float))
#         center_cnt1[max_sta_ind] += 1
#         pre_l += dai_numeric
#     center_npi[yi - 1965, :] = center_cnt1
#     pre_npi[yi - 1965, :] = pre_l
# sta_lat, sta_lon = [29.71,29.87,29.95,29.76,30.14,30.11,29.95,29.75,30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
# sta_area = [67.02796324, 224.3781601, 219.8601472, 127.3798547, 167.0288135, 326.6462229, 154.7758433, 236.8613273, 293.6710957, 220.6130146, 199.5666556,212.2695568, 239.1649736]
# #center_npi = np.zeros((45,13))
# # for yi in range(1980,2024):
# #     if yi != 2024:
# #         time_range = pd.date_range(start=f'{yi}-6-1 00:00:00',end=f'{yi}-8-31 23:00:00',freq='h')
# #     else:
# #         time_range = pd.date_range(start=f'{yi}-6-1 00:00:00', end=f'{yi}-8-31 23:00:00',freq='h')
# #
# #     print(time_range)
# # for ti in time_range_extral:
# #     center_cnt1 = [0] * 13
# #     dai = pre_df.loc[ti,:]
# #     dai_numeric = dai.replace('*', np.nan).dropna()
# #     if (dai_numeric.values.astype(float) >= 16).any():
# #         max_sta_ind = np.argmax(dai_numeric.values.astype(float))
# #         center_cnt1[max_sta_ind] += 1
# #     print(center_cnt1)
# #     center_npi[yi-1980,:] = center_cnt1
# # center_df = pd.DataFrame(center_npi, columns=['屯溪','潜口','洽舍','黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁'], index=[_ for _ in range(1980,2024)])
# # print(center_df)
# # center_df.to_csv(r'D:\FD\歙县部分\年极值24h对应暴雨中心0528.csv')
# pre_extral_df1 = pd.DataFrame(pre_npi, columns=['潜口','洽舍','伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'], index=[_ for _ in range(1965,2024)])
# pre_extral_df1 = pd.concat([pre_extral_df1, pd.DataFrame(pre24).T ], ignore_index=True)
# pre_extral_df1.index = [_ for _ in range(1965,2025)]
# print(pre_extral_df1)
# extra_time_df = pd.DataFrame({'结束时间': max_end_time})
# extra_time_df.to_csv(r'D:\pythonProject5\歙县\24h极值暴雨结束时间.csv')
# pre_extral_df1.to_csv(r'D:\FD\歙县部分\年极值1h对应雨量1965.csv')
#time_range1 = pd.date_range(start='1980-1-1 00:00:00', end='2024-10-31 23:00:00', freq='h')
#time_range2 = pd.date_range(start='2024-4-1 17:00:00', end='2024-10-28 03:00:00', freq='h')
#time_range = time_range1.union(time_range2)
#time_range = time_range1[time_range1.month.isin([6,7,8])]
# flag, length = 0, 0
# rainstor_df = pd.DataFrame()
# center_cnt = [0]*13
# for int, d in enumerate(time_range):#pre_da.index
#     # print(pre_df.index[254200+ int], type(pre_df.index[254200+ int]))
#     #print(d)
#     dic_pre = {}
#     dai = summer_pre.loc[[d],:]#['屯溪','潜口','洽舍','黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁']
#     #print(dai)
#     # mask = dai.apply(lambda x: not isinstance(x, str))
#     # filter_dai = dai[mask]
#     # 假设 dai 是 DataFrame，删除包含 '*' 的列
#     dai_numeric = dai.replace('*', np.nan).dropna()  # axis=1 删除列，axis=0 删除行
# # #     #pecenti = filter_dai.apply(lambda row: row.select_dtypes('number') > 50).mean() > 0.5
# # #     # 检查 filter_dai（某一行）是否有超过 50% 的数值列 > 50
# # #     # numeric_values = filter_dai.select_dtypes('number')  # 只选择数值列
# # #     # percent_above_threshold = (numeric_values > 16).mean()  # 计算比例
# # #     # resulti = percent_above_threshold > 0.5  # 判断是否超过 50%
# # # #     if (dai[pd.to_numeric(dai, errors='coerce').notna()] >= 16).mean() >= 0.5:#(pd.DataFrame(filter_dai).select_dtypes('number').gt(50).mean() > 0.5).any():(filter_dai >= 50).any():#
# # # #         if flag == 0:
# # # #             flag = 1
# # # #             length += 1
# # # #         elif flag == 1:
# # # #             length += 1
# # # #     else:
# # # #         if flag == 0:
# # # #             continue
# # # #         elif flag == 1:
# # # #             dic_pre['start_date'] = [pd.to_datetime(d) - pd.Timedelta(hours=length)]
# # # #             dic_pre['end_date'] = [pd.to_datetime(d) - pd.Timedelta(hours=1)]
# # # #             dic_pre['length'] = [length]
# # # #             flag, length = 0, 0
# # # #             pre_series = pd.DataFrame(dic_pre)
# # # #             rainstor_df = pd.concat([rainstor_df, pre_series])
# # # # print(rainstor_df)
# # # # rainstor_df.to_csv(r'D:\pythonProject5\歙县\xaj_raistorm_date_1h_50_0520.csv', index=False)
# # # #
# # # # rain_df = pd.read_csv(r'D:\pythonProject5\歙县\xaj_raistorm_date_1h_50_0520.csv')
# # # # sta_lat, sta_lon = [29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75,30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2,118.53, 118.53,118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
# # # # sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
# # # # merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')
# # # # lon1i, lat1i = np.linspace(118, 119, 200), np.linspace(29.5, 30.5, 200)
# # # # lon1, lat1 = np.meshgrid(lon1i, lat1i)
# # # # mask = contains(merge_shp.unary_union, lon1, lat1)
# # # # for ind, ri in rain_df.iterrows():
# # # #     for leni in range(ri['length']):
# # # #         ti = pd.to_datetime(ri['start_date']) + pd.Timedelta(hours=int(leni))
# # # #         dai = pre_df.loc[ti,:].values.astype(float)
# # # #         print(dai)
# # # #         fig1, ax1 = plt.subplots(1,1, figsize=(6, 6), subplot_kw={'projection': cc.PlateCarree()})
# # # #         ax1.set_extent([118, 118.9, 29.5, 30.3])
# # # #         ax1.set_xticks(np.arange(118, 118.9, 0.2))
# # # #         ax1.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=8)
# # # #         ax1.set_yticks(np.arange(29.5, 30.4, 0.2))
# # # #         ax1.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=8)
# # # #         sgp_.plot(ax=ax1, edgecolor='k', facecolor='none', zorder=2)
# # # #
# # # #         rbf1 = Rbf(sta_lon, sta_lat, dai, method='linear')
# # # #         z1 = rbf1(lon1, lat1)
# # # #         clipz1 = np.where(mask, z1, np.nan)
# # # #         clipped_zi1 = np.clip(clipz1, 0, None)
# # # #         c1 = ax1.contourf(lon1, lat1, clipped_zi1, cmap='Blues', zorder=1)
# # # #         cbpi = fig1.add_axes([0.48 + 0.42, 0.55 - 0.4, 0.02, 0.68])
# # # #         cbi = plt.colorbar(c1, cax=cbpi, orientation='vertical', extend='neither')
# # # #         safe_ti = str(ti).replace(":", "-").replace(" ", "_")
# # # #         fig1.savefig(r'D:\pythonProject5\歙县\pic\小时大范围暴雨\%s.jpg'%(safe_ti), dpi=300)
# # # #         plt.show()
#     if (dai_numeric.values.astype(float) >= 16).any():
#         print(dai.index)
#         max_sta_ind = np.argmax(dai.values.astype(float))
#         #暴雨中心统计
#         center_cnt[max_sta_ind] += 1
#         dai_volume = dai_numeric * sta_area
#         volume_series = pd.DataFrame(dai_volume, index=dai.index, columns=['屯溪','潜口','洽舍','黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁'])
#         rainstor_df = pd.concat([rainstor_df, volume_series])
# print(rainstor_df)
# rainstor_df.to_csv(r'D:\pythonProject5\歙县\暴雨体积0527.csv')
# # print(center_cnt)

# center_df = pd.read_csv(r'D:\pythonProject5\歙县\work_file\各站暴雨\14站梅雨期暴雨中心频率0615.csv', index_col=0)
# dai = center_df.mean()*45
# dai['临溪'] = center_df['临溪'].iloc[7:].mean()*45
# sta_lat, sta_lon = [29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75, 30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.53, 118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
# #[29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75, 30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.53, 118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
# # #[29.87,29.95,29.99,30.14,30.11,29.95,30.01,30.05,30,30.16,29.86], [118.29,118.2, 118.53,118.73,118.51,118.4,118.47,118.25,118.32,118.64,118.44]#29.99 118.53,
# sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
# merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')#r’D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp'  D:\pythonProject5\歙县\歙县工程1\新安江区间以上\新安江区间上游4326.shp
# lon1i, lat1i = np.linspace(118, 119, 200), np.linspace(29.5, 30.5, 200)
# lon1, lat1 = np.meshgrid(lon1i, lat1i)
# mask = contains(merge_shp.unary_union, lon1, lat1)
# fig1, ax1 = plt.subplots(1, 1, figsize=(6, 6), subplot_kw={'projection': cc.PlateCarree()})
# ax1.set_extent([118, 118.9, 29.5, 30.3])
# ax1.set_xticks(np.arange(118, 118.9, 0.2))
# ax1.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=8)
# ax1.set_yticks(np.arange(29.5, 30.4, 0.2))
# ax1.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=8)
# sgp_.plot(ax=ax1, edgecolor='k', facecolor='none', zorder=2)
# #ax1.scatter(sta_lon, sta_lat, color='blue', s=dai, label='Stations')
# rbf1 = Rbf(sta_lon, sta_lat,dai, method='gaussian')# dai.values.astype(float)
# z1 = rbf1(lon1, lat1)
# clipz1 = np.where(mask, z1, np.nan)
# clipped_zi1 = np.clip(clipz1, 0, None)
# c1 = ax1.contourf(lon1, lat1, clipped_zi1, cmap='Blues', zorder=1, levels=np.arange(0,201,20))#levels=[_ for _ in range(0,91,10)],
# #ax1.scatter(sta_lon[max_sta_ind], sta_lat[max_sta_ind], marker='o', s=50, color='red')
# cbpi = fig1.add_axes([0.48 + 0.42, 0.55 - 0.4, 0.02, 0.68])
# cbi = plt.colorbar(c1, cax=cbpi, orientation='vertical', extend='neither')
# #safe_ti = str(d).replace(":", "-").replace(" ", "_")
# #fig1.savefig(r'D:\pythonProject5\歙县\pic\2020_7_7\%s.jpg'%(safe_ti), dpi=300)
# fig1.savefig(r'D:\pythonProject5\歙县\work_file\各站暴雨\梅雨季小时暴雨中心平均频率0618.jpg', dpi=300)
# plt.show()

# center_df = pd.read_csv(r'D:\pythonProject5\歙县\work_file\8-9月\暴雨中心\台风季日暴雨中心频率0708.csv', index_col=0)
# # print(center_df)
# sta_lat, sta_lon = [29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75, 30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.53, 118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
# #[29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75, 30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.53, 118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
# #[29.87,29.95,29.99,30.14,30.11,29.95, 30.01,30.05,30,30.16,29.86], [118.29,118.2, 118.53, 118.73,118.51,118.4,118.47,118.25,118.32,118.64,118.44]#29.99 118.53,
# sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
# merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')#r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp'  D:\pythonProject5\歙县\歙县工程1\新安江区间以上\新安江区间上游4326.shp'
# lon1i, lat1i = np.linspace(118, 119, 200), np.linspace(29.5, 30.5, 200)
# lon1, lat1 = np.meshgrid(lon1i, lat1i)
# mask = contains(merge_shp.unary_union, lon1, lat1)
# fig1, ax1 = plt.subplots(2,2, figsize=(12, 12), subplot_kw={'projection': cc.PlateCarree()})#（20，20）
# fig1.subplots_adjust(hspace=0.3)
# t_l = ['(a) 1980-1989', '(b) 1990-1999', '(c) 2000-2012', '(d) 2013-2024']#, '(e) 2000-2004', '(f) 2005-2009', '(g) 2010-2014', '(h) 2015-2019', '(i) 2020-2024']
# # ax1.set_extent([118, 118.9, 29.5, 30.3])
# # ax1.set_xticks(np.arange(118, 118.9, 0.2))
# # ax1.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=8)
# # ax1.set_yticks(np.arange(29.5, 30.4, 0.2))
# # ax1.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=8)
# # sgp_.plot(ax=ax1, edgecolor='k', facecolor='none', zorder=2)
# for i in range(4):
#     ri, ci = i // 2, i % 2
#     # start_yr, end_yr = 1980+5*i, 1985+5*i
#     # da = center_df.loc[start_yr:end_yr, :]
#     if i == 0:
#         da = center_df.loc[1980:1990,:]
#         dai = da.mean()*10
#         dai['临溪'] = da['临溪'].iloc[7:].mean()
#     elif i ==1:
#         da = center_df.loc[1990:2000, :]
#         dai = da.mean()*10
#     elif i == 2:
#         da = center_df.loc[2000:2013, :]
#         dai = da.mean()*13
#     else:
#         da = center_df.loc[2013:2025, :]
#         dai = da.mean()*12#sum()
#     ax1[ri,ci].set_extent([118, 118.9, 29.5, 30.3])
#     ax1[ri,ci].set_xticks(np.arange(118, 118.9, 0.2))
#     ax1[ri,ci].set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=14)
#     ax1[ri,ci].set_yticks(np.arange(29.5, 30.4, 0.2))
#     ax1[ri,ci].set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=14)
#     ax1[ri,ci].set_title(t_l[i],loc='left', fontsize=16)
#     sgp_.plot(ax=ax1[ri,ci], edgecolor='k', facecolor='none', zorder=2)
#     # ax1[ri,ci].scatter(sta_lon, sta_lat, color='dodgerblue', s=dai * 10, label='Stations')
#     # markers = ['o']  # 圆形、方形、三角形、菱形
#     # labels = ['次数']  # 对应图例名称
#     # colors = ['dodgerblue']  # 颜色
#     # color1 = ['dodgerblue']  # 颜色
#     # # **手动创建用于图例的 scatter 对象**
#     # legend_handles = [plt.Line2D([ri], [ci], marker=markers[i], color='dodgerblue',linestyle='None', markerfacecolor=colors[i], markersize=8, label=labels[i]) for i in [0]]#取消横线,
#     # # 添加图例
#     # ax1[ri,ci].legend(handles=legend_handles, ncol=1, loc='lower left', fontsize=8, bbox_to_anchor=(0.05,0.06))
#     rbf1 = Rbf(sta_lon, sta_lat,dai.values.astype(float), method='linear')# dai.values.astype(float)
#     z1 = rbf1(lon1, lat1)
#     clipz1 = np.where(mask, z1, np.nan)
#     clipped_zi1 = np.clip(clipz1, 0, None)
#     print(np.nanmax(clipped_zi1), np.nanmin(clipped_zi1))
#     c1 = ax1[ri,ci].contourf(lon1, lat1, clipped_zi1, cmap='Blues', zorder=1, levels=np.arange(0,21,5), extend='max')#np.arange(0,19,3)  0,81,10
# cb_pos = fig1.add_axes([0.92,0.15,0.015,0.68])
# cbi = plt.colorbar(c1,cax=cb_pos, orientation='vertical', extend='neither')
# cbi.ax.tick_params(labelsize=16)
# fig1.savefig(r'D:\pythonProject5\歙县\work_file\8-9月\暴雨中心\台风季小时日暴雨中心频率分时段.jpg', dpi=300)
# plt.show()

# #年极值雨量分布及趋势
# pre_extral_df = pd.read_csv(r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\1965-2024_梅雨期1时年最大暴雨雨量0611.csv', index_col=0)
# pre_extral_df.index = [_ for _ in range(1965,2025)]
# area_l = [222.644372309, 219.8601472,181.16578729, 167.009236993, 295.972924364, 153.396329167, 155.287451882, 220.613014565, 199.566655621, 203.994593866, 96.257585873]#'潜口','洽舍',临溪, '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'
# area_l1 = [222.644372309,219.860147165,167.028813522,326.646222904,154.775843297,291.885849432,220.613014565,199.566655621,212.269556819,100.477623462]
# center_prel, area_prel, vol_prel, center_maxprel = [], [], [], []
# threshold = 16
# # xaj_shp = gpd.read_file(r'D:\pythonProject5\歙县\新安江区间以上3.shp')
# # xaj_4326 = xaj_shp.to_crs('epsg:4326')
# # xaj_4326.to_file(r'D:\pythonProject5\歙县\新安江区间上游4326.shp')
# for yi in range(1965, 2025):
#     dai = pre_extral_df.loc[yi,:]
#     #dai_numeric = dai.dropna()
#     pre_max = np.nanmax(dai.values)
#     center_maxprel.append(pre_max)
#     if yi >= 1987:
#         if (dai > threshold).any():
#             above_threshold_mean = dai[dai > threshold].mean()
#             center_prel.append(above_threshold_mean)
#             mask = dai >= threshold
#             area_index = np.where(mask)[0].tolist()
#             area_sum = sum(area_l[i] for i in area_index)
#             total_pre = sum(area_l[i]*dai[i] for i in area_index) / 10
#             #total_pre = area_sum * above_threshold_mean / 10
#             area_prel.append(area_sum), vol_prel.append(total_pre)
#         else:
#             # under_threshold_max = np.max(dai.values)
#             # center_prel.append(under_threshold_max)
#             area_prel.append(0), vol_prel.append(0),center_prel.append(0)
#     else:
#         dai_dropped = dai.drop('临溪')
#         if (dai_dropped > threshold).any():
#             above_threshold_mean = dai_dropped[dai_dropped > threshold].mean()
#             center_prel.append(above_threshold_mean)
#             mask = dai_dropped >= threshold
#             area_index = np.where(mask)[0].tolist()
#             area_sum = sum(area_l1[i] for i in area_index)
#             total_pre = sum(area_l1[i]*dai_dropped[i] for i in area_index) / 10
#             #total_pre = area_sum * above_threshold_mean / 10
#             area_prel.append(area_sum), vol_prel.append(total_pre)
#         else:
#             area_prel.append(0), vol_prel.append(0),center_prel.append(0)
# #pre_cha_df = pd.DataFrame({'暴雨区平均雨强':center_prel, '覆盖面积': area_prel, '降雨体积': vol_prel, '最大站点雨量': center_maxprel})
# # #pre_cha_df.to_csv(r'D:\pythonProject5\歙县\计算区域年极值暴雨\暴雨特征\24h年极值暴雨特征.csv', index_label=False)
def time_squence(l,y_s, ti, start_yr, sofar_yr, savefig):
    fig1, ax1 = plt.subplots(1, 1, figsize=(6, 6))
    yr_l = [_ for _ in range(start_yr,2025)]
    yr_l1 = [_ for _ in range(2000,2025)]
    mi, si, mi90, si90 = LinearRegression(), StandardScaler(), LinearRegression(), StandardScaler()
    y_, x_ = si.fit_transform(np.array(l)[15:].reshape(-1, 1)).flatten(), np.array(yr_l).reshape(-1, 1)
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
    ax1.plot(yr_l, l[15:], color='k', marker='o', markersize=3)
    ax1.plot(yr_l, y_2, color='red')
    ax1.plot(yr_l1, y_2_90, color='#FFA500')
    if p_value1 <= 0.1:
        equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} *\n'f'p_value1 = {p_value1:.2f}'#f'y1 = {slope_: .2f}x+{inter_: .2f} * \np_value = {p_value1: .2f}'
    elif p_value1 >= 0.1:
        equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} \n'f'p_value1 = {p_value1:.2f}'#f'y1 = {slope_: .2f}x+{inter_: .2f} \np_value = {p_value1: .2f}'
    ax1.text(0.7, 0.98, equation_1, ha='left', va='top', transform=ax1.transAxes, fontsize=10, color='red')#, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
    if p_value1_90 <= 0.1:
        equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} *\n'f'p_value2 = {p_value1_90:.2f}'#f'y2 = {slope_90: .2f}x+{inter_90: .2f} * \np_value = {p_value1_90: .2f}'
    elif p_value1_90 >= 0.1:
        equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} \n'f'p_value2 = {p_value1_90:.2f}'#f'y2 = {slope_90: .2f}x+{inter_90: .2f} \np_value = {p_value1_90: .2f}'
    ax1.text(0.05, 0.98, equation_2, ha='left', va='top', transform=ax1.transAxes, fontsize=10, color='#FFA500')#
    for i in range(ti):
        dai2 = l[15+i*5: 15+i*5+5]
        mean = np.mean(dai2)
        ax1.hlines(mean, yr_l[i*5], yr_l[i*5+4], color='blue')
    ax1.set_xlabel('年份', fontsize=12)
    ax1.set_ylabel('%s'%y_s, fontsize=12)
    fig1.savefig('%s'%savefig, dpi=300)
    plt.show()
#
# time_squence(center_maxprel, '降雨量/mm', 9, 1980, 35, r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\梅雨季内1h年极值暴雨最大站点雨量1980_0619.jpg')#降雨体积/万$\mathrm{m}^3$  覆盖面积/$ \mathrm{km}^2$
# time_squence(area_prel, '覆盖面积/$ \mathrm{km}^2$', 9, 1980, 35, r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\梅雨季内1h年极值暴雨覆盖范围1980_0619.jpg')
# time_squence(vol_prel, '降雨体积/万$\mathrm{m}^3$', 9, 1980, 35,  r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\梅雨季内1h年极值暴雨降雨体积1980_0619.jpg')
# time_squence(center_prel, '降雨量/mm', 9, 1980, 35, r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\梅雨季内1h年极值暴雨中心雨量1980_0619.jpg')
#     sta_lat, sta_lon = [29.87,29.95,30.14,30.11,29.95,30.01,30.05,30,30.16,29.86], [118.29,118.2,118.73,118.51,118.4,118.47,118.25,118.32,118.64,118.44]#29.99 118.53,
#     sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
#     merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\新安江区间上游4326.shp')
#     lon1i, lat1i = np.linspace(118, 119, 200), np.linspace(29.5, 30.5, 200)
#     lon1, lat1 = np.meshgrid(lon1i, lat1i)
#     mask = contains(merge_shp.unary_union, lon1, lat1)
#     fig1, ax1 = plt.subplots(1,1, figsize=(6, 6), subplot_kw={'projection': cc.PlateCarree()})
#     ax1.set_extent([118, 118.9, 29.5, 30.3])
#     ax1.set_xticks(np.arange(118, 118.9, 0.2))
#     ax1.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=12)
#     ax1.set_yticks(np.arange(29.5, 30.4, 0.2))
#     ax1.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=12)
#     sgp_.plot(ax=ax1, edgecolor='k', facecolor='none', zorder=2)
#     rbf1 = Rbf(sta_lon, sta_lat, dai.values, method='gaussian')  # dai.values.astype(float)
#     z1 = rbf1(lon1, lat1)
#     clipz1 = np.where(mask, z1, np.nan)
#     clipped_zi1 = np.clip(clipz1, 0, None)
#     c1 = ax1.contourf(lon1, lat1, clipped_zi1, cmap='Blues', zorder=1,levels = np.arange(0,201,20), extend='max')#
#     ax1.contour(lon1, lat1, clipped_zi1, levels=[100], colors='red', linewidths=2)
#     cb_pos = fig1.add_axes([0.92,0.15,0.015,0.68])
#     cbi = plt.colorbar(c1,cax=cb_pos, orientation='vertical', extend='neither')
#     cbi.ax.tick_params(labelsize=10)
#     fig1.savefig(r'D:\pythonProject5\歙县\pic\24h年极值雨量-仅新安江区间以上\%s雨量.jpg'%(yi), dpi=300)
#     plt.show()
# yr_l = [_ for _ in range(1980,2025)]
# yr_l1 = [_ for _ in range(1990,2025)]
# s_l, p_l = [], []
# for indi, ci in enumerate(center_df.columns):
#     cnti = center_df[ci].values
    # fig1, ax1 = plt.subplots(1, 1, figsize=(6, 6))
    # mi, si, mi90, si90 = LinearRegression(), StandardScaler(), LinearRegression(), StandardScaler(),
    # y_, x_ = si.fit_transform(cnti.reshape(-1, 1)).flatten(), np.array(yr_l).reshape(-1, 1)
    # y_90, x_90 = si90.fit_transform(cnti[10:].reshape(-1, 1)).flatten(), np.array(yr_l1).reshape(-1, 1)
    # mi.fit(x_, y_)
    # inter_, slope_ = mi.intercept_, mi.coef_[0]
    # y_1 = mi.predict(x_)
    # y_2 = si.inverse_transform(y_1.reshape(-1, 1)).flatten()
    #
    # mi90.fit(x_90, y_90)
    # inter_90, slope_90 = mi90.intercept_, mi90.coef_[0]
    # y_1_90 = mi90.predict(x_90)
    # y_2_90 = si90.inverse_transform(y_1_90.reshape(-1, 1)).flatten()
    #
    # slope1, intercept1, r_value1, p_value1, std_err1 = linregress(x_.flatten(), y_)
    # slope1_90, intercept1_90, r_value1_90, p_value1_90, std_err1_90 = linregress(x_90.flatten(), y_90)
    # ax1.plot(yr_l, cnti, color='k', marker='o', markersize=3)
    # ax1.plot(yr_l, y_2, color='red')
    # ax1.plot(yr_l1, y_2_90, color='#FFA500')
    # if p_value1 <= 0.1:
    #     equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} *\n'f'p_value1 = {p_value1:.2f}'#f'y1 = {slope_: .2f}x+{inter_: .2f} * \np_value = {p_value1: .2f}'
    # elif p_value1 >= 0.1:
    #     equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} \n'f'p_value1 = {p_value1:.2f}'#f'y1 = {slope_: .2f}x+{inter_: .2f} \np_value = {p_value1: .2f}'
    # ax1.text(0.7, 0.98, equation_1, ha='left', va='top', transform=ax1.transAxes, fontsize=10, color='red')#, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
    # if p_value1_90 <= 0.1:
    #     equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} *\n'f'p_value2 = {p_value1_90:.2f}'#f'y2 = {slope_90: .2f}x+{inter_90: .2f} * \np_value = {p_value1_90: .2f}'
    # elif p_value1_90 >= 0.1:
    #     equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} \n'f'p_value2 = {p_value1_90:.2f}'#f'y2 = {slope_90: .2f}x+{inter_90: .2f} \np_value = {p_value1_90: .2f}'
    # ax1.text(0.05, 0.98, equation_2, ha='left', va='top', transform=ax1.transAxes, fontsize=10, color='#FFA500')#
    # for i in range(9):
    #     dai2 = cnti[i*5: i*5+5]
    #     mean = np.mean(dai2)
    #     ax1.hlines(mean, yr_l[i*5], yr_l[i*5+4], color='blue')
    # ax1.set_xlabel('年份', fontsize=12)
    # ax1.set_ylabel('频率/次数', fontsize=12)
    # fig1.savefig(r'D:\FD\歙县部分\暴雨中心_%s.jpg'%(ci), dpi=300)
    # plt.show()
#     s_l.append(slope1), p_l.append(p_value1)
#     size = np.abs(s_l) / np.max(np.abs(s_l)) * 100  # 0.1
#     for ind_3, (si, pi) in enumerate(zip(s_l, p_l)):
#         if si > 0:
#             if pi <= 0.1:
#                 ax1.scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3], marker='^', color='#fa4224', edgecolor='k')
#             else:
#                 ax1.scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3], marker='^', facecolor='none', edgecolor='k')
#         else:
#             if pi <= 0.1:
#                 ax1.scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3], marker='v', color='#069af3', edgecolor='k')
#             else:
#                 ax1.scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3], marker='v', facecolor='none', edgecolor='k')
# # 定义 4 种不同的标记样式
# markers = ['^', 'v', '^', 'v']  # 圆形、方形、三角形、菱形
# labels = ['上升显著', '下降显著', '上升不显著', '下降不显著']  # 对应图例名称
# colors = ['#fa4224', '#069af3', 'none', 'none']  # 颜色
# color1 = ['#fa4224', '#069af3', '#fa4224', '#069af3']  # 颜色
# # **手动创建用于图例的 scatter 对象**
# legend_handles = [plt.Line2D([0], [0], marker=markers[i], color='k',linestyle='None', markerfacecolor=colors[i], markersize=8, label=labels[i]) for i in [0,2,1,3]]#取消横线,
# # 添加图例
# fig1.legend(handles=legend_handles, ncol=1, loc='lower left', fontsize=8, bbox_to_anchor=(0.15,0.12))
# fig1.savefig(r'D:\pythonProject5\歙县\pic\暴雨中心趋势0527.jpg', dpi=300)
# plt.show()

# sta_lat, sta_lon = [29.71,29.87,29.95,29.76,30.14,30.11,29.95,29.75,30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
# sta_name = ['屯溪','潜口','洽舍','黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁']
# fig1, ax1 = plt.subplots(1, 1, figsize=(6, 6), subplot_kw={'projection': cc.PlateCarree()})
# sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
# merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')
# ax1.set_extent([118, 118.9, 29.5, 30.3])
# ax1.set_xticks(np.arange(118, 118.9, 0.2))
# ax1.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=10)
# ax1.set_yticks(np.arange(29.5, 30.4, 0.2))
# ax1.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=10)
# sgp_.plot(ax=ax1, edgecolor='k', facecolor='none', zorder=2)
#
# # 绘制散点（站点位置）
# ax1.scatter(sta_lon, sta_lat, color='blue', s=20, label='Stations')
#
# # 标注名称
# for lon, lat, name in zip(sta_lon, sta_lat, sta_name):
#     ax1.text(lon, lat, name, fontsize=10, ha='center', va='bottom')
# plt.savefig(r'D:\pythonProject5\歙县\pic\站点分布图.jpg', dpi=300)
# plt.show()

# #泰森多边形
# points = [Point(lon, lat) for lon, lat in zip(sta_lon, sta_lat)]
# # 转换为等面积投影（示例：中国Albers投影）
# #albers_crs = "EPSG:4527"  # 中国Albers投影EPSG代码
# gdf = gpd.GeoDataFrame({'name': sta_name}, geometry=points, crs="EPSG:4326" )
# # gdf = gdf.to_crs(albers_crs)
# # sgp_ = sgp_.to_crs(albers_crs)
# multipoint = MultiPoint(points)
# voroni = voronoi_diagram(multipoint)
# gdf_vor = gpd.GeoDataFrame(geometry=list(voroni.geoms), crs=gdf.crs)
# # 关联站点名称
# gdf_vor["name"] = gdf["name"]
# gdf_vor_clip = gpd.overlay(gdf_vor, merge_shp, how='intersection')
# gdf_vor_clip['area'] = gdf_vor_clip.geometry.area/1e6 #unit : 平方公里
# total_A = gdf_vor_clip['area'].sum()
# gdf_vor_clip['area_percent'] = gdf_vor_clip['area'] / total_A * 100
# print(gdf_vor_clip)
# # 可视化
# fig, ax = plt.subplots(figsize=(10, 8))
# merge_shp.boundary.plot(ax=ax, color="black", linewidth=1, label="Boundary")
# gdf_vor_clip.plot(ax=ax, column="name", alpha=0.5, edgecolor="red", legend=True)
# gdf.plot(ax=ax, color="blue", markersize=50, label="Stations")
# plt.show()

# #暴雨体积绘图
# sta_name = ['屯溪','潜口','洽舍','黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁']
# volume_df = pd.read_csv(r'D:\FD\歙县部分\暴雨体积0527.csv', index_col=0)
# #volume_df['volume_sum'] = volume_df.sum(axis=1)
# volume_df.index = pd.to_datetime(volume_df.index)
# summer_data = volume_df[volume_df.index.month.isin([6.7,8])]
# volume_df['yr'] = volume_df.index.year
# volume_ = volume_df.groupby(['yr']).sum()
# print(volume_)
# for ind1, ci in enumerate(sta_name):
#     volume_sum = volume_df.groupby(['yr'])[ci].sum()
#     print(volume_sum.values)
#
#     volume_sum1 = np.round(volume_sum.values / 10, 3)
#     yr_l, yr_l1 = [_ for _ in range(1980,2025)], [_ for _ in range(1990,2025)]
#     fig1, ax1 = plt.subplots(1, 1, figsize=(6, 6))
#     mi, si, mi90, si90 = LinearRegression(), StandardScaler(), LinearRegression(), StandardScaler(),
#     y_, x_ = si.fit_transform(volume_sum1.reshape(-1, 1)).flatten(), np.array(yr_l).reshape(-1, 1)
#     y_90, x_90 = si90.fit_transform(volume_sum1[10:].reshape(-1, 1)).flatten(), np.array(yr_l1).reshape(-1, 1)
#     mi.fit(x_, y_)
#     inter_, slope_ = mi.intercept_, mi.coef_[0]
#     y_1 = mi.predict(x_)
#     y_2 = si.inverse_transform(y_1.reshape(-1, 1)).flatten()
#
#     mi90.fit(x_90, y_90)
#     inter_90, slope_90 = mi90.intercept_, mi90.coef_[0]
#     y_1_90 = mi90.predict(x_90)
#     y_2_90 = si90.inverse_transform(y_1_90.reshape(-1, 1)).flatten()
#
#     slope1, intercept1, r_value1, p_value1, std_err1 = linregress(x_.flatten(), y_)
#     slope1_90, intercept1_90, r_value1_90, p_value1_90, std_err1_90 = linregress(x_90.flatten(), y_90)
#     ax1.plot(yr_l, volume_sum1, color='k', marker='o', markersize=3)
#     ax1.plot(yr_l, y_2, color='red')
#     ax1.plot(yr_l1, y_2_90, color='#FFA500')
#     if p_value1 <= 0.1:
#         equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} *\n'f'p_value1 = {p_value1:.2f}'#f'y1 = {slope_: .2f}x+{inter_: .2f} * \np_value = {p_value1: .2f}'
#     elif p_value1 >= 0.1:
#         equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} \n'f'p_value1 = {p_value1:.2f}'#f'y1 = {slope_: .2f}x+{inter_: .2f} \np_value = {p_value1: .2f}'
#     ax1.text(0.7, 0.98, equation_1, ha='left', va='top', transform=ax1.transAxes, fontsize=10, color='red')#, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
#     if p_value1_90 <= 0.1:
#         equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} *\n'f'p_value2 = {p_value1_90:.2f}'#f'y2 = {slope_90: .2f}x+{inter_90: .2f} * \np_value = {p_value1_90: .2f}'
#     elif p_value1_90 >= 0.1:
#         equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} \n'f'p_value2 = {p_value1_90:.2f}'#f'y2 = {slope_90: .2f}x+{inter_90: .2f} \np_value = {p_value1_90: .2f}'
#     ax1.text(0.05, 0.98, equation_2, ha='left', va='top', transform=ax1.transAxes, fontsize=10, color='#FFA500')#
#     for i in range(9):
#         dai2 = volume_sum1[i*5: i*5+5]
#         mean = np.mean(dai2)
#         ax1.hlines(mean, yr_l[i*5], yr_l[i*5+4], color='blue')
#     ax1.set_xlabel('年份', fontsize=12)
#     ax1.set_ylabel('暴雨体积/（万m³）', fontsize=12)
#     fig1.savefig(r'D:\FD\歙县部分\暴雨体积_%s.jpg'%(ci), dpi=300)
#     plt.show()
# fig1, ax1 = plt.subplots(3, 3, figsize=(20, 20), subplot_kw={'projection': cc.PlateCarree()})
# for i in range(9):
#     ri, ci = i // 3, i % 3
#     start_, end_ = 1980+5*i, 1985+5*i
#     dai = volume_.loc[start_:end_, :]
#     dai1 = np.round(dai.mean() / 10)
#     print(dai1)
#     sgp_ = gpd.read_file(r'D:\FD\歙县部分\歙县工程1\歙县工程\研究区1_4326.shp')
#     #merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')
#     ax1[ri, ci].set_extent([118, 118.9, 29.5, 30.3])
#     ax1[ri, ci].set_xticks(np.arange(118, 118.9, 0.2))
#     ax1[ri, ci].set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=14)
#     ax1[ri, ci].set_yticks(np.arange(29.5, 30.4, 0.2))
#     ax1[ri, ci].set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=14)
#     sgp_.plot(ax=ax1[ri, ci], edgecolor='k', facecolor='none', zorder=2)
#
#     # 绘制散点（站点位置）
#     sizes = (dai1 - np.min(dai1)) / (np.max(dai1) - np.min(dai1)) * (200 - 50) + 50
#     ax1[ri, ci].scatter(sta_lon, sta_lat, color='blue', s=dai1*0.05, label='Stations')
#     ax1[ri, ci].set_title(t_l[i],loc='left', fontsize=14)
#sgp_ = gpd.read_file(r'D:\FD\歙县部分\歙县工程1\歙县工程\研究区1_4326.shp')
#merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')
# ax1.set_extent([118, 118.9, 29.5, 30.3])
# ax1.set_xticks(np.arange(118, 118.9, 0.2))
# ax1.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=12)
# ax1.set_yticks(np.arange(29.5, 30.4, 0.2))
# ax1.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=12)
# sgp_.plot(ax=ax1, edgecolor='k', facecolor='none', zorder=2)
#
# # 绘制散点（站点位置）
# dai1 = np.round(volume_.mean() / 10)
# sizes = (dai1 - np.min(dai1)) / (np.max(dai1) - np.min(dai1)) * (200 - 50) + 50
# ax1.scatter(sta_lon, sta_lat, color='blue', s=dai1*0.03, label='Stations')
# fig1.savefig(r'D:\FD\歙县部分\暴雨体积5年.jpg',dpi=300)
# plt.show()


# #排序
# pre_df2 = pre_df.replace('*', 0)
# pre_df2['mean'] = pre_df2.mean(axis=1)
# print(pre_df2)
# def sta_pre(coli):
#     tr1 = pd.date_range(start=f'{1980}-{8}-{1} 00:00:00', end=f'{2024}-{9}-{30} 23:00:00', freq='h')
#     tr = tr1[tr1.month.isin([8,9])]#tr1[((tr1.month == 6)&(tr1.day >= 15)) | ((tr1.month == 7)&(tr1.day <= 10))]
#     pre_da = pre_df2.loc[tr,coli]
#     print(pre_da)
#     pre_da1 = pre_da[pre_da >= 0.01]
#     pre_sorted = pre_da1.sort_values(ascending=False)
#     print(len(pre_sorted))
#     result = pre_sorted.head(int(len(pre_sorted)*0.1))
#     re_df = result.to_frame()
#     re_df['yr'] = re_df.index.year#pd.to_datetime(result.index).year
#     # for i in range(9):
#     #     yr_range = [_ for _ in range(1980+i*5, 1984+i*5)]
#     re_df['periods'] = (re_df['yr'] // 5 * 5).astype(str) + '-' + (re_df['yr'] // 5 * 5 + 4).astype(str)
#     periods_count = re_df['periods'].value_counts().sort_index()
#     periods_count1 = ((periods_count / int(len(pre_sorted)*0.1)) * 100).round(2)
#     re_df2 = pd.DataFrame({'cnt':periods_count, 'percent':periods_count1})
#     year_counts = re_df['yr'].value_counts().sort_index()
#     year_count1 = ((year_counts / int(len(pre_sorted) * 0.1)) * 100).round(2)
#     re_df3 = pd.DataFrame({'cnt': year_counts, 'percent': year_count1})
#     print(re_df, re_df3)
#     return re_df, re_df2, re_df3
#
# for ci in pre_df2.columns:
#     print(ci)
#     sta_pre_df1, sta_cnt_df1, sta_cnt_peryr_df = sta_pre(ci)
#     sta_pre_df1.to_csv(r'D:\pythonProject5\歙县\work_file\8-9月\单站排序\%s台风季雨量排序0708.csv'%(ci))
#     sta_cnt_df1.to_csv(r'D:\pythonProject5\歙县\work_file\8-9月\单站排序\%s台风季各年占比0708.csv' % (ci))
#     sta_cnt_peryr_df.to_csv(r'D:\pythonProject5\歙县\work_file\8-9月\单站排序\%s台风季单年占比0708.csv' % (ci))

#各站夏季暴雨中心
# pre_day_df = pd.read_excel(r'D:\pythonProject5\歙县\副本新安江流域-逐时降雨 1951-2024.xlsx', index_col=0, usecols=['tm', '屯溪','潜口','洽舍','临溪', '黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁'])
# #D:\pythonProject5\歙县\新安江流域-逐日降雨 1951-2024 的副本.xlsx', index_col=0, usecols=['tm', '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'])
# pre_day_df.index = pd.to_datetime(pre_day_df.index)
# pre_day_df.index = pre_day_df.index.round("1s")
# pre_ady_df1 = pre_day_df.replace('*',np.nan)
# print(pre_ady_df1)
# sta_pre_np, sta_center_np = np.zeros((45, 14)), np.zeros((45, 14))
# rainstorm_df = pd.DataFrame()
# for yr in range(1980, 2025):
#     prec_l, center_l = [0]*14, [0]*14
#     tr = pd.date_range(start=f'{yr}-{8}-{1} 00:00:00', end=f'{yr}-{9}-{30} 23:00:00', freq='1h')
#     for ti in tr:
#         pre_dai = pre_ady_df1.loc[ti,:]
#         if (pre_dai.values >= 16).any():#.sum() >= 4:#(pre_dai.values >= 16).any():#(pre_dai[pd.to_numeric(pre_dai, errors='coerce').notna()] > 16).any():
#             rainstorm_df = pd.concat([rainstorm_df, pre_dai])
#             prec_l += pre_dai.values
#             max_idx_ = np.nanargmax(pre_dai.values.astype(float))
#             center_l[max_idx_] += 1
#     sta_pre_np[yr-1980, :], sta_center_np[yr-1980, :] = prec_l, center_l
# center_df = pd.DataFrame(sta_center_np, columns=['屯溪','潜口','洽舍','临溪', '黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁'], index = [_ for _ in range(1980, 2025)])#
# #sta_pre_df = pd.DataFrame(sta_pre_np, columns=['屯溪','潜口','洽舍','临溪', '黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁'], index = [_ for _ in range(1980, 2025)])
# center_df.to_csv(r'D:\pythonProject5\歙县\work_file\8-9月\暴雨中心\台风季小时暴雨中心频率0708.csv')
# sta_pre_df.to_csv(r'D:\pythonProject5\歙县\work_file\各站暴雨\梅雨季每年日暴雨雨量累计0617.csv')
# rainstorm_df.to_csv(r'D:\pythonProject5\歙县\work_file\各站暴雨\梅雨季日暴雨0617.csv')
#center_cnt_df = pd.read_excel(r'D:\pythonProject5\歙县\work_file\各站暴雨\各站暴雨中心频率0610.xlsx',sheet_name='各站暴雨中心频率0610')
# for i in range(9):
#     center_cnt_5 = center_cnt_df.iloc[i*5:(i+1)*5,1:].sum()
#     print(center_cnt_5)
#     total_center_5 = np.sum(center_cnt_5)
#     print(total_center_5)
#     center_percent_5 = center_cnt_5 / total_center_5 * 100
#     print(center_percent_5)


#补充典型暴雨分布
sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
#merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\新安江区间以上\新安江区间上游4326.shp')
merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')
lon1i, lat1i = np.linspace(118, 119, 200), np.linspace(29.5, 30.5, 200)
lon1, lat1 = np.meshgrid(lon1i, lat1i)
mask = contains(merge_shp.unary_union, lon1, lat1)
sta_lat, sta_lon = [29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75,30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2,118.53, 118.53,118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]#[29.71,29.95,30.14,30.01,30.05,30,29.86], [118.33,118.2,118.73,118.47,118.25,118.32,118.44]#
typical_tr_ = pd.date_range(start=f'2020-07-07 00:00:00', end=f'2020-07-07 07:00:00', freq='h')
typical_pre_ = pre_df1.loc[typical_tr_,:].sum()
typical_pre_ = typical_pre_[typical_pre_ != 0]
print(typical_pre_)
figi, axi = plt.subplots(1,1, figsize=(5,5), subplot_kw={'projection':cc.PlateCarree()})
axi.set_extent([118, 118.9, 29.5, 30.3])
axi.set_xticks(np.arange(118, 118.9, 0.2))
axi.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=10)
axi.set_yticks(np.arange(29.5, 30.4, 0.2))
axi.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=10)
axi.set_title('2020-7-7 0时-7时',loc='left', fontsize=12)
sgp_.plot(ax=axi, edgecolor='k', facecolor='none', zorder=2)
rbf1 = Rbf(sta_lon, sta_lat,typical_pre_, method='gaussian')# dai.values.astype(float)
z1 = rbf1(lon1i, lat1i)
clipz1 = np.where(mask, z1, np.nan)
clipped_zi1 = np.clip(clipz1, 0, None)
print(np.nanmax(clipped_zi1), np.nanmin(clipped_zi1))
c1 = axi.contourf(lon1, lat1, clipped_zi1, cmap='Blues', zorder=1, levels=np.arange(0,101,10), extend='max')#np.arange(0,19,3)  0,81,10
axi.contour(lon1, lat1, clipped_zi1, color='red', zorder=2, levels=[50])
cb_pos = figi.add_axes([0.92,0.15,0.015,0.68])
cbi = plt.colorbar(c1,cax=cb_pos, orientation='vertical', extend='neither')
cbi.ax.tick_params(labelsize=10)
figi.savefig(r'D:\pythonProject5\歙县\2020暴雨_1.jpg', dpi=300)
plt.show()