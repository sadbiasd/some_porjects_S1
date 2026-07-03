# -*- coding：utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as cc
from matplotlib.patches import FancyArrowPatch
import geopandas as gpd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from collections import Counter
from sklearn.metrics import silhouette_score
import seaborn as sns
from scipy.interpolate import Rbf
from pykrige.ok import OrdinaryKriging
from shapely.vectorized import contains
import matplotlib
matplotlib.use('TkAgg')
import rioxarray
plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']


# pre_da = pd.read_excel(r'D:\pythonProject5\歙县\新安江流域-逐时降雨_1951-2023.xlsx',index_col=0)
# #print(pre_da)
# pre_da.drop(['临溪','*','缺测','Unnamed: 15'],axis=1,inplace=True)
# time_range = pd.date_range(start='1980-1-1 00:00:00', end='2023-12-31 23:00:00', freq='h')
# flag, length = 0, 0
# rainstor_df = pd.DataFrame()
# for d in time_range:#pre_da.index
#     dic_pre = {}
#     dai = pre_da.loc[d,:]#['屯溪','潜口','洽舍','黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁']
#     mask = dai.apply(lambda x: not isinstance(x, str))
#     filter_dai = dai[mask]
#     #pecenti = filter_dai.apply(lambda row: row.select_dtypes('number') > 50).mean() > 0.5
#     # 检查 filter_dai（某一行）是否有超过 50% 的数值列 > 50
#     # numeric_values = filter_dai.select_dtypes('number')  # 只选择数值列
#     # percent_above_threshold = (numeric_values > 16).mean()  # 计算比例
#     # resulti = percent_above_threshold > 0.5  # 判断是否超过 50%
#     if (filter_dai[pd.to_numeric(filter_dai, errors='coerce').notna()] > 16).mean() > 0.3:#(pd.DataFrame(filter_dai).select_dtypes('number').gt(50).mean() > 0.5).any():(filter_dai >= 50).any():#
#         if flag == 0:
#             flag = 1
#             length += 1
#         elif flag == 1:
#             length += 1
#     else:
#         if flag == 0:
#             continue
#         elif flag == 1:
#             dic_pre['start_date'] = [pd.to_datetime(d) - pd.Timedelta(days=length)]
#             dic_pre['end_date'] = [pd.to_datetime(d) - pd.Timedelta(days=1)]
#             dic_pre['length'] = [length]
#             flag, length = 0, 0
#             #print(dic_pre)
#             pre_series = pd.DataFrame(dic_pre)
#             rainstor_df = pd.concat([rainstor_df, pre_series])
# print(rainstor_df)
# rainstor_df.to_csv(r'D:\pythonProject5\歙县\xaj_raistorm_date_1h_30_0426.csv', index=False)
#rain_df1 = pd.read_csv(r'D:\pythonProject5\歙县\xaj_raistorm_date4.csv')
# pre_df1 = pd.DataFrame()
# for indx, ri in rain_df1.iterrows():
#     si, li = ri['start_date'], ri['length']
#     for ii in range(li):
#         d = pd.to_datetime(si) + pd.Timedelta(hours = ii)
#         pre_dai = pre_da.loc[str(d),:]
#         pre_df1 = pd.concat([pre_df1, pre_dai.to_frame().T])#
# print(pre_df1)
#pre_df1.to_csv(r'D:\pythonProject5\歙县\xaj_raistorm0421_4站.csv')


pre_da1 = pd.read_excel(r'D:\pythonProject5\歙县\新安江流域-逐时降雨_1951-2023.xlsx',index_col=0)
rain_df1 = pd.read_csv(r'D:\pythonProject5\歙县\xaj_raistorm_date_1h_50_0425.csv')
pre_da1.drop(['临溪','*','缺测','Unnamed: 15'],axis=1,inplace=True)#'58523','58531'
sta_lat, sta_lon = [29.71,29.87,29.95,29.76,30.14,30.11,29.95,29.75,30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2,118.53,118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]#[30.08, 29.93,29.87,29.72], [118.58,117.93, 118.43,118.28]
fig1,ax1 = plt.subplots(2,2,figsize=(12,12), subplot_kw={'projection': cc.PlateCarree()})
fig3,ax3 = plt.subplots(2,2,figsize=(12,12), subplot_kw={'projection': cc.PlateCarree()})
sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')
lon1i, lat1i = np.linspace(118,119,200), np.linspace(29.5,30.5,200)
lon1, lat1 = np.meshgrid(lon1i, lat1i)
mask = contains(merge_shp.unary_union, lon1, lat1)

fig2,ax2 = plt.subplots(2,2,figsize=(12,12), subplot_kw={'projection': 'polar'})
fig4,ax4 = plt.subplots(1,figsize=(6,6))
dis_80 ,dis_10 ,direction_80, direction_10, situation_80, situation_10 = [], [], [], [], [], []
dis_90 ,dis_00 ,direction_90, direction_00, situation_90, situation_00 = [], [], [], [], [], []
lon_s8, lon_s1, lat_s8, lat_s1 = [], [], [], []
lon_e8, lon_e1, lat_e8, lat_e1 = [], [], [], []
lon_s9, lon_s0, lat_s9, lat_s0 = [], [], [], []
lon_e9, lon_e0, lat_e9, lat_e0 = [], [], [], []
pre1, pre8, s1, s8,n1, n8 = [0 for i in range(len(sta_lon))], [0 for i2 in range(len(sta_lon))], [0 for i3 in range(len(sta_lon))], [0 for i4 in range(len(sta_lon))],0,0
pre0, pre9, s0, s9,n0, n9 = [0 for i5 in range(len(sta_lon))], [0 for i6 in range(len(sta_lon))], [0 for i7 in range(len(sta_lon))], [0 for i8 in range(len(sta_lon))],0,0
for indx, prei in rain_df1.iterrows():
    flag = 0
    si, li = pd.to_datetime(prei['start_date']), prei['length']
    time_range = pd.date_range(start=si, periods=li, freq='h')
    #print(time_range)
    for ti in time_range:
        dai = pre_da1.loc[ti,:]
        dai = dai[dai != '*']
        max_col_name = dai.idxmax()  # 最大值的列名，比如 'b'
        max_col_pos = pre_da1.columns.get_loc(max_col_name)  # 列名转位置索引
        if 1980 <= si.year < 1990:
            pre8 = [x+y for x,y in zip(pre8,dai)]
            s8[max_col_pos] += 1
            n8 += 1
            #lon_s8.append(sta_lon[max_col_pos]), lat_s8.append(sta_lat[max_col_pos])
        elif 2010 <= si.year < 2024:
            pre1 = [x+y for x,y in zip(pre1,dai)]
            s1[max_col_pos] += 1
            n1 += 1
            # lon_s1.append(sta_lon[max_col_pos]), lat_s1.append(sta_lat[max_col_pos])
        elif 2000 <= si.year < 2010:
            pre0 = [x+y for x,y in zip(pre0,dai)]
            s0[max_col_pos] += 1
            n0 += 1
        elif 1990 <= si.year < 2000:
            pre9 = [x+y for x,y in zip(pre9,dai)]
            s9[max_col_pos] += 1
            n9 += 1
pre1, pre8, pre0, pre9 = [i/n1 for i in pre1], [i2/n1 for i2 in pre8],[i3/n1 for i3 in pre0], [i4/n1 for i4 in pre9]
ll, til = [s8, s9, s0, s1], ['(a)1980-1989 暴雨中心', '(b)1990-1999 暴雨中心', '(c)2000-2009 暴雨中心', '(d)2010-2023 暴雨中心 ']#[[i/10 for i in s8], [i/10 for i in s9], [i/10 for i in s0], [i/14 for i in s1]]
flat_ss = [item for subl in ll for item in subl]
for ind, lii in enumerate(ll):
    ri, ci = ind // 2, ind % 2
    ax1[ri, ci].set_extent([118,118.9,29.5,30.3])
    ax1[ri,ci].set_xticks(np.arange(118, 118.9, 0.2))
    ax1[ri,ci].set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=8)
    ax1[ri,ci].set_yticks(np.arange(29.5, 30.4, 0.2))
    ax1[ri,ci].set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=8)
    ax1[ri, ci].set_title(til[ind], fontsize=10, loc='left')
    sgp_.plot(ax=ax1[ri,ci], edgecolor='k', facecolor='none', zorder=2)

    lon, lat = np.meshgrid(sta_lon, sta_lat)
    r1 = Rbf(sta_lon, sta_lat, lii, method='linear')
    zi = r1(lon1, lat1)
    # ok1 = OrdinaryKriging(x=sta_lon, y=sta_lat, z=lii,variogram_model='linear')
    # zi = ok1.execute('grid', lon1, lat1)
    # print(zi)
    # zi.rio.set_spatial_dims(x_dim='lon', y_dim='lat',inplace=True)
    # zi.rio.write_crs('EPSG:4326', inplace=True)
    clipped_zi = np.where(mask, zi, np.nan)#zi.rio.clip(merge_shp.geometry, merge_shp.crs, drop=True, invert=False)
    sizei = (lii-np.min(flat_ss))/(np.max(flat_ss)-np.min(flat_ss)) * 250+5
    #ax1[ri,ci].scatter(sta_lon, sta_lat, s=sizei)
    clipped_zi1 = np.clip(clipped_zi,0,None)
    c1 = ax1[ri,ci].contourf(lon1, lat1, clipped_zi1, cmap='Blues',zorder=1)
    cbpi = fig1.add_axes([0.48+0.42*ci,0.55-0.42*ri,0.01,0.3])
    cbi = plt.colorbar(c1, cax=cbpi, orientation='vertical',extend='neither')
#
# #     time_range = pd.date_range(start=si, periods=24*li, freq='h')#3~6小时或者动态
# #     lon_l1, lat_l1, direction_l1, dis_l1 = [], [], [], []
# #     for ti in time_range:
# #         dai = pre_da1.loc[ti,:]
# #         dai = dai[dai != '*']
# #         max_col_name = dai.idxmax()  # 最大值的列名，比如 'b'
# #         max_col_pos = pre_da1.columns.get_loc(max_col_name)  # 列名转位置索引
# #         #print(dai)
# #         # center_lon = (sum(x*y for (x,y) in zip(dai, sta_lon))) / (sum(dai))
# #         # center_lat = (sum(x * y for (x, y) in zip(dai, sta_lat))) / (sum(dai))
# #         lon_l1.append(sta_lon[max_col_pos]), lat_l1.append(sta_lat[max_col_pos])
# #     #print(lon_l1, np.mean(lon_l1))
# #     # if 1980 <= si.year < 1990:
# #     #     ax3.scatter(lon_l1, lat_l1, marker='o', color='darkorange', s=5)
# #     # elif 2000 <= si.year :
# #     #     ax3.scatter(lon_l1, lat_l1, marker='o', color='#02ccfe', s=5)
# #     lon_delta, lat_delat = np.diff(lon_l1), np.diff(lat_l1)
# #     for x,y in zip(lon_delta, lat_delat):
# #         if x == 0 and y == 0:
# #             dis_l1.append(0), direction_l1.append(0)
# #         else:
# #             distanci = np.sqrt((x*111)**2+(y*111)**2)
# #             directioni = np.arctan2(y, x)
# #             direction2 = np.degrees(directioni)
# #             dis_l1.append(distanci), direction_l1.append(direction2)
# #     for i in dis_l1:
# #         if i == 0:
# #             if 1980 <= si.year < 1990:
# #                 situation_80.append(0)
# #             elif 1990 <= si.year < 2000:
# #                 situation_90.append(0)
# #             elif 2000 <= si.year < 2010:
# #                 situation_00.append(0)
# #             elif 2010 <= si.year < 2024:
# #                 situation_10.append(0)
# #         elif 0<i<10:
# #             if 1980 <= si.year < 1990:
# #                 situation_80.append(1)
# #             elif 1990 <= si.year < 2000:
# #                 situation_90.append(1)
# #             elif 2000 <= si.year < 2010:
# #                 situation_00.append(1)
# #             elif 2010 <= si.year < 2024:
# #                 situation_10.append(1)
# #         elif i >= 10:
# #             if 1980 <= si.year < 1990:
# #                 situation_80.append(2)
# #             elif 1990 <= si.year < 2000:
# #                 situation_90.append(2)
# #             elif 2000 <= si.year < 2010:
# #                 situation_00.append(2)
# #             elif 2010 <= si.year < 2024:
# #                 situation_10.append(2)
# # cnt8, cnt9, cnt0, cnt1 = Counter(situation_80),Counter(situation_90), Counter(situation_00), Counter(situation_10)
# # cnt_l, situation_l = [cnt8, cnt9, cnt0, cnt1], [situation_80, situation_90, situation_00, situation_10]
# # for indi, cnti in enumerate(cnt_l):
# #     cnt_dici = {k: cnti1 for k, cnti1 in cnti.items()}
# #     print(cnt_dici)
#     #     if i >= 10 :
#     #         flag = 1
#     #         indi = dis_l1.index(i)
#     #         if 1980 <= si.year < 1990:
#     #             # ax1.scatter(lon_l1[indi], lat_l1[indi], marker='o',color='darkorange', s=5)
#     #             # ax1.scatter(lon_l1[indi+1], lat_l1[indi+1], marker='o', color='darkorange', s=5)
#     #             # arrowi = FancyArrowPatch((lon_l1[indi], lat_l1[indi] ), (lon_l1[indi+1], lat_l1[indi+1]), arrowstyle='-|>', mutation_scale=5, linewidth=0, color='darkorange', lw=1, alpha=0.5)
#     #             # ax1.add_patch(arrowi)
#     #             direction_80.append(direction_l1[indi]), dis_80.append(dis_l1[indi]), lon_s8.append(lon_l1[indi]), lon_e8.append(lon_l1[indi+1]), lat_s8.append(lat_l1[indi]), lat_e8.append(lat_l1[indi+1])
#     #         elif 1990 <= si.year < 2000:
#     #             direction_90.append(direction_l1[indi]), dis_90.append(dis_l1[indi]), lon_s9.append( lon_l1[indi]), lon_e9.append(lon_l1[indi + 1]), lat_s9.append(lat_l1[indi]), lat_e9.append( lat_l1[indi + 1])
#     #         elif 2000<= si.year <2010:
#     #             direction_00.append(direction_l1[indi]), dis_00.append(dis_l1[indi]), lon_s0.append(lon_l1[indi]), lon_e0.append(lon_l1[indi + 1]), lat_s0.append(lat_l1[indi]), lat_e0.append(lat_l1[indi + 1])
#     #         elif 2010 <= si.year :
#     #             # ax1.scatter(lon_l1[indi], lat_l1[indi], marker='o',color='#02ccfe', s=5)
#     #             # ax1.scatter(lon_l1[indi+1], lat_l1[indi+1], marker='o', color='#02ccfe', s=5)
#     #             # arrowi = FancyArrowPatch((lon_l1[indi], lat_l1[indi] ), (lon_l1[indi+1], lat_l1[indi+1]), arrowstyle='-|>', mutation_scale=5, linewidth=0, color='#02ccfe', lw=1, alpha=0.5)
#     #             # ax1.add_patch(arrowi)
#     #             direction_10.append(direction_l1[indi]), dis_10.append(dis_l1[indi]), lon_s1.append(lon_l1[indi]), lon_e1.append(lon_l1[indi+1]), lat_s1.append(lat_l1[indi]), lat_e1.append(lat_l1[indi+1])
#     #     elif i == 0:
#     #         continue
#     # if flag == 1:
#     #     if 1980 <= si.year < 1990:
#     #         situation_80.append(1)
#     #     elif 1990 <= si.year < 2000:
#     #         situation_90.append(1)
#     #     elif 2000 <= si.year < 2010:
#     #         situation_00.append(1)
#     #     elif 2010 <= si.year :
#     #         situation_10.append(1)
#     # elif flag == 0:
#     #     if 1980 <= si.year < 1990:
#     #         situation_80.append(0)
#     #     elif 1990 <= si.year < 2000:
#     #         situation_90.append(0)
#     #     elif 2000 <= si.year < 2010:
#     #         situation_00.append(0)
#     #     elif 2010 <= si.year :
#     #         situation_10.append(0)
# # # #玫瑰图
# # bin_edges = np.linspace(0,360,37)
# # # 3. 准备极坐标数据
# # theta = np.radians(bin_edges[:-1])# 转换为弧度，注意要用 bin 的左边界
# # width = 2 * np.pi / 36 # 每个扇区的宽度
# # h8,_ = np.histogram(direction_80, bins=bin_edges)
# # h1,_ = np.histogram(direction_10, bins=bin_edges)
# # h9,_ = np.histogram(direction_90, bins=bin_edges)
# # h0,_ = np.histogram(direction_00, bins=bin_edges)
# # h_l,titlel,colorl = [h8, h9, h0, h1], ['(a)1980-1990 移动方向', '(b)1990-2000 移动方向', '(c)2000-2010 移动方向', '(d)2010-2023 移动方向 '], ['#fc824a','#fe828c','#a2cffe','#90fda9']
# # for ind, hi in enumerate(h_l):
# #     ri,ci = ind // 2, ind % 2
# #     bi = ax2[ri,ci].bar(theta, hi/hi.sum()*100, width=width, bottom=0.0, edgecolor=colorl[ind])
# # # b8 = ax2.bar(theta, h8/h8.sum()*100, width=width, bottom=0.0, edgecolor='#fc824a')
# # # b1 = ax2.bar(theta, h1/h1.sum()*100, width=width, bottom=0.0, edgecolor='#fe828c')
# # # b9 = ax2.bar(theta, h9/h9.sum()*100, width=width, bottom=0.0, edgecolor='#a2cffe')
# # # b0 = ax2.bar(theta, h0/h0.sum()*100, width=width, bottom=0.0, edgecolor='#90fda9')
# # # for bi in b8:
# # #     bi.set_alpha(0.5)
# # #     bi.set_facecolor('#fc824a')
# # # for bi in b1:
# # #     bi.set_alpha(0.5)
# # #     bi.set_facecolor('#fe828c')
# # # for bi in b9:
# # #     bi.set_alpha(0.5)
# # #     bi.set_facecolor('#a2cffe')
# #     for bi in bi:
# #         bi.set_alpha(0.5)
# #         bi.set_facecolor(colorl[ind])
# #     ax2[ri,ci].set_theta_zero_location("E")  # 0° 在东方
# #     ax2[ri,ci].set_theta_direction(1)       # 逆时针方向
# #     ax2[ri,ci].set_title(titlel[ind], loc='left', fontsize=10)
# #     ax2[ri,ci].tick_params(labelsize=8)
# #     # 设置百分比格式的径向标签
# #     ax2[ri,ci].set_yticks([5,10,15,20])##[20, 40, 60, 80, 100]
# #     ax2[ri,ci].set_yticklabels(['5%','10%','15%','20%'])##['20%', '40%', '60%', '80%', '100%']
# #
# # #移动路径聚类
# # start_point1= np.array([[x,y] for x,y in zip(lon_s1, lat_s1)])
# # start_point8= np.array([[x,y] for x,y in zip(lon_s8, lat_s8)])
# # end_point1= np.array([[x,y] for x,y in zip(lon_e1, lat_e1)])
# # end_point8= np.array([[x,y] for x,y in zip(lon_e8, lat_e8)])
# # start_point9= np.array([[x,y] for x,y in zip(lon_s9, lat_s9)])
# # start_point0= np.array([[x,y] for x,y in zip(lon_s0, lat_s0)])
# # end_point9= np.array([[x,y] for x,y in zip(lon_e9, lat_e9)])#[(x,y) for x,y in zip(lon_e9, lat_e9)]
# # end_point0= np.array([[x,y] for x,y in zip(lon_e0, lat_e0)])
# # x1,x8,x9,x0 = np.hstack([start_point1, end_point1]), np.hstack([start_point8, end_point8]), np.hstack([start_point9, end_point9]), np.hstack([start_point0, end_point0])#np.column_stack([dis_10, direction_10]), np.column_stack([dis_80, direction_80]),np.column_stack([dis_90, direction_90]), np.column_stack([dis_00, direction_00])#
# # s1, s8, s9, s0 = StandardScaler().fit_transform(x1), StandardScaler().fit_transform(x8), StandardScaler().fit_transform(x9), StandardScaler().fit_transform(x0)
# # # #参数网格
# # # eps_values = np.linspace(0.1, 1.0, 10)
# # # min_samples_values = np.arange(2,11, 1)
# # #
# # # results = []
# # # for eps in eps_values:
# # #     for min_samples in min_samples_values:
# # #         clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(s8)
# # #         labels = clustering.labels_
# # #         n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
# # #
# # #         # 仅在有实际聚类时计算指标
# # #         if n_clusters > 0:
# # #             valid_mask = labels != -1
# # #             if len(np.unique(labels[valid_mask])) > 1:
# # #                 silhouette = silhouette_score(s8[valid_mask], labels[valid_mask])
# # #             else:
# # #                 silhouette = -1
# # #             noise_ratio = np.sum(labels == -1) / len(labels)
# # #             results.append({
# # #                 'eps': eps,
# # #                 'min_samples': min_samples,
# # #                 'n_clusters': n_clusters,
# # #                 'silhouette': silhouette,
# # #                 'noise_ratio': noise_ratio
# # #             })
# # #
# # # # 转为DataFrame并可视化
# # # df_results = pd.DataFrame(results)
# # # df_results.to_csv(r'D:\pythonProject5\歙县\80后聚类效果.csv')
# # # print(df_results.sort_values('silhouette', ascending=False))
# # # sns.lineplot(data=df_results, x='eps', y='silhouette', hue='min_samples', marker='o', ax= ax4)
# # # plt.title('Silhouette Score vs. EPS (by min_samples)')
# # # plt.show()
# # c1, c8,c9, c0 = DBSCAN(eps=0.1, min_samples=2).fit(s1), DBSCAN(eps=0.1, min_samples=2).fit(s8), DBSCAN(eps=0.1, min_samples=2).fit(s9), DBSCAN(eps=0.1, min_samples=2).fit(s0)
# # label1, label8, label9, label0 = c1.labels_, c8.labels_,c9.labels_, c0.labels_
# # label11, label88, label99, label00 = Counter(label1), Counter(label8), Counter(label9),Counter(label0)
# # print(label11,label88,label99,label00)
# # top_l1, top_l8 = [lai for lai, cots in label11.most_common(10) if lai != -1], [lai for lai, cots in label88.most_common(10) if lai != -1]
# # top_l9, top_l0 = [lai for lai, cots in label99.most_common(10) if lai != -1], [lai for lai, cots in label00.most_common(10) if lai != -1]
# # n1, n8, n9, n0 = len(set(label1)) - (1 if -1 in label1 else 0), len(set(label8)) - (1 if -1 in label8 else 0),len(set(label9)) - (1 if -1 in label9 else 0), len(set(label0)) - (1 if -1 in label0 else 0)
# # color1, color8 = plt.cm.Greens(np.linspace(0.5,1,len(np.unique(label1)))), plt.cm.Oranges(np.linspace(0.5,1,len(np.unique(label8))))
# # color9, color0 = plt.cm.Reds(np.linspace(0.5,1,len(np.unique(label9)))), plt.cm.Blues(np.linspace(0.5,1,len(np.unique(label0))))
# # # for cid in np.unique(label1):
# # #     if cid == -1:
# # #         continue
# # #     clus_indi = np.where(label1 == cid)[0]
# # #     clu_lons, clu_lats = [lon_s1[i] for i in clus_indi], [lat_s1[i] for i in clus_indi]
# # #     median_lons, median_lats = np.median(clu_lons, axis=0), np.median(clu_lats, axis=0)
# # #     clu_lone, clu_late = [lon_e1[i] for i in clus_indi], [lat_e1[i] for i in clus_indi]
# # #     median_lone, median_late = np.median(clu_lone, axis=0), np.median(clu_late, axis=0)
# # #     ax1.scatter(clu_lons, clu_lats, marker='o',color=color1[cid], s=5)
# # #     ax1.scatter(clu_lone, clu_late, marker='o', color=color1[cid], s=5)
# # #     arrowi = FancyArrowPatch((median_lons, median_lats), (median_lone, median_late), arrowstyle='-|>', mutation_scale=5, linewidth=0, color='red', lw=1, alpha=0.5)
# # #     ax3.add_patch(arrowi)
# # # for cid in np.unique(label8):
# # #     if cid == -1:
# # #         continue
# # #     clus_indi = np.where(label8 == cid)[0]
# # #     clu_lons, clu_lats = [lon_s8[i] for i in clus_indi], [lat_s8[i] for i in clus_indi]
# # #     median_lons, median_lats = np.median(clu_lons, axis=0), np.median(clu_lats, axis=0)
# # #     clu_lone, clu_late = [lon_e8[i] for i in clus_indi], [lat_e8[i] for i in clus_indi]
# # #     median_lone, median_late = np.median(clu_lone, axis=0), np.median(clu_late, axis=0)
# # #     # ax1.scatter(median_lons, median_lats, marker='o',color='darkorange', s=5)
# # #     # ax1.scatter(median_lone, median_late, marker='o', color='darkorange', s=5)
# # #     ax1.scatter(clu_lons, clu_lats, marker='o',color=color8[cid], s=5)
# # #     ax1.scatter(clu_lone, clu_late, marker='o', color=color8[cid], s=5)
# # #     arrowi = FancyArrowPatch((median_lons, median_lats), (median_lone, median_late), arrowstyle='-|>', mutation_scale=5, linewidth=0, color='darkorange', lw=1, alpha=0.5)
# # #     ax3.add_patch(arrowi)
# # # for cid in np.unique(label9):
# # #     if cid == -1:
# # #         continue
# # #     clus_indi = np.where(label9 == cid)[0]
# # #     clu_lons, clu_lats = [lon_s1[i] for i in clus_indi], [lat_s1[i] for i in clus_indi]
# # #     median_lons, median_lats = np.median(clu_lons, axis=0), np.median(clu_lats, axis=0)
# # #     clu_lone, clu_late = [lon_e1[i] for i in clus_indi], [lat_e1[i] for i in clus_indi]
# # #     median_lone, median_late = np.median(clu_lone, axis=0), np.median(clu_late, axis=0)
# # #     ax1.scatter(clu_lons, clu_lats, marker='o',color=color9[cid], s=5)
# # #     ax1.scatter(clu_lone, clu_late, marker='o', color=color9[cid], s=5)
# # #     arrowi = FancyArrowPatch((median_lons, median_lats), (median_lone, median_late), arrowstyle='-|>', mutation_scale=5, linewidth=0, color='blue', lw=1, alpha=0.5)
# # #     ax3.add_patch(arrowi)
# # # for cid in np.unique(label0):
# # #     if cid == -1:
# # #         continue
# # #     clus_indi = np.where(label0 == cid)[0]
# # #     clu_lons, clu_lats = [lon_s1[i] for i in clus_indi], [lat_s1[i] for i in clus_indi]
# # #     median_lons, median_lats = np.median(clu_lons, axis=0), np.median(clu_lats, axis=0)
# # #     clu_lone, clu_late = [lon_e1[i] for i in clus_indi], [lat_e1[i] for i in clus_indi]
# # #     median_lone, median_late = np.median(clu_lone, axis=0), np.median(clu_late, axis=0)
# # #     ax1.scatter(clu_lons, clu_lats, marker='o',color=color0[cid], s=5)
# # #     ax1.scatter(clu_lone, clu_late, marker='o', color=color0[cid], s=5)
# # #     arrowi = FancyArrowPatch((median_lons, median_lats), (median_lone, median_late), arrowstyle='-|>', mutation_scale=5, linewidth=0, color='green', lw=1, alpha=0.5)
# # #     ax3.add_patch(arrowi)
# # sl, el = [start_point8, start_point9, start_point0, start_point1], [end_point8, end_point9, end_point0, end_point1]
# # #tl, titlel,colorl = [label8, label9, label0, label1], ['(a)1980-1990', '(b)1990-2000', '(c)2000-2010', '(d)2010-2023'], ['#fc824a','#fe828c','#a2cffe','#90fda9']
# # tl, titlel,colorl = [top_l8, top_l9, top_l0, top_l1], ['(a)1980-1990', '(b)1990-2000', '(c)2000-2010', '(d)2010-2023'], ['#fc824a','#fe828c','#a2cffe','#90fda9']
# # #print(tl)
# # ll1, ll2, ll3, ll4 = [lon_s8, lon_s9, lon_s0, lon_s1], [lon_e8, lon_e9, lon_e0, lon_e1], [lat_s8, lat_s9, lat_s0, lat_s1], [lat_e8, lat_e9, lat_e0, lat_e1]
# # colorll, counterl = [color8, color9, color0, color1], [label88, label99, label00, label11]
# # flat_counter = [item for subl in counterl for k,item in subl.items()]
# # cnts_min, cnts_max = min(flat_counter), max(flat_counter)
# # for i in range(4):
# #     ri,ci = i // 2, i % 2
# #     sgp_.plot(ax=ax3[ri,ci], edgecolor='k', facecolor='none', zorder=2)
# #     ax3[ri,ci].set_xticks(np.arange(118, 118.9, 0.2))
# #     ax3[ri,ci].set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'])
# #     ax3[ri,ci].set_yticks(np.arange(29.5, 30.6, 0.2))
# #     ax3[ri,ci].set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N', '30.5°N'])
# #     for cid in tl[i]:
# #
# #         if cid == -1:
# #             continue
# #         clus_indi = np.where(tl[i] == cid)[0]
# #         sizei = {k: ((cnts-cnts_min)/(cnts_max-cnts_min))*250+5 for k, cnts in counterl[i].items()}
# #         clu_lons, clu_lats = [ll1[i][i1] for i1 in clus_indi], [ll3[i][i2] for i2 in clus_indi]
# #         median_lons, median_lats = np.median(clu_lons, axis=0), np.median(clu_lats, axis=0)
# #         clu_lone, clu_late = [ll2[i][i3] for i3 in clus_indi], [ll4[i][i4] for i4 in clus_indi]
# #         median_lone, median_late = np.median(clu_lone, axis=0), np.median(clu_late, axis=0)
# #         ax3[ri,ci].scatter(median_lons, median_lats, marker='o',color=colorll[i][cid], s=5)#clu_lons,clu_lats,sizei[cid]
# #         ax3[ri,ci].scatter(median_lone, median_late, marker='o', color=colorll[i][cid], s=5)
# #         arrowi = FancyArrowPatch((median_lons, median_lats), (median_lone, median_late), arrowstyle='-|>', mutation_scale=5, linewidth=0, color=colorll[i][cid], lw=1, alpha=0.5)
# #         ax3[ri,ci].add_patch(arrowi)
# #         ax3[ri, ci].set_title(titlel[i], loc='left', fontsize=10)
# #     # combinedi = list(zip(sl[i],el[i]))
# #     # print(len(combinedi))
# #     # conts = Counter(combinedi)
# #     # rei = []
# #     # for ci1, counti in conts.items():
# #     #     peri = (counti/len(sl[i])) * 100
# #     #     rei.append(peri)
# #     # print(len(rei))
# #     # topi = conts.most_common(12)
# #     # print(topi)
# #     # for ii, cii in topi:
# #     #     print(ii[0][0],cii)
# #     #     ax3[ri,ci].scatter(ii[0][0], ii[0][1], marker='o',color=colorl[i], s=5)
# #     #     ax3[ri,ci].scatter(ii[1][0], ii[1][1], marker='o', color=colorl[i], s=5)
# #     #     arrowi = FancyArrowPatch((ii[0][0], ii[0][1]), (ii[1][0], ii[1][1]), arrowstyle='-|>', mutation_scale=5, linewidth=0, color=colorl[i], lw=1, alpha=0.5)
# #     #     ax3[ri,ci].add_patch(arrowi)
# #     #     ax3[ri,ci].set_title(titlel[i], loc='left', fontsize=10)
fig1.savefig(r'D:\pythonProject5\歙县\pic\rainsotm1_1h_50_0426_4decade_raintcenter_contourf.jpg',dpi=300)
# # fig2.savefig(r'D:\pythonProject5\歙县\pic\rainsotm2_1d_1_10_0425.jpg',dpi=300)
# # fig3.savefig(r'D:\pythonProject5\歙县\pic\rainsotm3_1d_1_10_0425.jpg',dpi=300)
plt.show()