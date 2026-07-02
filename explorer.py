# -*- coding：utf-8 -*-
import pandas as pd
import os
import numpy as np
from geopy.distance import geodesic
from itertools import product
import geopandas as gpd
import ast
import re
import matplotlib.pyplot as plt
import xarray as xr
import metpy.calc as calc
import scipy.constants as cons
import cartopy.crs as cc
import cartopy.feature as cf
from matplotlib.patches import Rectangle

# #threshold
# pre_dir = r'D:\pythonProject5\NJ_Storm\5_station'
# df235 = pd.read_csv(os.path.join(pre_dir,'58235.csv'),header=0,index_col=None)
# df235_1 = df235[pd.to_datetime(df235['datetime']).dt.month.isin([5,6,7,8,9])]#df235[df235['pre'] >= Rs]
# df237 = pd.read_csv(os.path.join(pre_dir,'58237.csv'),header=0,index_col=None)
# df237_1 = df237[pd.to_datetime(df237['datetime']).dt.month.isin([5,6,7,8,9])]#df237_1 = df237[df237['pre'] >= Rs]
# df238 = pd.read_csv(os.path.join(pre_dir,'58238.csv'),header=0,index_col=None)
# df238_1 = df238[pd.to_datetime(df238['datetime']).dt.month.isin([5,6,7,8,9])]#df238_1 = df238[df238['pre'] >= Rs]
# df339 = pd.read_csv(os.path.join(pre_dir,'58339.csv'),header=0,index_col=None)
# df339_1 = df339[pd.to_datetime(df339['datetime']).dt.month.isin([5,6,7,8,9])]#df339_1 = df339[df339['pre'] >= Rs]
# df340 = pd.read_csv(os.path.join(pre_dir,'58340.csv'),header=0,index_col=None)
# df340_1 = df340[pd.to_datetime(df340['datetime']).dt.month.isin([5,6,7,8,9])]#df340_1 = df340[df340['pre'] >= Rs]
# #确定雨季月份&Rt1,Rt2
# mean_235,var_235 = df235['pre'].mean(), df235['pre'].std()
# mean_237,var_237 = df237['pre'].mean(), df237['pre'].std()
# mean_238,var_238 = df238['pre'].mean(),df238['pre'].std()
# mean_339,var_339 = df339['pre'].mean(),df339['pre'].std()
# mean_340,var_340 = df340['pre'].mean(),df340['pre'].std()
# _235_Rt1, _235_Rt2 = mean_235 + 0.5 * var_235, mean_235 + var_235
# _237_Rt1, _237_Rt2 = mean_237 + 0.5 * var_237, mean_237 + var_237
# _238_Rt1, _238_Rt2 = mean_238 + 0.5 * var_238, mean_238 + var_238
# _339_Rt1, _339_Rt2 = mean_339 + 0.5 * var_339, mean_339 + var_339
# _340_Rt1, _340_Rt2 = mean_340 + 0.5 * var_340, mean_340 + var_340
# print(_235_Rt1,_237_Rt1,_238_Rt1,_339_Rt1,_340_Rt1)
# print(_235_Rt2,_237_Rt2,_238_Rt2,_339_Rt2,_340_Rt2)

#Rs
# percent_235 = len(df235_1[df235_1['pre'] < 50]['pre'].values) / len(df235_1['pre'].values)*100
# percent_237 = len(df237_1[df237_1['pre'] < 50]['pre'].values) / len(df237_1['pre'].values)*100
# percent_238 = len(df238_1[df238_1['pre'] < 50]['pre'].values) / len(df238_1['pre'].values)*100
# percent_339 = len(df339_1[df339_1['pre'] < 50]['pre'].values) / len(df339_1['pre'].values)*100
# percent_340 = len(df340_1[df340_1['pre'] < 50]['pre'].values) / len(df340_1['pre'].values)*100
#print(percent_235,percent_237,percent_238,percent_339,percent_340)


# lat1 = [10, 15, 16]
# lon1 = [10, 12, 5]
# lat2 = [12, 15]
# lon2 = [20, 17]
# # for coord1 in zip(lat1, lon1):
# #     for coord2 in zip(lat2, lon2):
# for coord1,coord2 in product(zip(lat1,lon1),zip(lat2,lon2)):
#         distance = geodesic(coord1, coord2).kilometers
#         print(distance)

# df237_2 = df235[df235['pre'] >= 30]
# df237_2['datetime'] = pd.to_datetime(df237_2['datetime'])
# # 计算相邻日期的差值（单位为天）
# df237_2['date_diff'] = df237_2['datetime'].diff().dt.days
# df237_3 = df237_2[df237_2['date_diff'] == 1]
# df237_3['date_diff'] = df237_3['datetime'].diff().dt.days
# df237_4 = df237_3[df237_3['date_diff'] == 1]
# #用来标识连续日期的分组
# # df235_2['consecutive'] = (df235_2['date_diff'] == 1).astype(int).cumsum()
# #
# # # 统计每个连续段的大小（天数）
# # df235_2['group_size'] = df235_2.groupby('consecutive')['consecutive'].transform('size')
# #
# # # 筛选出连续三天或以上的记录
# # consecutive_days = df235_2[df235_2['group_size'] >= 3]
# print(df237_4)

# df = pd.read_csv(r'D:\pythonProject5\NJ_Storm\pre25_15_5-8mnth.csv',index_col=0,header=0)
# df1 = pd.DataFrame()
# #print(df['pre_mean'].values[0])
# for ind_, i in enumerate(df['pre_mean'].values):
#     i1 = re.findall(r"array\(\[([^\]]+)\]\)",i)
#     i2 = [list(map(float, i3.split(','))) for i3 in i1]
#     mea_ = np.mean([i3[0] for i3 in i2])
#
#     if mea_ >= 50:
#         print([i3[0] for i3 in i2])
#         row = df.iloc[ind_]
#         df1 = pd.concat([df1, row.to_frame().T])
# df1.to_csv(r'D:\pythonProject5\NJ_Storm\pre_15_meanover50_5-8mnth.csv')

# 创建一个示例 DataFrame
# data = {'A': [1, 2, 3],
#         'B': [4, 5, 6],
#         'C': [7, 8, 9]}
# df = pd.DataFrame(data)
#
# # 打印原 DataFrame
# print("原 DataFrame:")
# print(df)
#
# # 对特定位置进行加减操作
# # 比如将第一行第二列（B列）加5
# df.at[0, 'B'] += 5
#
# # 或者将第二行第三列（C列）减去2
# df.at[1, 'C'] -= 2
#
# # 打印修改后的 DataFrame
# print("\n修改后的 DataFrame:")
# print(df)

# 读取 SHP 文件
# gdf = gpd.read_file(r"D:\pythonProject5\歙县\歙县工程\歙县工程\研究区1.shp")
#
# # 将所有多边形合并成一个
# merged_geometry = gdf.geometry.unary_union
#
# # 创建新的 GeoDataFrame 并保存
# merged_gdf = gpd.GeoDataFrame(geometry=[merged_geometry], crs=gdf.crs)
# merged_gdf.to_file(r"D:\pythonProject5\歙县\歙县工程\歙县工程\merged_shapefile.shp")
# p = [1000,500,200]
# pi = np.log(p)
# print(np.diff(pi))



# 示例数据
# li1 = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]
# li2 = [[5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18, 19]]
#
# # 设置图形
# #plt.figure(figsize=(10, 6))
# fig5, ax5 = plt.subplots(figsize=(7.5,5))
# # 设置x轴位置和宽度
# positions = [1, 2, 3]  # 三类的位置
# width = 0.25  # 箱子的宽度
#
# # 绘制li1的箱线图
# box1 = ax5.boxplot(li1, positions=[p - width/2 for p in positions],
#                    widths=width, patch_artist=True,
#                    boxprops=dict(facecolor='lightblue'),
#                    showfliers=True,label='Kzhishu')
#
# # 绘制li2的箱线图
# box2 = ax5.boxplot(li2, positions=[p + width/2 for p in positions],
#                    widths=width, patch_artist=True,
#                    boxprops=dict(facecolor='lightgreen'),
#                    showfliers=True,label='Kzhishu')
#
# # 设置x轴标签和标题
# plt.xticks(positions, ['类别1', '类别2', '类别3'])
# plt.title('两组数据的箱线图比较')
#
# # 添加图例
# #plt.legend([box1["boxes"][0], box2["boxes"][0]], ['li1', 'li2'])
# handles, labels = ax5.get_legend_handles_labels()
# fig5.legend(handles,labels,loc='right', ncol=1, bbox_to_anchor=(0.98, 0.87),framealpha=0.3)
# # 显示图形
# plt.grid(True, linestyle='--', alpha=0.7)
# plt.tight_layout()
# plt.show()
# for i2 in range(4):
#     ri, ci = i2 // 2, i2 % 2
#     print(ri,ci)

# 创建示例DataFrame
# df = pd.DataFrame({
#     'A': [60, 40, 80],
#     'B': [30, 70, 90],
#     'C': ['x', 'y', 'z'],  # 非数值列会被自动忽略
#     'D': [55, 45, 75]
# })
#
# # 对每一行进行判断
# for idx, row in df.iterrows():
#     result = (pd.DataFrame(row).select_dtypes(include='number') > 50).mean() > 0.5
#     print(f"行 {idx}: {'满足' if result else '不满足'}")
# #方法2：读取全部内容
# with open(r'D:\pythonProject5\大气等130因子指数\1_M_Atm_Nc.dat', 'r') as file:
#     content = file.read()
#     print(content)
# df_with_header = pd.read_csv(r'D:\pythonProject5\大气等130因子指数\1_M_Atm_Nc.dat', sep=',',index_col=0, parse_dates=True)
# print(df_with_header)


# df = pd.DataFrame({
#     'A': [1, 2, 3],
#     'B': [10, 20, 30],
#     'C': [100, 200, 300]
# }, index=['x', 'y', 'z'])
#
# tr = ['x', 'z']
# result = df.loc[tr, :].sum()
# print(result)


# df = pd.read_csv(r'D:\pythonProject5\歙县\work_file\梅雨季暴雨递减\梅雨季小时暴雨频次.csv',index_col=0)
# df['mean'] = df.mean(axis=1)
# df_percent = df.div(df.sum(axis=0), axis=1)
# print(df_percent)
# def df_minus(df, plus_param):
#     df_5 = df.iloc[-5:].mean()*plus_param
#     df_10 = df.iloc[-10:].mean()*plus_param
#     df_90 = df.iloc[10:20].mean()*plus_param
#     df_95 = df.iloc[15:20].mean()*plus_param
#     df_mean = df.mean()*plus_param
#     df_mean['临溪'] = df['临溪'].iloc[7:].mean()*plus_param
#
#
#     df_5minus1 = df_5 - df_90
#     df_5minus2 = df_5 - df_mean
#     df_10minus1 = df_10 - df_90
#     df_10minus2 = df_10 - df_mean
#     df_90minus1 = df_90 - df_mean
#     df_5minus3 = df_5 - df_95
#     print(df_5minus2)
#     df_minus = pd.DataFrame({
#                              '近十年 - 多年平均': df_10minus2,
#                              '90年代 - 多年平均': df_90minus1,
#                              '近十年 - 90年代': df_10minus1,
#                             '近五年 - 多年平均': df_5minus2,
#                             '近五年 - 90年代': df_5minus1,
#                             '近五年 - 95-99年':df_5minus3
#     })
#
#     df_5minus1_relative = (df_5 - df_90) / df_90
#     df_5minus2_relative = (df_5 - df_mean) / df_mean
#     df_10minus1_relative = (df_10 - df_90) / df_90
#     df_10minus2_relative = (df_10 - df_mean) / df_mean
#     df_90minus1_relative = (df_90 - df_mean) / df_mean
#     df_5minus3_relative = (df_5 - df_95) / df_95
#     df_relative_percent = pd.DataFrame({
#                              '近十年 - 多年平均': df_10minus2_relative,
#                              '90年代 - 多年平均': df_90minus1_relative,
#                              '近十年 - 90年代': df_10minus1_relative,
#                             '近五年 - 多年平均': df_5minus2_relative,
#                             '近五年 - 90年代': df_5minus1_relative,
#                             '近五年 - 95-99年':df_5minus3_relative
#     })
#     df_relative_percent.to_csv(r'D:\pythonProject5\歙县\work_file\梅雨季暴雨递减\梅雨季小时暴雨频次相减相对百分位0618.csv')
#     df_minus.to_csv(r'D:\pythonProject5\歙县\work_file\梅雨季暴雨递减\梅雨季小时暴雨频次相减0618.csv')
#
# df_minus(df,1)

# shp_ = gpd.read_file(r'D:\25_研究生文件\研究区边界gis图(2)\研究区边界gis图\研究区边界.shp')
# print(shp_.crs)

# ds_sst = xr.open_dataset(r'D:\pythonProject5\sst.mnmean.nc')
# print(ds_sst)


#NCEP环流
# hgt_ds = xr.open_dataset(open(r'D:\pythonProject5\歙县\hgt.2024.nc','rb'))
# uwnd_ds = xr.open_dataset(open(r'D:\pythonProject5\歙县\uwnd.2024.nc','rb'))
# vwnd_ds = xr.open_dataset(open(r'D:\pythonProject5\歙县\vwnd.2024.nc','rb'))
# shum_ds = xr.open_dataset(open(r'D:\pythonProject5\歙县\shum.2024.nc','rb'))
#
# hgt_da1 = hgt_ds['hgt'].sel(lat=slice(60,0), lon=slice(80, 160), level=850, time=f'{2024}-{8}-{21}')
# u_da1 = uwnd_ds['uwnd'].sel(lat=slice(60,0), lon=slice(80, 160), level=850, time=f'{2024}-{8}-{21}')
# v_da1 = vwnd_ds['vwnd'].sel(lat=slice(60,0), lon=slice(80, 160), level=850, time=f'{2024}-{8}-{21}')
# q_da2 = shum_ds['shum'].sel(lat=slice(60,0), lon=slice(80, 160), time=f'{2024}-{8}-{21}')
# u_da2 = uwnd_ds['uwnd'].sel(lat=slice(60,0), lon=slice(80, 160), time=f'{2024}-{8}-{21}')
# v_da2 = vwnd_ds['vwnd'].sel(lat=slice(60,0), lon=slice(80, 160), time=f'{2024}-{8}-{21}')
# # delta_h, delta_u, delta_v = hgt_da1.values -
# lon1, lat1 = np.meshgrid(u_da2.lon, u_da2.lat)
# dx, dy = calc.lat_lon_grid_deltas(lon1, lat1)
# div_2, qu2, qv2 = np.zeros((q_da2.level.shape[0], 25, 33)), np.zeros((q_da2.level.shape[0], 25, 33)), np.zeros((q_da2.level.shape[0], 25, 33))
# for ind3, pi in enumerate(q_da2.level.values):
#     qi, ui, vi = q_da2.sel(level=pi), u_da2.sel(level=pi), v_da2.sel(level=pi)
#     qu, qv = qi.values * ui.values / (cons.g * 10 ** (-2)), qi.values * vi.values / (cons.g * 10 ** (-2))
#     #qu1, qv1 = np.nanmean(qu, axis=0), np.nanmean(qv, axis=0)
#     qu2[ind3, :, :], qv2[ind3, :, :] = qu.reshape(25,33), qv.reshape(25,33)
#     div_2[ind3, :, :] = calc.divergence(u=qu.reshape(25, 33), v=qv.reshape(25, 33), dx=dx, dy=dy)
# total_div, total_qu, total_qv = np.trapezoid(div_2[::-1], q_da2.level[::-1], axis=0) * 10 ** 5, np.trapezoid(qu2[::-1], q_da2.level[::-1], axis=0) / 100, np.trapezoid(qv2[::-1], q_da2.level[::-1], axis=0) / 100
# #shp1_ = gpd.read_file(r'D:\FD\data_\China_shp\province_shp\province.shp')
# fig1, ax1 = plt.subplots(1,1,figsize=(14,10), subplot_kw={'projection': cc.PlateCarree()})
# fig2, ax2 = plt.subplots(1,1,figsize=(14,10), subplot_kw={'projection': cc.PlateCarree()})
# ax1.set_xticks(np.arange(80, 161, 20))
# ax1.set_xticklabels(['80°E', '100°E', '120°E', '140°E', '160°E'])
# ax1.set_yticks(np.arange(0, 61, 10))
# ax1.set_yticklabels(['EQ','10°N', '20°N', '30°N', '40°N', '50°N','60°N'])
# ax1.add_feature(cf.COASTLINE, edgecolor='k', alpha=0.5)
# ax1.add_feature(cf.BORDERS, edgecolor='k', alpha=0.5)
# lon2, lat2 = np.meshgrid(np.arange(80,161,2.5), np.arange(0,61,2.5))
# rect = Rectangle((117, 29), 2, 2, edgecolor='red', facecolor='none', zorder=2)  # 9900fa  alpha=0.5,
# #shp1_.plot(ax=ax1, edgecolor='grey',facecolor='none',alpha=0.5,zorder=2)
# ax1.add_patch(rect)
# qi = ax1.quiver(lon2, lat2, u_da1.values[:, :], v_da1.values[:, :], angles='uv', pivot='tail', zorder=2, scale=120)  #
# ax1.quiverkey(qi, 0.45 + 0.42 , 0.9, 8, label='8', labelpos='S', coordinates='figure', zorder=2)  # 0.45+0.44*i2
# ci1 = ax1.contourf(lon2, lat2, hgt_da1.values/10, levels=np.arange(130,161,3), zorder=1, cmap='GnBu',extend='both')  #
# cb_posi = fig1.add_axes([0.48 + 0.42 , 0.55-0.42, 0.01, 0.6])  # 0.47+0.44*i2
# cbi = plt.colorbar(ci1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
# cbi.ax.tick_params(labelsize=8)
#
# ax2.set_xticks(np.arange(80, 161, 20))
# ax2.set_xticklabels(['80°E', '100°E', '120°E', '140°E', '160°E'])
# ax2.set_yticks(np.arange(0, 61, 10))
# ax2.set_yticklabels(['EQ','10°N', '20°N', '30°N', '40°N', '50°N','60°N'])
# ax2.add_feature(cf.COASTLINE, edgecolor='grey', alpha=0.5)
# ax2.add_feature(cf.BORDERS, edgecolor='grey', alpha=0.5)
# rect2 = Rectangle((117, 29), 2, 2, edgecolor='red', facecolor='none', zorder=2)  # 9900fa
# #shp1_.plot(ax=ax2, edgecolor='grey',facecolor='none',alpha=0.5,zorder=2)
# ax2.add_patch(rect2)
# qi2 = ax2.quiver(lon2, lat2, total_qu[:, :], total_qv[:, :], angles='uv', pivot='tail', zorder=2, scale=50)  #
# ax2.quiverkey(qi2, 0.45 + 0.42, 0.9, 2, label='2', labelpos='S', coordinates='figure', zorder=2)  # 0.45+0.44*i2
# ci2 = ax2.contourf(lon2, lat2, total_div, levels=np.arange(-20, 21, 4), zorder=1, cmap='coolwarm', extend='both')  #
# cb_posi2 = fig2.add_axes([0.48 + 0.42, 0.55-0.42, 0.01, 0.6])  # 0.47+0.44*i2
# cbi2 = plt.colorbar(ci2, cax=cb_posi2, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
# cbi2.ax.tick_params(labelsize=8)
# fig1.savefig(r'D:\pythonProject5\20240821hgt0712.jpg', dpi=300)
# fig2.savefig(r'D:\pythonProject5\20240821watervapor0712.jpg', dpi=300)
# plt.show()

# ds_sst = xr.open_dataset(r'D:\pythonProject5\sst.mnmean.nc')
# print(ds_sst)

dir, dir1 = r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\200公里以内0809', r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\200公里以内'
file_l, file_l1 = os.listdir(dir), os.listdir(dir1)
if file_l != file_l1:
    print(len(file_l), len(file_l1))