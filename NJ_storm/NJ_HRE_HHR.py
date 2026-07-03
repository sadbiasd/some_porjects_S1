# -*- coding：utf-8 -*-
import xarray as xr
import numpy as np
import pandas as pd
import os
import geopandas as gpd
from shapely import Point,Polygon
import matplotlib.pyplot as plt
from pykrige.ok import OrdinaryKriging
from scipy.interpolate import Rbf
import cartopy.crs as cc
import cartopy.feature as cf
from matplotlib.patches import Rectangle
import scipy.constants as cons
import metpy.calc as calc
import matplotlib
matplotlib.use('TkAgg')

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['font.serif'] = ['Times New Roman']
#pre_ = pd.read_csv(r'D:\pythonProject5\NJ_Storm\5_station\merged_data.csv',header=0)
# pre_event = pd.read_excel(r'D:\pythonProject5\NJ_Storm\各地区暴雨过程\各地区暴雨过程\全市暴雨过程\2017年“6.10暴雨”.xlsx',header=0,index_col=0)
# pre_event = pd.read_excel(r'D:\pythonProject5\NJ_Storm\各地区暴雨过程\各地区暴雨过程\全市暴雨过程\2016年“7.7暴雨”.xlsx',header=0,index_col=0)
# sta_pre = pd.read_excel(r'D:\pythonProject5\NJ_Storm\4_sta_1980-2020_hourly_areal_mean.xlsx',header=0,index_col=0)
# sta_pre1 = pd.read_excel(r'D:\pythonProject5\NJ_Storm\4_sta_1980-2020_hourly.xlsx',header=0,index_col=0)
# sta_pre = sta_pre['2016-07-01 00:00:00':'2016-07-7 11:00:00']
# pe, t = pre_event['降雨量/mm'].values, sta_pre.index
# _237, _238, _339, _340 = sta_pre[58237].values, sta_pre[58238].values, sta_pre[58339].values, sta_pre[58340].values
# sta_prel, sta_l = [_237,_238,_339,_340], ['237','238','339','340']
# df_stapre = pd.DataFrame(np.zeros((156,3)),columns=['HHR','HHR_cnt','cnt'],index=pre_event.index)
# df_stas = pd.DataFrame(np.zeros((4,4)),columns=['237','238','339','340'],index=['降雨量','HRE降雨量','降雨频次','HRE频次'])
# for ind1, pei in enumerate(sta_prel):
#     ind_, cnt1 = [], 0
#     for i, ti in enumerate(t):
#         if i != 0 and i != len(t)-1:
#             if pei[i] >= 0.1:
#                 ind_.append(i)
#                 df_stapre.at[ti,'cnt'] += 1
#                 df_stas.loc['降雨频次',sta_l[ind1]] += 1
#                 df_stas.loc['降雨量',sta_l[ind1]] += pei[i]
#             elif pei[i] < 0.1:
#                 if pei[i-1] >= 0.1 and pei[i+1] >=0.1 and cnt1 == 0:
#                     ind_.append(i)
#                     cnt1 = 1
#                     df_stapre.at[ti, 'cnt'] += 1
#                     df_stas.at['降雨频次', sta_l[ind1]] += 1
#                     df_stas.at['降雨量', sta_l[ind1]] += pei[i]
#                 elif pei[i-1] >= 0.1 and pei[i+1] >=0.1 and cnt1 == 1:
#                     cnt1 = 0
#         elif i == 0:
#             if pei[i] >= 0.1:
#                 ind_.append(i)
#                 df_stapre.at[ti,'cnt'] += 1
#                 df_stas.loc['降雨频次', sta_l[ind1]] += 1
#                 df_stas.loc['降雨量', sta_l[ind1]] += pei[i]
#         elif i == len(t)-1:
#             if pei[i] >= 0.1:
#                 ind_.append(i)
#                 df_stapre.at[ti,'cnt'] += 1
#                 df_stas.loc['降雨频次', sta_l[ind1]] += 1
#                 df_stas.loc['降雨量', sta_l[ind1]] += pei[i]
#             elif pei[i-1] >= 0.1 and cnt1 == 0:
#                 ind_.append(i)
#                 df_stapre.at[ti, 'cnt'] += 1
#                 df_stas.loc['降雨频次', sta_l[ind1]] += 1
#                 df_stas.loc['降雨量', sta_l[ind1]] += pei[i]
#             elif pei[i-1] >= 0.1 and cnt1 == 1:
#                 cnt1 = 0
#
#     ind_1 = []
#     for i1 in ind_:
#         if pei[i1] >= 10:
#             ind_1.append(i1)
#             df_stapre.at[t[i1], 'HHR_cnt'] += 1
#             df_stas.at['HRE频次', sta_l[ind1]] += 1
#             df_stas.at['HRE降雨量', sta_l[ind1]] += pei[i1]
#             if ind1 == 0:
#                 df_stapre.at[t[i1], 'HHR'] += pei[i1] * 0.206107
#             elif ind1 == 1:
#                 df_stapre.at[t[i1], 'HHR'] += pei[i1] * 0.221638
#             elif ind1 == 2:
#                 df_stapre.at[t[i1], 'HHR'] += pei[i1] * 0.140436
#             elif ind1 == 3:
#                 df_stapre.at[t[i1], 'HHR'] += pei[i1] * 0.170724
# print(df_stas)
# fig5, ax5 = plt.subplots(2,2,figsize=(10,10))
# shp_ = gpd.read_file(r'D:\pythonProject5\NJ_Storm\NJ_shp\NJ.shp')
# lon, lat = [118.58,118.9,118.9,119.03], [32.07,31.93,31.33,31.65]
# loni, lati = np.meshgrid(lon,lat)
# lon1, lat1 = np.linspace(118,120,200), np.linspace(31,33,200)
# lon2, lat2 = np.meshgrid(lon1, lat1)
# points = [Point(x,y) for (x,y) in zip(lon2.ravel(), lat2.ravel())]
# mask = np.array([shp_.contains(pi).any() for pi in points])
# mask = mask.reshape(lon2.shape)
# for i in range(4):
#     ri, ci = i // 2, i % 2
#     # if ri != 1 or ci != 1:
#     ax5[ri,ci].set_xticks([118,118.5,119,119.5,120])
#     ax5[ri,ci].set_xticklabels(['118°E','118.5°E','119°E','119.5°E','120°E'],fontsize=12)
#     ax5[ri,ci].set_yticks([31,31.5,32,32.5,33])
#     ax5[ri,ci].set_yticklabels(['31°N','31.5°N','32°N','32.5°N','33°N'],fontsize=12)
#     shp_.plot(ax=ax5[ri,ci], edgecolor='black',facecolor='none',alpha=0.5,zorder=2)
#     if ri == 0 and ci == 0:
#         d1 = df_stas.iloc[2:3,]
#         print(d1.values)
#         rbf = Rbf(lon, lat, d1.values, function='linear')
#         z1 = rbf(lon2, lat2)  # 插值结果
#         print(lon2.shape,lat2.shape,z1.shape)
#         #lev1 = [20,25,30,35,40,45,50,55]
#         masked_z1 = np.where(mask, z1, np.nan)
#         z11 = masked_z1.reshape(z1.shape)
#         c1 = ax5[0,0].contourf(lon2, lat2, z11, cmap='Blues')
#         cb_pos1 = fig5.add_axes([0.46,0.56,0.01,0.27])
#         cb1 = plt.colorbar(c1,cax=cb_pos1,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
#         cb1.ax.tick_params(labelsize=10)
#         ax5[0,0].set_title('(a)',loc='left',fontsize=12)
#     elif ri == 0 and ci == 1:
#         d1 = df_stas.iloc[0:1, ]
#         rbf = Rbf(lon, lat, d1.values, function='linear')
#         z1 = rbf(lon2, lat2)  # 插值结果
#         print(lon2.shape, lat2.shape, z1.shape)
#         # lev1 = [20,25,30,35,40,45,50,55]
#         masked_z1 = np.where(mask, z1, np.nan)
#         z11 = masked_z1.reshape(z1.shape)
#         c1 = ax5[0, 1].contourf(lon2, lat2, z11, cmap='Blues')
#         cb_pos1 = fig5.add_axes([0.88, 0.56, 0.01, 0.27])
#         cb1 = plt.colorbar(c1, cax=cb_pos1, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cb1.ax.tick_params(labelsize=10)
#         ax5[0, 1].set_title('(b)', loc='left', fontsize=12)
#     elif ri == 1 and ci == 0:
#         d1 = df_stas.iloc[3:, ]
#         rbf = Rbf(lon, lat, d1.values, function='linear')
#         z1 = rbf(lon2, lat2)  # 插值结果
#         print(lon2.shape, lat2.shape, z1.shape)
#         # lev1 = [20,25,30,35,40,45,50,55]
#         masked_z1 = np.where(mask, z1, np.nan)
#         z11 = masked_z1.reshape(z1.shape)
#         c1 = ax5[1, 0].contourf(lon2, lat2, z11, cmap='Blues')
#         cb_pos1 = fig5.add_axes([0.46, 0.15, 0.01, 0.27])
#         cb1 = plt.colorbar(c1, cax=cb_pos1, orientation='vertical', extend='neither', pad=0.02, fraction=0.1,shrink=0.8)
#         cb1.ax.tick_params(labelsize=10)
#         ax5[1, 0].set_title('(c)', loc='left', fontsize=12)
#     elif ri == 1 and ci ==1:
#         d1 = df_stas.iloc[1:2, ]
#         rbf = Rbf(lon, lat, d1.values, function='linear')
#         z1 = rbf(lon2, lat2)  # 插值结果
#         print(lon2.shape, lat2.shape, z1.shape)
#         # lev1 = [20,25,30,35,40,45,50,55]
#         masked_z1 = np.where(mask, z1, np.nan)
#         z11 = masked_z1.reshape(z1.shape)
#         c1 = ax5[1, 1].contourf(lon2, lat2, z11, cmap='Blues')
#         cb_pos1 = fig5.add_axes([0.88, 0.15, 0.01, 0.27])
#         cb1 = plt.colorbar(c1, cax=cb_pos1, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cb1.ax.tick_params(labelsize=10)
#         ax5[1, 1].set_title('(d)', loc='left', fontsize=12)
# plt.savefig(r'D:\pythonProject5\NJ_Storm\2016stat1(换色).jpg',dpi=500)
# plt.show()

# #
# fig3, ax3 = plt.subplots(3,2,figsize=(8,12))
# shp_ = gpd.read_file(r'D:\pythonProject5\NJ_Storm\NJ_shp\NJ.shp')
# lon, lat = [118.58,118.9,118.9,119.03], [32.07,31.93,31.33,31.65]
# loni, lati = np.meshgrid(lon,lat)
# lon1, lat1 = np.linspace(118,120,200), np.linspace(31,33,200)
# lon2, lat2 = np.meshgrid(lon1, lat1)
# points = [Point(x,y) for (x,y) in zip(lon2.ravel(), lat2.ravel())]
# mask = np.array([shp_.contains(pi).any() for pi in points])
# mask = mask.reshape(lon2.shape)
# for i in range(6):
#     ri, ci = i // 2, i % 2
#     # if ri != 1 or ci != 1:
#     ax3[ri,ci].set_xticks([118,118.5,119,119.5,120])
#     ax3[ri,ci].set_xticklabels(['118°E','118.5°E','119°E','119.5°E','120°E'],fontsize=8)
#     ax3[ri,ci].set_yticks([31,31.5,32,32.5,33])
#     ax3[ri,ci].set_yticklabels(['31°N','31.5°N','32°N','32.5°N','33°N'],fontsize=8)
#     shp_.plot(ax=ax3[ri,ci], edgecolor='black',facecolor='none',alpha=0.5,zorder=2)
#     if ri == 0 and ci == 0:
#         #rbf = Rbf(lon, lat, df_stas.iloc[2,:].values, function='linear')  # 使用线性径向基函数
#         t1 = sta_pre1['2016-07-01 00:00:00':'2016-07-01 23:00:00']
#         t11 = t1.sum()
#         rbf = Rbf(lon, lat, t11, function='linear')
#         z1 = rbf(lon2, lat2)  # 插值结果
#         # ok1 = OrdinaryKriging(lon,lat,df_stas.iloc[2,:].values,variogram_model='linear',verbose=True,enable_plotting=False)
#         # z1, s1 = ok1.execute('grid',lon2, lat2)
#         print(lon2.shape,lat2.shape,z1.shape)
#         #lev1 = [20,25,30,35,40,45,50,55]
#         masked_z1 = np.where(mask, z1, np.nan)
#         z11 = masked_z1.reshape(z1.shape)
#         c1 = ax3[0,0].contourf(lon2, lat2, z11, cmap='Blues')
#         cb_pos1 = fig3.add_axes([0.46,0.66,0.01,0.2])
#         cb1 = plt.colorbar(c1,cax=cb_pos1,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
#         cb1.ax.tick_params(labelsize=8)
#         ax3[0,0].set_title('(a)1日',loc='left',fontsize=8)
#     elif ri == 0 and ci == 1:
#         t1 = sta_pre1['2016-07-02 00:00:00':'2016-07-02 23:00:00']
#         t11 = t1.sum()
#         rbf = Rbf(lon, lat, t11, function='linear')
#         z2 = rbf(lon2, lat2)
#         masked_z2 = np.where(mask, z2, np.nan)
#         z22 = masked_z2.reshape(z2.shape)
#         #lev2 = np.arange(0,480,6)
#         c2 = ax3[0, 1].contourf(lon2, lat2, z22, cmap='Blues')
#         cb_pos2 = fig3.add_axes([0.88, 0.66, 0.01, 0.2])
#         cb2 = plt.colorbar(c2, cax=cb_pos2, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cb2.ax.tick_params(labelsize=8)
#         ax3[0, 1].set_title('(b)2日', loc='left', fontsize=8)
#     elif ri == 1 and ci == 0:
#         t1 = sta_pre1['2016-07-03 00:00:00':'2016-07-03 23:00:00']
#         t11 = t1.sum()
#         rbf = Rbf(lon, lat, t11, function='linear')
#         z3 = rbf(lon2, lat2)
#         masked_z3 = np.where(mask, z3, np.nan)
#         z33 = masked_z3.reshape(z3.shape)
#         #lev3 = [0,3,6,9,12,15]
#         c3 = ax3[1, 0].contourf(lon2, lat2, z33, cmap='Blues')
#         cb_pos3 = fig3.add_axes([0.46, 0.39, 0.01, 0.2])
#         cb3 = plt.colorbar(c3, cax=cb_pos3, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cb3.ax.tick_params(labelsize=8)
#         ax3[1, 0].set_title('(c)3日', loc='left', fontsize=8)
#     elif ri == 1 and ci == 1:
#         t1 = sta_pre1['2016-07-04 00:00:00':'2016-07-04 23:00:00']
#         t11 = t1.sum()
#         rbf = Rbf(lon, lat, t11, function='linear')
#         z3 = rbf(lon2, lat2)
#         masked_z3 = np.where(mask, z3, np.nan)
#         z33 = masked_z3.reshape(z3.shape)
#         #lev3 = [0,3,6,9,12,15]
#         c3 = ax3[1, 1].contourf(lon2, lat2, z33, cmap='Blues')
#         cb_pos3 = fig3.add_axes([0.88, 0.39, 0.01, 0.2])
#         cb3 = plt.colorbar(c3, cax=cb_pos3, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cb3.ax.tick_params(labelsize=8)
#         ax3[1, 1].set_title('(d)4日', loc='left', fontsize=8)
#     elif ri == 2 and ci == 0:
#         t1 = sta_pre1['2016-07-05 00:00:00':'2016-07-05 23:00:00']
#         t11 = t1.sum()
#         rbf = Rbf(lon, lat, t11, function='linear')
#         z3 = rbf(lon2, lat2)
#         masked_z3 = np.where(mask, z3, np.nan)
#         z33 = masked_z3.reshape(z3.shape)
#         #lev3 = [0,3,6,9,12,15]
#         c3 = ax3[2, 0].contourf(lon2, lat2, z33, cmap='Blues')
#         cb_pos3 = fig3.add_axes([0.46, 0.12, 0.01, 0.20])
#         cb3 = plt.colorbar(c3, cax=cb_pos3, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cb3.ax.tick_params(labelsize=8)
#         ax3[2, 0].set_title('(e)5日', loc='left', fontsize=8)
#     elif ri == 2 and ci == 1:
#         t1 = sta_pre1['2016-07-07 00:00:00':'2016-07-07 11:00:00']
#         t11 = t1.sum()
#         rbf = Rbf(lon, lat, t11, function='linear')
#         z3 = rbf(lon2, lat2)
#         masked_z3 = np.where(mask, z3, np.nan)
#         z33 = masked_z3.reshape(z3.shape)
#         #lev3 = [0,3,6,9,12,15]
#         c3 = ax3[2, 1].contourf(lon2, lat2, z33, cmap='Blues')
#         cb_pos3 = fig3.add_axes([0.88, 0.12, 0.01, 0.20])
#         cb3 = plt.colorbar(c3, cax=cb_pos3, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cb3.ax.tick_params(labelsize=8)
#         ax3[2, 1].set_title('(f)7日', loc='left', fontsize=8)
#     # elif ri == 1 and ci == 1:
#     #     rbf = Rbf(lon, lat, df_stas.iloc[1, :].values, function='linear')  # 使用线性径向基函数
#     #     z4 = rbf(lon2, lat2)
#     #     masked_z4 = np.where(mask, z4, np.nan)
#     #     z44 = masked_z4.reshape(z4.shape)
#     #     #lev4 = np.arange(0,400,6)
#     #     c4 = ax3[1, 1].contourf(lon2, lat2, z44,cmap='binary')
#     #     cb_pos4 = fig3.add_axes([0.88, 0.15, 0.01, 0.27])
#     #     cb4 = plt.colorbar(c4, cax=cb_pos4, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#     #     cb4.ax.tick_params(labelsize=8)
#     #     ax3[1, 1].set_title('(d)', loc='left', fontsize=8)
#     #ax3[1,1].axis('off')
# plt.savefig(r'D:\pythonProject5\NJ_Storm\2016stat3(换色).jpg',dpi=500)
# plt.show()

# fig = plt.figure(figsize=(10,2.5))
# ax1 = fig.add_axes([0.12,0.15,0.8,0.8])
# ax2 = ax1.twinx()
# b1 = ax2.bar(t,df_stapre['cnt'].values,color='red',alpha=0.5,label = '降雨频次',width=0.01)
# b2 = ax2.bar(t,df_stapre['HHR_cnt'].values,color='steelblue',label='HRE频次',width=0.01)
# lin1, = ax1.plot(t,pe,color='red',label='降雨量',linewidth=0.6,alpha=0.5)
# lin2, = ax1.plot(t,df_stapre['HHR'].values,color='steelblue',label='HRE降雨量',linewidth=0.6)
# # ax1.set_xticks(np.arange(0,33,1))
# # xlabels = ['','10 00','','','','','','10 06','','','','','','10 12','','','','','','10 18','','','','','','11 00','','','','','','11 06','']
# # ax1.set_xticklabels(xlabels)
# # 设置 x 轴的日期格式，只显示 月-日 时
# ax1.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%d %H'))
# ax1.set_yticks(np.arange(0,16,3))
# ylabels = [0,3,6,9,12,15]
# ax1.set_yticklabels(ylabels)
# ax1.tick_params(axis='both', direction='in', labelsize=8)
# ax1.set_ylabel('降雨量/mm',fontsize=8)
# ax1.set_xlabel('时间/（日 时）',fontsize=8)
# # ax1.spines['left'].set_position('zero')
# # ax1.yaxis.set_ticks_position('left')
# #ax1.legend(fontsize=8,markerscale=0.6,frameon=True)
#
#
#
# ax2.set_yticks(np.arange(0,10,2))
# ax2.tick_params(axis='both', direction='in', labelsize=8)
# ax2.set_ylabel('频次',fontsize=8)
# #ax2.legend(fontsize=8,markerscale=0.6,frameon=True)
# fig.legend(handles=[lin1,lin2,b1,b2],labels=['降雨量','HRE降雨量','降雨频次','HRE频次'],fontsize=5,markerscale=0.5,ncol=2,bbox_to_anchor=(0.92, 0.95))
# plt.savefig(r'D:\pythonProject5\NJ_Storm\2016stat1.jpg',dpi=500)
# plt.show()


shpi = gpd.read_file(r'E:\FD\data_\China_shp\province_shp\province.shp')
fig1, ax1 = plt.subplots(4,2,figsize=(15,20),subplot_kw={'projection': cc.PlateCarree()})#, constrained_layout=True
# # 手动调整边距，为colorbar留出空间
# plt.subplots_adjust(right=0.95)  # 右边留出10%的空间
#fig2, ax2 = plt.subplots(4,2,figsize=(15,20),subplot_kw={'projection': cc.PlateCarree()})#3*3:12,7.5,  4*4:16,10
ax1[3,1].axis('off')#, ax2[2,2].axis('off')
plt.subplots_adjust(hspace=0.25)
n = 0
date_l = ['(a)1日', '(b)2日', '(c)3日','(d)4日', '(e)5日', '(f)6日','(g)7日','(h)17日','(i)18日','(j)19日','(k)20日']
for yi in range(2016,2017):
    for mi in range(7,8):
        for di in range(1,8):
            dszi = xr.open_dataset(os.path.join(r'E:\pythonProject5\NJ_Storm\data_','era5.hgt.%04d%02d%02d.nc'%(yi,mi,di)))
            dsui = xr.open_dataset(os.path.join(r'E:\pythonProject5\NJ_Storm\data_', 'era5.uwnd.%04d%02d%02d.nc'%(yi,mi,di)))
            dsvi = xr.open_dataset(os.path.join(r'E:\pythonProject5\NJ_Storm\data_', 'era5.vwnd.%04d%02d%02d.nc'%(yi,mi,di)))
            dsqi = xr.open_dataset(os.path.join(r'E:\pythonProject5\NJ_Storm\data_', 'era5.shum.%04d%02d%02d.nc'%(yi,mi,di)))

            zi = dszi['z'].sel(plev=85000,lat=slice(0,60),lon=slice(50,160))
            ui = dsui['u'].sel(plev=85000,lat=slice(0,60),lon=slice(50,160))
            vi = dsvi['v'].sel(plev=85000,lat=slice(0,60),lon=slice(50,160))
            q1 = dsqi['q'].sel(lat=slice(0,60),lon=slice(50,160))
            u1, v1 = dsui['u'].sel(lat=slice(0,60),lon=slice(50,160)), dsvi['v'].sel(lat=slice(0,60),lon=slice(50,160))
            lon, lat = np.meshgrid(zi.lon[::10], zi.lat[::10])
            lon1,lat1 = np.meshgrid(zi.lon,zi.lat)
            z_500, z_200 = dszi['z'].sel(plev=50000,lat=slice(0,60),lon=slice(50,160)), dszi['z'].sel(plev=20000,lat=slice(0,60),lon=slice(50,160))

            ri, ci = n // 2, n % 2
            ax1[ri,ci].set_xticks(np.arange(60, 161, 20))
            ax1[ri,ci].set_xticklabels(['60°E','80°E','100°E','120°E','140°E','160°E'],fontsize=18, fontfamily='Times New Roman')#fontproperties='Times New Roman'
            ax1[ri,ci].set_yticks(np.arange(0,61,10))
            ax1[ri,ci].set_yticklabels(['EQ','10°N','20°N','30°N','40°N','50°N','60°N'],fontsize=18, fontfamily='Times New Roman')#fontproperties='Times New Roman'
            ax1[ri,ci].add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
            ax1[ri,ci].add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
            shpi.plot(ax=ax1[ri,ci], edgecolor='grey',facecolor='none',alpha=0.5,zorder=2) #shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
            rect = Rectangle((114,30),7,4, edgecolor='#e50000',facecolor='none',linewidth=2,zorder=2)#9900fa  alpha=0.5,
            ax1[ri,ci].add_patch(rect)

            # ax2[ri, ci].set_xticks(np.arange(60, 161, 20))
            # ax2[ri, ci].set_xticklabels(['60°E', '80°E', '100°E', '120°E', '140°E', '160°E'],fontsize=18, fontfamily='Times New Roman')
            # ax2[ri, ci].set_yticks(np.arange(0, 61, 10))
            # ax2[ri, ci].set_yticklabels(['EQ', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N'],fontsize=18, fontfamily='Times New Roman')
            # ax2[ri, ci].add_feature(cf.COASTLINE, edgecolor='grey', alpha=0.5)
            # ax2[ri, ci].add_feature(cf.BORDERS, edgecolor='grey', alpha=0.5)
            # shpi.plot(ax=ax2[ri, ci], edgecolor='grey', facecolor='none', alpha=0.5, zorder=2)  # shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
            # rect = Rectangle((114, 30), 7, 4, edgecolor='#e50000', facecolor='none', linewidth=2, zorder=2)  # 9900fa  alpha=0.5,
            # ax2[ri, ci].add_patch(rect)

            # #color = ['#069af3', '#02ccfe','#04d9ff', '#6dedfd', '#c6fcff', '#ffd8b1','#ffb16d', '#fb7d07','#f97306', '#ff5b00']# '#ffffff',
            color = ["#2856ff", "#3c86ff", '#55afff', '#75d3ff','#bbf9ff', '#ffffff', '#fff0bb',  '#ffac76', '#FF9B6C', '#ff7855', '#ff3f3f']  # 12  "#2856ff", '#99eaff',  , '#ffd699','#ff3f3f'
            lev = np.arange(130, 161, 3)#[130,133, 136,139,142,145, 148,151, 154,157,160]#np.arange(130, 161, 3)
            qi = ax1[ri,ci].quiver(lon,lat,ui[:,::10,::10].values.reshape(25,45),vi[:,::10,::10].values.reshape(25,45),angles='uv',pivot='tail',zorder=2,scale=200)#
            qki = ax1[ri,ci].quiverkey(qi,0.9,1.1,10,label='10',labelpos='S',coordinates='axes',zorder=2,fontproperties={'size':20})
            c1 = ax1[ri,ci].contourf(lon1,lat1,zi.values.reshape(241,441)/(10*cons.g),levels=lev, zorder=1,colors=color,extend='both')
            c2 = ax1[ri,ci].contour(lon1,lat1,z_500.values.reshape(241,441)/(10*cons.g), levels=[588],zorder=2,colors='#FFFF00')
            #c3 = ax1[ri,ci].contour(lon1, lat1, z_200.values.reshape(241,441) / (10*cons.g), levels=[1252], zorder=2, colors='#FF00FF')
            plt.clabel(c2,inline=True,fontsize=10)#,plt.clabel(c3,inline=True,fontsize=10)
            # cb_posi = fig1.add_axes([0.47+0.44*ci, 0.57-0.42*ri, 0.01, 0.27])
            # cbi = plt.colorbar(c1,cax=cb_posi,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
            # ticks1 = cbi.get_ticks()
            # cbi.set_ticklabels([f'{tick:.0f}' for tick in ticks1],fontsize=8)
            ax1[ri,ci].set_title(date_l[n], loc='left', fontsize=20)

            # dx, dy = calc.lat_lon_grid_deltas(lon1, lat1)
            # div_q = np.zeros((q1.plev.shape[0], 241, 441))
            # qu, qv = np.zeros((q1.plev.shape[0], 241, 441)), np.zeros((q1.plev.shape[0], 241, 441))
            # for ind_, i in enumerate(q1.plev.values):
            #     u4, v4, q4 = u1.sel(plev=i), v1.sel(plev=i), q1.sel(plev=i)
            #     q_u, q_v = u4.values * q4.values / (cons.g * 10 ** (-2)), v4.values * q4.values / (cons.g * 10 ** (-2))  # 单位是 kg/m*hPa*s
            #     q_u1, q_v1 = q_u.reshape(241,441), q_v.reshape(241,441)
            #     qu[ind_, :, :], qv[ind_, :, :] = q_u, q_v
            #     div_q[ind_, :, :] = calc.divergence(u=q_u1, v=q_v1, dx=dx, dy=dy)
            #     # 计算整层
            # total_div_qi = np.trapz(div_q[::-1], q1.plev[::-1]/100, axis=0) * 10 ** 5  # 单位为10-5kg/(m**2*s)
            # print(np.nanmean(total_div_qi),np.min(total_div_qi))
            # total_ui = np.trapz(qu[::-1], q1.plev[::-1]/100, axis=0) / 100#单位为kg/m*s
            # total_vi = np.trapz(qv[::-1], q1.plev[::-1]/100, axis=0) / 100
            # color1 = ['#4169E1','#6495ed','#1E90FF','#87CEFA','#FFFFE0','#EEE8AA','#F0E68C','#FFD700']#, #069af3', '#6dedfd', '#c6fcff', ,'#04d9ff'   '#f97306', #ffd8b1', '#ffb16d', '#ff5b00'
            # lev = np.arange(-50,51,10)#[-20,-15,-10,-5,0,5,10,15,20]
            # qi2 = ax2[ri,ci].quiver(lon,lat,total_ui[::10,::10],total_vi[::10,::10],angles='uv',pivot='tail',zorder=2,scale=100)#
            # ax2[ri,ci].quiverkey(qi2,0.9,1.1,5,label='5',labelpos='S',coordinates='axes',zorder=2,fontproperties={'size':20})#2*2:0.45+0.44*ci,0.91-0.42*ri, 3*3:0.32+0.27*ci,0.91-0.28*ri
            # c4 = ax2[ri,ci].contourf(lon1,lat1,total_div_qi,levels=lev, zorder=1,cmap='coolwarm', extend='both')#colors=color1
            # ax2[ri, ci].set_title(date_l[n], loc='left', fontsize=20)
            n += 1
#plt.tight_layout()
#cb_posi = fig1.add_axes([0.97,0.15,0.01,0.68])
cbi = fig1.colorbar(c1,ax=ax1.ravel().tolist(),orientation='vertical',extend='neither',pad=0.05,fraction=0.025,shrink=0.8, aspect=50)
# ticks1 = cbi.get_ticks()
# print(ticks1)
cbi.set_ticklabels([f'{tick:.0f}' for tick in lev],fontsize=18)

plt.savefig(r'E:\pythonProject5\NJ_Storm\2016wind（换色）1118_2.jpg',dpi=300)
plt.show()



