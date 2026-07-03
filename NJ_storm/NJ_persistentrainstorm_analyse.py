# -*- coding：utf-8 -*-
import pandas as pd
import numpy as np
import os
import re
import xarray as xr
import matplotlib.pyplot as plt
import metpy.calc as calc
from metpy.units import units
import metpy.constants as cons
import geopandas as gpd
import cartopy.feature as cf
import cartopy.crs as cc
from matplotlib.patches import Rectangle
from shapely.geometry import Point
from matplotlib.ticker import FuncFormatter
from scipy.stats import pearsonr as pea
import matplotlib
from scipy.interpolate import Rbf
matplotlib.use('TkAgg')

# rainstorm_dir = r'D:\pythonProject5\NJ_Storm\NJ_rainstorm'
# df1 = pd.read_csv(os.path.join(rainstorm_dir,'单站暴雨.csv'),index_col=0)
# df2 = pd.read_csv(os.path.join(rainstorm_dir,'2站暴雨(merge).csv'),index_col=0)
# df3 = pd.read_csv(os.path.join(rainstorm_dir,'3站暴雨(merge).csv'),index_col=0)
# df4 = pd.read_csv(os.path.join(rainstorm_dir,'4站暴雨(merge).csv'),index_col=0)
# df5 = pd.read_csv(os.path.join(rainstorm_dir,'5站暴雨.csv'),index_col=0)
# event_df = pd.read_csv(r'D:\pythonProject5\NJ_Storm\pre_25_meanover50_5-8mnth.csv',index_col=0)
#date1, date2, date3, date4, date5 = df1.index.values, df2.index.values, df3.index.values, df4.index.values, df5.index.values
#print(date2)
#date12, date22, date32, date42, date52 = re.findall("array\(\[([^\]]+)\]\)",date1),re.findall("array\(\[([^\]]+)\]\)",date2),re.findall("array\(\[([^\]]+)\]\)",date3),re.findall("array\(\[([^\]]+)\]\)",date4),re.findall("array\(\[([^\]]+)\]\)",date5)
#print(date12)
#date13, date23, date33, date43, date53 = [list]
# rain_date, rain_df = [], []
# rain_date.append(date1), rain_date.append(date2), rain_date.append(date3), rain_date.append(date4), rain_date.append(date5)
# rain_df.append(df1), rain_df.append(df2), rain_df.append(df3), rain_df.append(df4), rain_df.append(df5)
# date_match with sta_rainstorm
# df_ = pd.DataFrame()
# for ind1, r_i in event_df.iterrows():
#     end_date, sta_ = r_i['end_day'], re.findall(r"array\(\[([^\]]+)\]\)",r_i['sta'])
#     sta = [list(map(int,i1.split(','))) for i1 in sta_]
#     timerange_ = pd.date_range(end=end_date,periods=len(sta),freq='D')
#     for ind2, stai in enumerate(sta):
#         event_dic = {}
#         timei = timerange_[ind2].strftime('%Y-%m-%d')
#         matchi = [ind3 for ind3, datei in enumerate(rain_date) if timei in datei]
#         if matchi:
#             #print(rain_df[matchi[0]].columns)
#             event_dic['date'] = timei
#             event_dic['sta'] = [stai]
#             event_dic['match_stanum'] = matchi[0] + 1
#             target_r = rain_df[matchi[0]].loc[rain_df[matchi[0]].index == timei]
#             match_stai = target_r.columns[target_r.iloc[0] > 50].tolist()
#             match_sta1 = list(map(int,match_stai)) #[int(i3.split(',')) for i3 in match_stai]#
#             print(match_stai,match_sta1)
#             event_dic['match_sta'] = [match_sta1]
#         else:
#             event_dic['date'] = timei
#             event_dic['sta'] = [stai]
#             event_dic['match_stanum'] = None
#             event_dic['match_sta'] = None
#         event_df = pd.DataFrame(event_dic)
#         df_ = pd.concat([df_,event_df])
# df_.to_csv(r'D:\pythonProject5\NJ_Storm\contrast11.csv',index=False)

#composite analysis
plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['font.sans-serif'] = ['Times New Roman']
# event_df = pd.read_csv(r'D:\pythonProject5\NJ_Storm\pre_25_meanover50_5-8mnth.csv',index_col=0)
# gph_dir = '/data1/data/ERA5-daily/pressure_levels/hgt/'
# plevel = [85000, 70000, 50000, 20000, 10000]
# np2 = np.zeros((17, 5, 721, 1440))
# for ind1, r_i in event_df.iterrows():
#     end_date, sta_ = r_i['end_day'], re.findall(r"array\(\[([^\]]+)\]\)",r_i['sta'])
#     sta = [list(map(int,i1.split(','))) for i1 in sta_]
#     timerange_ = pd.date_range(end=end_date,periods=len(sta),freq='D')
#     np1 = np.zeros((len(timerange_), 5, 721, 1440))
#     yri = np.unique(timerange_.year)
#     gph_dir1 = os.path.join(gph_dir,str(yri))
#     for ind2, di in enumerate(timerange_):
#         mni , di2 = di.month, di.day
#         dsi = xr.open_dataset(os.path.join(gph_dir1,''))
#         dsi1 = dsi['z'].sel(plev = [plevel])
#         np1[ind2,:,:,:] = dsi1.values
#     np2[ind1,:,:,:] = np.mean(np1,axis=0)
# np3 = np.mean(np2,axis=0)
# df = pd.read_csv(r'D:\pythonProject5\NJ_Storm\pre_25_meanover50_5-8mnth.csv',index_col=0,header=0)
# pre_da1 = [0,0,0,0,0]
# pre_df = pd.read_csv(r'D:\pythonProject5\NJ_Storm\5_station\merged_data.csv',index_col=0,header=0)
# pre_df.index = pd.to_datetime(pre_df.index)
# for indi, ri in df.iterrows():
#     ti = pd.date_range(end=pd.to_datetime(ri['end_day']), freq='1D', periods=int(indi))
#     for tii in ti:
#         dai = pre_df.loc[tii,:]
#         pre_da1 += dai.values
# dsu = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_uwnd5_plumevent_fullayer.nc')
# dsv = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_vwnd5_plumevent_fullayer.nc')
# dsz = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_z2_eventinplum.nc')
# dsq = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_shum5_plumevent_fullayer.nc')
# dso = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_omega5_plumevent_fullayer.nc')
# dsd = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_divergence5_plumevent_fullayer.nc')
# # lat_range, lon_range = slice(0,60), slice(50,160)
# # fig1, ax1 = plt.subplots(1,2,figsize=(12,7.5), subplot_kw={'projection': cc.PlateCarree()})
# # fig1.subplots_adjust(wspace=0.3)
# # plevs, plev1 = [85000, 50000], ['(a)850hPa', '(b)500hPa']
# # z_500, z_200 = dsz['z'].sel(lat=lat_range, lon=lon_range,plev=50000).values, dsz['z'].sel(lat=lat_range, lon=lon_range,plev=20000).values
# # for ind1, pli in enumerate(plevs):
# #     z1, u1, v1 = dsz['z'].sel(lat=lat_range, lon=lon_range,plev=pli), dsu['u'].sel(lat=lat_range, lon=lon_range,plev=pli), dsv['v'].sel(lat=lat_range, lon=lon_range,plev=pli)
# #     lon,lat = np.meshgrid(z1.lon[::10], z1.lat[::10])
# #     lon1,lat1 = np.meshgrid(z1.lon,z1.lat)
# #     shp1_ = r'D:\FD\China_shp\province_shp\province.shp'
# #     shp1  = gpd.read_file(shp1_)
# #     ax1[ind1].set_xticks(np.arange(60, 161, 20))
# #     ax1[ind1].set_xticklabels(['60°E','80°E','100°E','120°E','140°E','160°E'])
# #     ax1[ind1].set_yticks(np.arange(0,61,10))
# #     ax1[ind1].set_yticklabels(['EQ','10°N','20°N','30°N','40°N','50°N','60°N'])
# #     ax1[ind1].add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
# #     ax1[ind1].add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
# #     shp1.plot(ax=ax1[ind1], edgecolor='grey',facecolor='none',alpha=0.5,zorder=2) #shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
# #     rect = Rectangle((114,30),7,4, edgecolor='#e50000',facecolor='none',alpha=0.5,zorder=2)#9900fa
# #     ax1[ind1].add_patch(rect)
# #     if pli == 85000:#补充5880
# #         color = ['#069af3','#04d9ff','#6dedfd','#c6fcff','#ffffff','#ffd8b1','#ffb16d','#f97306','#ff5b00']
# #         lev = np.arange(138, 157, 2)
# #         qi = ax1[ind1].quiver(lon,lat,u1[::10,::10],v1[::10,::10],angles='uv',pivot='tail',zorder=2,scale=180)#
# #         ax1[ind1].quiverkey(qi,0.45,0.69,8,label='8',labelpos='S',coordinates='figure',zorder=2)
# #         ci = ax1[ind1].contourf(lon1,lat1,z1/10,levels=lev, zorder=1,colors=color)
# #         # c2 = ax1[i2,i1].contour(lon1,lat1,z_500/10, levels=[588],zorder=2,colors='#FFFF00')
# #         # c3 = ax1[i2,i1].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF')
# #         # plt.clabel(c2,inline=True,fontsize=10),plt.clabel(c3,inline=True,fontsize=10)
# #         cb_posi = fig1.add_axes([0.47, 0.35, 0.01, 0.3])
# #         cbi = plt.colorbar(ci,cax=cb_posi,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
# #         ax1[ind1].set_title(plev1[ind1], loc='left', fontsize=10)
# #     elif pli == 50000:#补充5880
# #         color = ['#247afd','#069af3', '#04d9ff', '#6dedfd', '#c6fcff', '#ffffff', '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00','#fe4b03']
# #         lev = np.arange(559, 593, 3)
# #         qi = ax1[ind1].quiver(lon,lat,u1[::10,::10],v1[::10,::10],angles='uv',pivot='tail',zorder=2,scale=200)#,scale=50
# #         ax1[ind1].quiverkey(qi,0.89,0.69,10,label='10',labelpos='S',coordinates='figure',zorder=2)
# #         ci = ax1[ind1].contourf(lon1,lat1,z1/10,levels=lev, zorder=1,colors=color)
# #         c2 = ax1[ind1].contour(lon1, lat1, z_500 / 10, levels=[588], zorder=2,colors='#FFFF00')
# #         #c3 = ax1[i2,i1].contour(lon1, lat1, z_500 / 10, levels=[592], zorder=2,colors='#FFFF00')
# #         c4 = ax1[ind1].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF')
# #         plt.clabel(c2, inline=True, fontsize=10),plt.clabel(c4,inline=True,fontsize=10)
# #         cb_posi = fig1.add_axes([0.91, 0.35, 0.01, 0.3])
# #         cbi = plt.colorbar(ci, cax=cb_posi, orientation='vertical', extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
# #         ax1[ind1].set_title(plev1[ind1], loc='left', fontsize=10)
#
# dsz1 = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_z5_eventyrwithouteventdays.nc')
# dsu1 = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_uwnd5_eventyrwithouteventdays_fullayer.nc')
# dsv1 = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_vwnd5_eventyrwithouteventdays_fullayer.nc')
# dsq1 = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_shum5_eventyrwithouteventdays_fullayer.nc')
# dso1 = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_omega5_eventyrwithouteventdays_fullayer.nc')
# dsd1 = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_divergence5_plumeventyrwithoutevent_fullayer.nc')
#
#
# lat_range, lon_range, plev_range = slice(10,50), slice(70,150), slice(100000,30000)#[100000, 92500, 85000, 70000, 60000, 50000]
# plevel1, dsz_l, dsu_l, dsv_l, dsq_l = [85000, 50000], [dsz,dsz1], [dsu,dsu1], [dsv,dsv1], [dsq, dsq1]#20000
# tile_l = ['(a) ','(b)', '(c)', '(d)','(e)']#['(a) 850hPa ','(b) 500hPa', '(c) 850hPa', '(d) 500hPa', '(e) 850hPa difference field', '(f) 500hPa difference field']#'(b) 850hPa','(d) 500hPa']
# fig1,ax1 = plt.subplots(figsize=(20,12),subplot_kw={'projection': cc.PlateCarree()})#16,9  20,16  2,2,
# # bbox3 = ax1[1,1].get_position()
# # fig1.delaxes(ax1[1,1])
# # [left, bottom, width, height] = bbox3.bounds
# # print(bbox3)
# ax1.axis('off')
# # ax13 = fig1.add_axes([0.48,0.14,0.5,0.28], projection=cc.PlateCarree())
# # fig1.subplots_adjust(wspace=0.3, hspace=0.25)
# # n = 0
# # #for i2, pli in enumerate(plevel1):
# # shp1_ = r'D:\FD\data_\China_shp\province_shp\province.shp'
# # shp1  = gpd.read_file(shp1_)
# for i2 in range(5):
#     ri, ci = i2 // 2, i2 % 2
#     #ax1 = fig1.add_axes([0.1+0.4*ci,0.5-0.4*ri,0.5,0.3], projection=cc.PlateCarree())
#     # z1, u1, v1 = dsz['z'].sel(lat=lat_range, lon=lon_range), dsu['u'].sel(lat=lat_range, lon=lon_range), dsv['v'].sel(lat=lat_range, lon=lon_range)
#     # z2, u2, v2 = dsz1['z'].sel(lat=lat_range, lon=lon_range), dsu1['u'].sel(lat=lat_range, lon=lon_range), dsv1['v'].sel(lat=lat_range, lon=lon_range)
#     # lon,lat = np.meshgrid(z1.lon[::10], z1.lat[::10])
#     # lon1, lat1 = np.meshgrid(z1.lon, z1.lat)
#     q1, u1, v1 = dsq['q'].sel(lat=lat_range, lon=lon_range,plev=plev_range), dsu['u'].sel(lat=lat_range, lon=lon_range,plev=plev_range), dsv['v'].sel(lat=lat_range, lon=lon_range,plev=plev_range)
#     q2, u2, v2 = dsq1['q'].sel(lat=lat_range, lon=lon_range,plev=plev_range), dsu1['u'].sel(lat=lat_range, lon=lon_range,plev=plev_range), dsv1['v'].sel(lat=lat_range, lon=lon_range,plev=plev_range)
#     q11, u11, v11 = dsq1['q'].sel(lat=slice(31,33), lon=slice(117,121), plev=plev_range), dsu1['u'].sel(lat=slice(31,33), lon=slice(117,121), plev=plev_range), dsv1[ 'v'].sel(lat=slice(31,33), lon=slice(117,121), plev=plev_range)
#     q21, u21, v21 = dsq1['q'].sel(lat=slice(31,33), lon=slice(117,121), plev=plev_range), dsu1['u'].sel(lat=slice(31,33), lon=slice(117,121), plev=plev_range), dsv1['v'].sel(lat=slice(31,33), lon=slice(117,121), plev=plev_range)
#     #dz, du, dv = z1.values - z2.values, u1.values- u2.values, v1.values-v2.values
#     d1, w1, d2, w2 = dsd['d'].sel(lat=slice(31,33), lon=slice(117,121),plev=plev_range), dso['w'].sel(lat=slice(31,33), lon=slice(117,121), plev=70000), dsd1['d'].sel(lat=slice(31,33), lon=slice(117,121),plev=plev_range), dso1['w'].sel(lat=slice(31,33), lon=slice(117,121),plev=70000)
#     lon1, lat1 = q1.lon[::10], q1.lat[::10]
#     lon,lat = np.meshgrid(lon1, lat1)
#     lon2,lat2 = np.meshgrid(q1.lon,q1.lat)
#     dx, dy = calc.lat_lon_grid_deltas(lon2, lat2)
#     div_q, div_q1 = np.zeros((q1.plev.shape[0], 161, 321)), np.zeros((q1.plev.shape[0], 161, 321))
#     qu, qv, qu1, qv1 = np.zeros((q1.plev.shape[0], 161, 321)), np.zeros((q1.plev.shape[0], 161, 321)), np.zeros((q1.plev.shape[0], 161, 321)), np.zeros((q1.plev.shape[0], 161, 321))
#     for ind_, i in enumerate(q1.plev.values):
#         u4, v4, q4 = u1.sel(plev=i), v1.sel(plev=i), q1.sel(plev=i)
#         q_u, q_v = u4.values * q4.values / (cons.g * 10 ** (-2)), v4.values * q4.values / (cons.g * 10 ** (-2))  # 单位是 kg/m*hPa*s
#         q_u1, q_v1 = q_u.reshape(161, 321), q_v.reshape(161, 321)
#         qu[ind_, :, :], qv[ind_, :, :] = q_u, q_v
#         div_q[ind_, :, :] = calc.divergence(u=q_u1, v=q_v1, dx=dx, dy=dy)
#         u5, v5, q5 = u2.sel(plev=i), v2.sel(plev=i), q2.sel(plev=i)
#         q_u2, q_v2 = u5.values * q5.values / (cons.g * 10 ** (-2)), v5.values * q5.values / (cons.g * 10 ** (-2))  # 单位是 kg/m*hPa*s
#         q_u21, q_v21 = q_u2.reshape(161, 321), q_v2.reshape(161, 321)
#         qu1[ind_, :, :], qv1[ind_, :, :] = q_u2, q_v2
#         div_q1[ind_, :, :] = calc.divergence(u=q_u21, v=q_v21, dx=dx, dy=dy)
#         # 计算整层
#     total_div_qi = np.trapezoid(div_q[::-1], q1.plev[::-1]/100, axis=0) * 10 ** 5  # 单位为10-5kg/(m**2*s)
#     total_ui = np.trapezoid(qu[::-1], q1.plev[::-1]/100, axis=0) / 100#单位为kg/m*s
#     total_vi = np.trapezoid(qv[::-1], q1.plev[::-1]/100, axis=0) / 100
#     total_div_qi1 = np.trapezoid(div_q1[::-1], q1.plev[::-1]/100, axis=0) * 10 ** 5  # 单位为10-5kg/(m**2*s)
#     total_ui1 = np.trapezoid(qu1[::-1], q1.plev[::-1]/100, axis=0) / 100#单位为kg/m*s
#     total_vi1 = np.trapezoid(qv1[::-1], q1.plev[::-1]/100, axis=0) / 100
#     dq, du, dv = total_div_qi - total_div_qi1, total_ui - total_ui1, total_vi - total_vi1
#     print(np.max(dq),np.min(dq))
#
#     shp1_ = r'D:\FD\data_\China_shp\province_shp\province.shp'
#     shp1  = gpd.read_file(shp1_)
#     shp_nj = gpd.read_file(r'D:\pythonProject5\NJ_Storm\NJ_shp\NJ.shp')
#     shp_tibet = gpd.read_file(r'D:\pythonProject5\b692f-main\b692f-main\Tibet\Tibet.shp')
#     # # 4. 判断每个格点是否在青藏高原内
#     # mask = np.zeros_like(z1.sel(plev=50000).values, dtype=bool)  # 初始化掩膜
#     #
#     # for i in range(len(z1.lat)):
#     #     for j in range(len(z1.lon)):
#     #         point = Point(lon1[i, j], lat1[i, j])
#     #         if shp_tibet.geometry.contains(point).any():  # 如果在高原内
#     #             mask[i, j] = True
#     # z1_mask, z2_mask = z1.where(~mask), z2.where(~mask)
#     # u1_mask, u2_mask = u1.where(~mask), u2.where(~mask)
#     # v1_mask, v2_mask = v1.where(~mask), v2.where(~mask)
#     # if i2 != 3:
#     #     ax1[ri,ci].set_extent([70, 150, 10, 50])
#     #     ax1[ri,ci].set_xticks(np.arange(70,151,20))
#     #     ax1[ri,ci].set_xticklabels(['70°E','90°E','110°E','130°E','150°E'], fontsize=14)
#     #     ax1[ri,ci].set_yticks(np.arange(10,51,10))
#     #     ax1[ri,ci].set_yticklabels(['10°N','20°N','30°N','40°N','50°N'], fontsize=14)
#     #     ax1[ri,ci].add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#     #     ax1[ri,ci].add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#     #     ax1[ri,ci].set_ylim(10, 50)
#     #     #ax1.set_aspect(2)
#     #     ax1[ri,ci].set_title(tile_l[i2], loc='left', fontsize=14)
#     # else:
#     #     ax13.set_extent([117,121,31,33])#
#     #     ax13.set_xticks(np.arange(117,122,1))
#     #     ax13.set_xticklabels(['117°E','118°E','119°E', '120°E','121°E'], fontsize=14)
#     #     ax13.set_yticks(np.arange(31,34,1))
#     #     ax13.set_yticklabels(['31°N','32°N','33°N'], fontsize=14)
#     #     ax13.add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#     #     ax13.add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#     #     shp1.plot(ax=ax13, edgecolor='grey',facecolor='none',alpha=0.5,zorder=2)
#     #         # rect = Rectangle((114,30),7,4, edgecolor='#e50000',facecolor='none',alpha=0.5,zorder=2)#9900fa
#     #         # ax1[ri,ci].add_patch(rect)
#     #     shp_nj.plot(ax=ax13,edgecolor='#e50000',facecolor='none',zorder=2)
#     #     ax13.set_title(tile_l[i2], loc='left', fontsize=14)
#         #ax1.set_aspect(1)
#
#
#     color = ['#0066FF', '#3D87FF', '#6AA6FF', '#A3C8FF', '#D4E6FF','#FFF9A5', '#FFEE7A', '#FFE03D', '#FFD100', '#FFC000']
#     #["#08306b", "#2171b5", "#6baed6", "#bdd7e7", "#deebf7", "#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15" ]
#     #['#6dedfd','#c6fcff', '#ffffff','#FFE4B5', '#FFCC80', '#FFB347', '#FF8C00', '#FF6F00']#'#069af3', '#04d9ff', '#ffd8b1', '#ffb16d','#f97306', '#ff5b00'
#     #['#6dedfd', '#ffffff','#ffd8b1', '#ffb16d', '#f97306']#
#     # #["#2171b5", "#6baed6", "#deebf7",  "#fee5d9", "#fb6a4a",  "#de2d26" ]
#     # #
#     lev = np.arange(-100, 101, 20)
#     if i2 == 0:
#         ax11 = fig1.add_axes([0.15,0.7,0.3,0.25], projection=cc.PlateCarree())
#         ax11.set_extent([70, 150, 10, 50])
#         ax11.set_xticks(np.arange(70,151,20))
#         ax11.set_xticklabels(['70°E','90°E','110°E','130°E','150°E'], fontsize=14)
#         ax11.set_yticks(np.arange(10,51,10))
#         ax11.set_yticklabels(['10°N','20°N','30°N','40°N','50°N'], fontsize=14)
#         ax11.add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#         ax11.add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#         ax11.set_ylim(10, 50)
#         ax11.set_title(tile_l[i2], loc='left', fontsize=14)
#         rect = Rectangle((114, 30), 7, 4, edgecolor='#e50000', facecolor='none', alpha=0.5, zorder=2)  # 9900fa
#         ax11.add_patch(rect)
#         qi = ax11.quiver(lon,lat,total_ui[::10,::10],total_vi[::10,::10],angles='uv',pivot='tail',zorder=2,scale=100)#
#         ax11.quiverkey(qi,0.43,0.975,5,label='5',labelpos='S',coordinates='figure',zorder=2)#0.45+0.44*i2
#         c1 = ax11.contourf(lon2,lat2,total_div_qi,levels=lev, zorder=1, colors=color)#
# #c2 = ax1.contour(lon3,lat3,z2,levels=np.linspace(np.min(z2), 0 ,10), zorder=1, colors='k', linewidth=0.6)
# # c2 = ax1[i2,i1].contour(lon1,lat1,z_500/10, levels=[588],zorder=2,colors='#FFFF00')
# # c3 = ax1[i2,i1].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF')
# #plt.clabel(c2,inline=True,fontsize=8)#,plt.clabel(c3,inline=True,fontsize=10)
#         cb_posi = fig1.add_axes([0.46, 0.72, 0.01, 0.2])#0.47+0.44*i2
#         cbi = plt.colorbar(c1,cax=cb_posi,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
#         cbi.set_ticks(lev[::2])
#         cbi.ax.tick_params(labelsize=14)
#     elif i2 == 1:
#         ax12 = fig1.add_axes([0.55,0.7,0.3,0.25], projection=cc.PlateCarree())
#         ax12.set_extent([70, 150, 10, 50])
#         ax12.set_xticks(np.arange(70,151,20))
#         ax12.set_xticklabels(['70°E','90°E','110°E','130°E','150°E'], fontsize=14)
#         ax12.set_yticks(np.arange(10,51,10))
#         ax12.set_yticklabels(['10°N','20°N','30°N','40°N','50°N'], fontsize=14)
#         ax12.add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#         ax12.add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#         ax12.set_ylim(10, 50)
#         ax12.set_title(tile_l[i2], loc='left', fontsize=14)
#         rect = Rectangle((114, 30), 7, 4, edgecolor='#e50000', facecolor='none', alpha=0.5, zorder=2)  # 9900fa
#         ax12.add_patch(rect)
#         qi = ax12.quiver(lon, lat, total_ui1[::10, ::10], total_vi1[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=100)  #
#         ax12.quiverkey(qi, 0.83, 0.975, 5, label='5', labelpos='S', coordinates='figure', zorder=2)  # 0.45+0.44*i2
#         c1 = ax12.contourf(lon2, lat2, total_div_qi1, levels=lev, zorder=1, colors=color)  #
#         cb_posi = fig1.add_axes([0.86, 0.72, 0.01, 0.2])  # 0.47+0.44*i2
#         cbi = plt.colorbar(c1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cbi.set_ticks(lev[::2])
#         cbi.ax.tick_params(labelsize=14)
#     elif i2 == 2:
#         ax11 = fig1.add_axes([0.38,0.4,0.3,0.25], projection=cc.PlateCarree())
#         ax11.set_extent([70, 150, 10, 50])
#         ax11.set_xticks(np.arange(70,151,20))
#         ax11.set_xticklabels(['70°E','90°E','110°E','130°E','150°E'], fontsize=14)
#         ax11.set_yticks(np.arange(10,51,10))
#         ax11.set_yticklabels(['10°N','20°N','30°N','40°N','50°N'], fontsize=14)
#         ax11.add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#         ax11.add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#         ax11.set_ylim(10, 50)
#         ax11.set_title(tile_l[i2], loc='left', fontsize=14)
#         rect = Rectangle((114, 30), 7, 4, edgecolor='#e50000', facecolor='none', alpha=0.5, zorder=2)  # 9900fa
#         ax11.add_patch(rect)
#         qi = ax11.quiver(lon, lat, du[::10, ::10], dv[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=50)  #
#         ax11.quiverkey(qi, 0.66, 0.67, 2, label='2', labelpos='S', coordinates='figure', zorder=2)  # 0.45+0.44*i2
#         c1 = ax11.contourf(lon2, lat2, dq, levels=np.arange(-70,71,14), zorder=1, colors=color)  #
#         cb_posi = fig1.add_axes([0.69, 0.42, 0.01, 0.2])  # 0.47+0.44*i2
#         cbi = plt.colorbar(c1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         #cbi.set_ticks(lev[::2])
#         cbi.ax.tick_params(labelsize=14)
#     elif i2 == 3:
#         ax13 = fig1.add_axes([0.15,0.09,0.3,0.25], projection=cc.PlateCarree())
#         ax13.set_extent([117,121,31,33])#
#         ax13.set_xticks(np.arange(117,122,1))
#         ax13.set_xticklabels(['117°E','118°E','119°E', '120°E','121°E'], fontsize=14)
#         ax13.set_yticks(np.arange(31,34,1))
#         ax13.set_yticklabels(['31°N','32°N','33°N'], fontsize=14)
#         ax13.add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#         ax13.add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#         shp1.plot(ax=ax13, edgecolor='grey',facecolor='none',alpha=0.5,zorder=2)
#             # rect = Rectangle((114,30),7,4, edgecolor='#e50000',facecolor='none',alpha=0.5,zorder=2)#9900fa
#             # ax1[ri,ci].add_patch(rect)
#         shp_nj.plot(ax=ax13,edgecolor='#e50000',facecolor='none',zorder=2)
#         ax13.set_title(tile_l[i2], loc='left', fontsize=14)
#         lon3, lat3 = q11.lon[::10], q11.lat[::10]
#         lon3i, lat3i = np.meshgrid(lon3, lat3)
#         lon4, lat4 = np.meshgrid(q11.lon, q11.lat)
#         dx3, dy3 = calc.lat_lon_grid_deltas(lon4, lat4)
#         div_q3 = np.zeros((q11.plev.shape[0], 9,17))
#         qu3, qv3 = np.zeros((q11.plev.shape[0], 9,17)), np.zeros((q11.plev.shape[0], 9,17))
#         for ind_, i in enumerate(q11.plev.values):
#             u31, v31, q31 = u11.sel(plev=i), v11.sel(plev=i), q11.sel(plev=i)
#             q_u31, q_v31 = u31.values * q31.values / (cons.g * 10 ** (-2)), v31.values * q31.values / (cons.g * 10 ** (-2))  # 单位是 kg/m*hPa*s
#             q_u32, q_v32 = q_u31.reshape(9,17), q_v31.reshape(9,17)
#             qu3[ind_, :, :], qv3[ind_, :, :] = q_u31, q_v31
#             div_q3[ind_, :, :] = calc.divergence(u=q_u32, v=q_v32, dx=dx3, dy=dy3)
#             # 计算整层
#         total_div_qi3 = np.trapezoid(div_q3[::-1], q11.plev[::-1] / 100, axis=0) * 10 ** 5  # 单位为10-5kg/(m**2*s)
#         total_ui3 = np.trapezoid(qu3[::-1], q11.plev[::-1] / 100, axis=0) / 100  # 单位为kg/m*s
#         total_vi3 = np.trapezoid(qv3[::-1], q11.plev[::-1] / 100, axis=0) / 100
#         lat31, lon31 = np.linspace(31,33,200), np.linspace(117,121,200)
#         lon311, lat311 = np.meshgrid(lon31, lat31)
#         rbf1 = Rbf(lon4, lat4, total_div_qi3, method='linear')
#         z1 = rbf1(lon311, lat311)
#         print(np.max(z1), np.min(z1))
#         # qi = ax1[ri, ci].quiver(lon4, lat4, total_ui3[:, :], total_vi3[:, :], angles='uv', pivot='tail', zorder=2, scale=25)  #
#         # ax1[ri, ci].quiverkey(qi, 0.45 + 0.44 * ci, 0.46, 1, label='1', labelpos='S', coordinates='figure', zorder=2)  # 0.45+0.44*i2
#         c3 = ax13.contourf(lon311, lat311, z1, levels=np.arange(-25,1,5), zorder=1, colors=color)
#         c32 = ax13.contour(lon4, lat4, w1.values,levels=np.linspace(-0.5,0,10),linestyle='--',colors='k')
#         plt.clabel(c32, inline=True, fontsize=8)
#         cb_posi = fig1.add_axes([0.44, 0.11, 0.01, 0.2])  # 0.47+0.44*i2
#         cbi = plt.colorbar(c3, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cbi.ax.tick_params(labelsize=14)
#     elif i2 == 4:
#         ax14 = fig1.add_axes([0.55,0.09,0.3,0.25], projection=cc.PlateCarree())
#         ax14.set_title(tile_l[i2], loc='left', fontsize=14)
#         lon, lat = [118.85, 118.58, 118.9, 118.9, 119.03], [32.37, 32.07, 31.93, 31.33, 31.65]
#         loni, lati = np.meshgrid(lon, lat)
#         lon1, lat1 = np.linspace(118, 120, 300), np.linspace(31, 33, 300)
#         lon2, lat2 = np.meshgrid(lon1, lat1)
#         points = [Point(x, y) for (x, y) in zip(lon2.ravel(), lat2.ravel())]
#         mask = np.array([shp_nj.contains(pi).any() for pi in points])
#         mask = mask.reshape(lon2.shape)
#         pre_mean = pre_da1 / 57
#         rbf1 = Rbf(lon, lat, pre_mean, function='gaussian')
#         z1 = rbf1(lon2, lat2)
#         masked_z1 = np.where(mask, z1, np.nan)
#         z11 = masked_z1.reshape(z1.shape)
#         c1 = ax14.contourf(lon2, lat2, z11, cmap='binary')
#         cb_pos1 = fig1.add_axes([0.765, 0.11, 0.01, 0.2])
#         cb1 = plt.colorbar(c1, cax=cb_pos1, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#         cb1.ax.tick_params(labelsize=14)
#         ax14.set_extent([118, 119.5, 31, 32.8])
#         ax14.set_xticks([118, 118.5, 119, 119.5])
#         ax14.set_xticklabels(['118°E', '118.5°E', '119°E', '119.5°E'], fontsize=14)
#         ax14.set_yticks([31, 31.5, 32, 32.5])
#         ax14.set_yticklabels(['31°N', '31.5°N', '32°N', '32.5°N'], fontsize=14)
#         shp_nj.plot(ax=ax14, edgecolor='black', facecolor='none', alpha=0.5, zorder=2)
#
#
#     # ax1[ri, ci].set_xticks(np.arange(70, 151, 20))
#     # ax1[ri, ci].set_xticklabels(['70°E', '90°E', '110°E', '130°E', '150°E'],fontsize=14)
#     # ax1[ri, ci].set_yticks(np.arange(10, 51, 10))
#     # ax1[ri, ci].set_yticklabels(['10°N', '20°N', '30°N', '40°N', '50°N'],fontsize=14)
#     # ax1[ri, ci].add_feature(cf.COASTLINE, edgecolor='grey', alpha=0.5)
#     # ax1[ri, ci].add_feature(cf.BORDERS, edgecolor='grey', alpha=0.5)
#     # shp1.plot(ax=ax1[ri, ci], edgecolor='grey', facecolor='none', alpha=0.5, zorder=2)  # shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
#     # rect = Rectangle((114, 30), 7, 4, edgecolor='#e50000', facecolor='none', alpha=0.5, zorder=2)  # 9900fa
#     # ax1[ri, ci].add_patch(rect)
#     # ax1[ri, ci].set_ylim(10,50)
#     # if ci == 0:
#     #     shp_tibet.plot(ax=ax1[ri, ci],edgecolor='k', facecolor='none', zorder=4)#alpha=0.5,
#     #
#     # if i2 == 0:
#     #     z_500, z_200 = z1.sel(plev=50000).values, z1.sel(plev=20000).values
#     #     zi, ui, vi = z1_mask.sel(plev=85000).values, u1_mask.sel(plev=85000).values, v1_mask.sel(plev=85000).values
#     #     color = ['#069af3', '#04d9ff', '#6dedfd', '#c6fcff', '#ffffff', '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00']
#     #     lev = np.arange(138, 157, 2)
#     #     qi = ax1[ri,ci].quiver(lon, lat, ui[::10, ::10], vi[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=180)  #
#     #     ax1[ri,ci].quiverkey(qi, 0.44 + 0.42 * ci, 0.895, 8, label='8', labelpos='S', coordinates='figure', zorder=2,fontproperties={'size': 12})
#     #     c1 = ax1[ri,ci].contourf(lon1, lat1, zi / 10, levels=lev, zorder=1, colors=color)
#     #     c2 = ax1[ri,ci].contour(lon1,lat1,z_500/10, levels=[588],zorder=2,colors='#FFFF00')
#     #     c3 = ax1[ri,ci].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF')
#     #     plt.clabel(c2,inline=True,fontsize=10),plt.clabel(c3,inline=True,fontsize=10)
#     #     cb_posi = fig1.add_axes([0.46 + 0.42 * ci, 0.67-0.28*ri, 0.01, 0.2])
#     #     cbi = plt.colorbar(c1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#     #     ax1[ri,ci].set_title(tile_l[i2], loc='left', fontsize=14)
#     #     cbi.set_ticks(lev[::2])
#     #     cbi.ax.tick_params(labelsize=14)
#     # elif i2 == 1:
#     #     z_500, z_200 = z1.sel(plev=50000).values, z1.sel(plev=20000).values
#     #     zi, ui, vi = z1.sel(plev=50000).values, u1.sel(plev=50000).values, v1.sel(plev=50000).values
#     #     color = ['#247afd', '#069af3', '#04d9ff', '#6dedfd', '#c6fcff', '#ffffff', '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00', '#fe4b03']
#     #     lev = np.arange(559, 593, 3)
#     #     qi = ax1[ri, ci].quiver(lon, lat, ui[::10, ::10], vi[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=200)  #
#     #     ax1[ri, ci].quiverkey(qi, 0.45 + 0.42 * ci, 0.895, 10, label='10', labelpos='S', coordinates='figure', zorder=2,fontproperties={'size': 12})
#     #     c1 = ax1[ri, ci].contourf(lon1, lat1, zi / 10, levels=lev, zorder=1, colors=color)
#     #     c2 = ax1[ri, ci].contour(lon1, lat1, z_500 / 10, levels=[588], zorder=2, colors='#FFFF00')
#     #     c3 = ax1[ri, ci].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF')
#     #     plt.clabel(c2, inline=True, fontsize=10), plt.clabel(c3, inline=True, fontsize=10)
#     #     cb_posi = fig1.add_axes([0.47 + 0.42 * ci, 0.67-0.28*ri, 0.01, 0.2])
#     #     cbi = plt.colorbar(c1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#     #     ax1[ri, ci].set_title(tile_l[i2], loc='left', fontsize=14)
#     #     cbi.set_ticks(lev[::2])
#     #     cbi.ax.tick_params(labelsize=14)
#     # if i2 == 2:
#     #     z_500, z_200 = z2.sel(plev=50000).values, z2.sel(plev=20000).values
#     #     zi, ui, vi = z2_mask.sel(plev=85000).values, u2_mask.sel(plev=85000).values, v2_mask.sel(plev=85000).values
#     #     color = ['#069af3', '#04d9ff', '#6dedfd', '#c6fcff', '#ffffff', '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00']
#     #     lev = np.arange(138, 157, 2)
#     #     qi = ax1[ri,ci].quiver(lon, lat, ui[::10, ::10], vi[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=180)  #
#     #     ax1[ri,ci].quiverkey(qi, 0.44 + 0.42 * ci, 0.62, 8, label='8', labelpos='S', coordinates='figure', zorder=2,fontproperties={'size': 12})
#     #     c1 = ax1[ri,ci].contourf(lon1, lat1, zi / 10, levels=lev, zorder=1, colors=color)
#     #     c2 = ax1[ri,ci].contour(lon1,lat1,z_500/10, levels=[588],zorder=2,colors='#FFFF00', linestyles='--')
#     #     c3 = ax1[ri,ci].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF', linestyles='--')
#     #     plt.clabel(c2,inline=True,fontsize=10),plt.clabel(c3,inline=True,fontsize=10)
#     #     cb_posi = fig1.add_axes([0.46 + 0.42 * ci, 0.67-0.28*ri, 0.01, 0.2])
#     #     cbi = plt.colorbar(c1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#     #     ax1[ri,ci].set_title(tile_l[i2], loc='left', fontsize=14)
#     #     cbi.set_ticks(lev[::2])
#     #     cbi.ax.tick_params(labelsize=14)
#     # elif i2 == 3:
#     #     z_500, z_200 = z2.sel(plev=50000).values, z2.sel(plev=20000).values
#     #     zi, ui, vi = z2.sel(plev=50000).values, u2.sel(plev=50000).values, v2.sel(plev=50000).values
#     #     color = ['#247afd', '#069af3', '#04d9ff', '#6dedfd', '#c6fcff', '#ffffff', '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00', '#fe4b03']
#     #     lev = np.arange(559, 593, 3)
#     #     qi = ax1[ri, ci].quiver(lon, lat, ui[::10, ::10], vi[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=200)  #
#     #     ax1[ri, ci].quiverkey(qi, 0.45 + 0.42 * ci, 0.62, 10, label='10', labelpos='S', coordinates='figure', zorder=2,fontproperties={'size': 12})
#     #     c1 = ax1[ri, ci].contourf(lon1, lat1, zi / 10, levels=lev, zorder=1, colors=color)
#     #     c2 = ax1[ri, ci].contour(lon1, lat1, z_500 / 10, levels=[588], zorder=2, colors='#FFFF00', linestyles='--')
#     #     c3 = ax1[ri, ci].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF', linestyles='--')
#     #     plt.clabel(c2, inline=True, fontsize=10), plt.clabel(c3, inline=True, fontsize=10)
#     #     cb_posi = fig1.add_axes([0.47 + 0.42 * ci, 0.67-0.28*ri, 0.01, 0.2])
#     #     cbi = plt.colorbar(c1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#     #     ax1[ri, ci].set_title(tile_l[i2], loc='left', fontsize=14)
#     #     cbi.set_ticks(lev[::2])
#     #     cbi.ax.tick_params(labelsize=14)
#     # if i2 == 4:
#     #     z_500, z_200 = z1.sel(plev=50000).values, z1.sel(plev=20000).values
#     #     zi, ui, vi = z1_mask.sel(plev=85000).values, u1_mask.sel(plev=85000).values, v1_mask.sel(plev=85000).values
#     #     z_5002, z_2002 = z2.sel(plev=50000).values, z2.sel(plev=20000).values
#     #     zi2, ui2, vi2 = z2_mask.sel(plev=85000).values, u2_mask.sel(plev=85000).values, v2_mask.sel(plev=85000).values
#     #     dz, du, dv = zi-zi2, ui - ui2, vi - vi2
#     #     color = ['#6dedfd', '#c6fcff', '#ffffff', '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00']
#     #     lev = np.arange(-2, 6, 1)
#     #     qi = ax1[ri,ci].quiver(lon, lat, du[::10, ::10], dv[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=100)  #
#     #     ax1[ri,ci].quiverkey(qi, 0.44 + 0.42 * ci, 0.35, 5, label='5', labelpos='S', coordinates='figure', zorder=2,fontproperties={'size': 12})
#     #     c1 = ax1[ri,ci].contourf(lon1, lat1, dz/10 , levels=lev, zorder=1, colors=color)
#     #     c2 = ax1[ri,ci].contour(lon1,lat1,z_500/10, levels=[588],zorder=2,colors='#FFFF00')
#     #     c3 = ax1[ri,ci].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF')
#     #     c22 = ax1[ri,ci].contour(lon1,lat1,z_5002/10, levels=[588],zorder=2,colors='#FFFF00',linestyles='--')
#     #     c32 = ax1[ri,ci].contour(lon1, lat1, z_2002 / 10, levels=[1252], zorder=2, colors='#FF00FF',linestyles='--')
#     #     plt.clabel(c2,inline=True,fontsize=10),plt.clabel(c3,inline=True,fontsize=10)
#     #     plt.clabel(c22, inline=True, fontsize=10), plt.clabel(c32, inline=True, fontsize=10)
#     #     cb_posi = fig1.add_axes([0.46 + 0.42 * ci, 0.67-0.275*ri, 0.01, 0.2])
#     #     cbi = plt.colorbar(c1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#     #     ax1[ri,ci].set_title(tile_l[i2], loc='left', fontsize=14)
#     #     cbi.set_ticks(lev[::2])
#     #     cbi.ax.tick_params(labelsize=14)
#     # elif i2 == 5:
#     #     z_500, z_200 = z1.sel(plev=50000).values, z1.sel(plev=20000).values
#     #     zi, ui, vi = z1.sel(plev=50000).values, u1.sel(plev=50000).values, v1.sel(plev=50000).values
#     #     z_5002, z_2002 = z2.sel(plev=50000).values, z2.sel(plev=20000).values
#     #     zi2, ui2, vi2 = z2.sel(plev=50000).values, u2.sel(plev=50000).values, v2.sel(plev=50000).values
#     #     dz, du, dv = zi - zi2, ui - ui2, vi - vi2
#     #     color = ['#6dedfd', '#c6fcff', '#ffffff', '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00', '#fe4b03']
#     #     lev = np.arange(-2, 6, 1)
#     #     qi = ax1[ri, ci].quiver(lon, lat, du[::10, ::10], dv[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=100)  #
#     #     ax1[ri, ci].quiverkey(qi, 0.45 + 0.42 * ci, 0.35, 5, label='5', labelpos='S', coordinates='figure', zorder=2,fontproperties={'size': 12})
#     #     c1 = ax1[ri, ci].contourf(lon1, lat1, dz/10 , levels=lev, zorder=1, colors=color)
#     #     c2 = ax1[ri, ci].contour(lon1, lat1, z_500 / 10, levels=[588], zorder=2, colors='#FFFF00')
#     #     c3 = ax1[ri, ci].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF')
#     #     c22 = ax1[ri, ci].contour(lon1, lat1, z_5002 / 10, levels=[588], zorder=2, colors='#FFFF00', linestyles='--')
#     #     c32 = ax1[ri, ci].contour(lon1, lat1, z_2002 / 10, levels=[1252], zorder=2, colors='#FF00FF', linestyles='--')
#     #     plt.clabel(c2, inline=True, fontsize=10), plt.clabel(c3, inline=True, fontsize=10)
#     #     plt.clabel(c22, inline=True, fontsize=10), plt.clabel(c32, inline=True, fontsize=10)
#     #     cb_posi = fig1.add_axes([0.47 + 0.42 * ci, 0.67-0.275*ri, 0.01, 0.2])
#     #     cbi = plt.colorbar(c1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#     #     ax1[ri, ci].set_title(tile_l[i2], loc='left', fontsize=14)
#     #     cbi.set_ticks(lev[::2])
#     #     cbi.ax.tick_params(labelsize=14)
#
#
#     # for i1, dsi in enumerate(dsz_l):
#     #     z1, u1, v1 = dsz_l[i1]['z'].sel(lat=lat_range, lon=lon_range), dsu_l[i1]['u'].sel(lat=lat_range, lon=lon_range), dsv_l[i1]['v'].sel(lat=lat_range, lon=lon_range)
#     #     lon,lat = np.meshgrid(z1.lon[::10], z1.lat[::10])
#     #     lon1,lat1 = np.meshgrid(z1.lon,z1.lat)
#     #     shp1_ = r'D:\FD\data_\China_shp\province_shp\province.shp'
#     #     shp1  = gpd.read_file(shp1_)
#     #     z_500, z_200 = z1.sel(plev=50000).values, z1.sel(plev=20000).values
#     #     for i2, pli in enumerate(plevel1):
#     #         zi, ui, vi = z1.sel(plev=pli).values, u1.sel(plev=pli).values, v1.sel(plev=pli).values
#     #         #print(np.max(ui),np.min(ui))
#     #         ui_unit, vi_unit = ui * units('m/s'), vi * units('m/s')
#     #         wsi = calc.wind_speed(ui_unit, vi_unit)
#     #
#     #         #fig = plt.figure(figsize=(8,6))
#     #         #ax = fig.add_axes([0.07,0.05,0.85,0.85], projection=cc.PlateCarree())
#     #
#     #         #ax.coastlines(edgecolor='grey',linewidth=2)
#     #         ax1[i2,i1].set_xticks(np.arange(70,151,10))
#     #         ax1[i2,i1].set_xticklabels(['70°E','80°E','90°E','100°E','110°E','120°E','130°E','140°E','150°E'])
#     #         ax1[i2,i1].set_yticks(np.arange(10,51,10))
#     #         ax1[i2,i1].set_yticklabels(['10°N','20°N','30°N','40°N','50°N'])
#     #         ax1[i2,i1].add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#     #         ax1[i2,i1].add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#     #         shp1.plot(ax=ax1[i2,i1], edgecolor='grey',facecolor='none',alpha=0.5,zorder=2) #shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
#     #         rect = Rectangle((114,30),7,4, edgecolor='#e50000',facecolor='none',alpha=0.5,zorder=2)#9900fa
#     #         ax1[i2,i1].add_patch(rect)
#     #         if pli == 85000:#补充5880
#     #             color = ['#069af3','#04d9ff','#6dedfd','#c6fcff','#ffffff','#ffd8b1','#ffb16d','#f97306','#ff5b00']
#     #             lev = np.arange(138, 157, 2)
#     #             qi = ax1[i2,i1].quiver(lon,lat,ui[::10,::10],vi[::10,::10],angles='uv',pivot='tail',zorder=2,scale=180)#
#     #             ax1[i2,i1].quiverkey(qi,0.45+0.44*i1,0.9,8,label='8',labelpos='S',coordinates='figure',zorder=2)
#     #             ci = ax1[i2,i1].contourf(lon1,lat1,zi/10,levels=lev, zorder=1,colors=color)
#     #             # c2 = ax1[i2,i1].contour(lon1,lat1,z_500/10, levels=[588],zorder=2,colors='#FFFF00')
#     #             # c3 = ax1[i2,i1].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF')
#     #             # plt.clabel(c2,inline=True,fontsize=10),plt.clabel(c3,inline=True,fontsize=10)
#     #             cb_posi = fig1.add_axes([0.47+0.44*i1, 0.57, 0.01, 0.27])
#     #             cbi = plt.colorbar(ci,cax=cb_posi,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
#     #             ax1[i2,i1].set_title(tile_l[n], loc='left', fontsize=10)
#     #         elif pli == 50000:#补充5880
#     #             color = ['#247afd','#069af3', '#04d9ff', '#6dedfd', '#c6fcff', '#ffffff', '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00','#fe4b03']
#     #             lev = np.arange(559, 593, 3)
#     #             qi = ax1[i2,i1].quiver(lon,lat,ui[::10,::10],vi[::10,::10],angles='uv',pivot='tail',zorder=2,scale=200)#,scale=50
#     #             ax1[i2,i1].quiverkey(qi,0.45+0.44*i1,0.48,10,label='10',labelpos='S',coordinates='figure',zorder=2)
#     #             ci = ax1[i2,i1].contourf(lon1,lat1,zi/10,levels=lev, zorder=1,colors=color)
#     #             c2 = ax1[i2,i1].contour(lon1, lat1, z_500 / 10, levels=[588], zorder=2,colors='#FFFF00')
#     #             #c3 = ax1[i2,i1].contour(lon1, lat1, z_500 / 10, levels=[592], zorder=2,colors='#FFFF00')
#     #             c4 = ax1[i2,i1].contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2, colors='#FF00FF')
#     #             plt.clabel(c2, inline=True, fontsize=10),plt.clabel(c4,inline=True,fontsize=10)
#     #             cb_posi = fig1.add_axes([0.47+0.44*i1, 0.15, 0.01, 0.27])
#     #             cbi = plt.colorbar(ci, cax=cb_posi, orientation='vertical', extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
#     #             ax1[i2,i1].set_title(tile_l[n], loc='left', fontsize=10)
#     #         n += 1
#     #
#     # #fig1.tight_layout(pad=1)
# plt.savefig(r'D:\pythonProject5\NJ_Storm\ana10526.jpg',dpi=300)
# plt.show()
    # else:#补充南亚高压
    #     color = ["#171cf7", "#2856ff", "#3c86ff", '#55afff', '#75d3ff', '#99eaff', '#bbf9ff', '#ffffff', '#fff0bb', '#ffd699', '#ffac76', '#ff7855', '#ff3f3f', '#f61f14']
    #     lev = np.arange(1189, 1260, 5)
    #     qi = ax.quiver(lon,lat,ui[::10,::10],vi[::10,::10],angles='uv',pivot='tail',zorder=2,scale=500)#,scale=50
    #     ax.quiverkey(qi,0.9,0.86,25,label='25',labelpos='S',coordinates='figure',zorder=2)
    #     ci = ax.contourf(lon1,lat1,zi/10,levels=lev, zorder=1,colors=color)
    #     c3 = ax.contour(lon1, lat1, z_200 / 10, levels=[1252], zorder=2,colors='#FFD700')
    #     plt.clabel(c3, inline=True, fontsize=10)
    #     cbi = plt.colorbar(ci, cax=cb_posi, orientation='vertical', extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
    #     cbi.ax.tick_params(labelsize=8)
    #     ax.set_title('plum rains exclude event composite analysis (200hPa)', fontsize=16)
    #plt.savefig(r'D:\pythonProject5\NJ_Storm\exludeevent_composite_analysis_%3dhpa.png'%(pli/100),dpi=300,bbox_inches='tight')#_plumrain
    #plt.show()

#water vapor
# dsu = xr.open_dataset(r'D:\FD\event_u6_8mn.nc')
# dsv = xr.open_dataset(r'D:\FD\event_v6_8mn.nc')
# dsq = xr.open_dataset(r'D:\FD\event_q6_8mn.nc')
# lat_range, lon_range = slice(0,60), slice(50,160)
# fig1, ax1 = plt.subplots(1,1,figsize=(8,6),subplot_kw={'projection': cc.PlateCarree()})
# shp1_ = r'D:\FD\China_shp\province_shp\province.shp'
# shp1  = gpd.read_file(shp1_)
# ax1.set_xticks(np.arange(60,161,20))
# ax1.set_xticklabels(['60°E','80°E','100°E','120°E','140°E','160°E'])
# ax1.set_yticks(np.arange(0,61,10))
# ax1.set_yticklabels(['EQ','10°N','20°N','30°N','40°N','50°N','60°N'])
# ax1.add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
# ax1.add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
# shp1.plot(ax=ax1, edgecolor='grey',facecolor='none',alpha=0.5,zorder=2) #shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
# rect = Rectangle((114,30),7,4, edgecolor='#9900fa',facecolor='none',alpha=0.5,zorder=2)
# ax1.add_patch(rect)
# dsu_i, dsv_i, dsq_i = dsu['u'].sel(lat=lat_range, lon=lon_range,plev=85000) * units('m/s'), dsv['v'].sel(lat=lat_range, lon=lon_range,plev=85000) * units('m/s'), dsq['q'].sel(lat=lat_range, lon=lon_range,plev=85000) * units('kg/kg')
# lat, lon = dsv_i.lat, dsq_i.lon
# lon1, lat1 = np.meshgrid(lon, lat)
# lon_, lat_ = np.meshgrid(lon[::10], lat[::10])
# q_u, q_v = dsu_i * dsq_i / (cons.g*10**(-2)), dsv_i * dsq_i / (cons.g*10**(-2)) #单位是 kg/m*hPa*s
# dx, dy = mc.lat_lon_grid_deltas(lon, lat)
# divi = mc.divergence(u=q_u, v=q_v, dx=dx, dy=dy)*(10**5) #单位为10-6 kg/(m**2*s)
# color = ['#4169E1','#1E90FF','#87CEFA','#FFFFE0','#F0E68C','#FFD700']#, #069af3', '#6dedfd', '#c6fcff', ,'#04d9ff'   '#f97306', #ffd8b1', '#ffb16d', '#ff5b00'
# lev = [-0.9,-0.6,-0.3,0,0.3,0.6,0.9]#np.arange(-15, 157, 2) -1.2,,1.2
# qi = ax1.quiver(lon_,lat_,q_u[::10,::10],q_v[::10,::10],angles='uv',pivot='tail',zorder=2,scale=20)#
# ax1.quiverkey(qi,0.88,0.85,1,label='1',labelpos='S',coordinates='figure',zorder=2)
# ci = ax1.contourf(lon1,lat1,divi,levels=lev, zorder=1,colors=color)
# cb_posi = fig1.add_axes([0.92,0.2,0.02,0.60])
# cbi = plt.colorbar(ci,cax=cb_posi,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
# cbi.ax.tick_params(labelsize=8)

# dsu1 = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_uwnd5_eventyrwithouteventdays.nc')
# dsv1 = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_vwnd5_eventyrwithouteventdays.nc')
# dsq1 = xr.open_dataset(r'D:\pythonProject5\NJ_Storm\data_\event_shum5_eventyrwithouteventdays.nc')
# plevs, lat_range, lon_range = [85000],slice(0,60), slice(50,160)
# u_l, v_l, q_l = [dsu,dsu1], [dsv,dsv1], [dsq,dsq1]
# ple1 = ['(a)', '(b)', '(c)', '(d)']
# fig1, ax1 = plt.subplots(2,2,figsize=(12,7.5),subplot_kw={'projection': cc.PlateCarree()})
# fig1.subplots_adjust(wspace=0.3)
# cnt = 0
# for i2, u_i in enumerate(u_l):
#     shp1_ = r'D:\FD\data_\China_shp\province_shp\province.shp'
#     shp1  = gpd.read_file(shp1_)
#     for i3 in range(2):
#     #for ind5, pli in enumerate(plevs):
#         dsu_i, dsv_i, dsq_i = u_l[i2]['u'].sel(lat=lat_range, lon=lon_range,plev=85000) * units('m/s'), v_l[i2]['v'].sel(lat=lat_range, lon=lon_range,plev=85000) * units('m/s'), q_l[i2]['q'].sel(lat=lat_range, lon=lon_range,plev=85000) * units('kg/kg')
#         lat, lon = dsv_i.lat, dsq_i.lon
#         lon1, lat1 = np.meshgrid(lon, lat)
#         lon_, lat_ = np.meshgrid(lon[::10], lat[::10])
#         q_u, q_v = dsu_i * dsq_i / (cons.g*10**(-2)), dsv_i * dsq_i / (cons.g*10**(-2)) #单位是 kg/m*hPa*s
#         #print(np.min(dsq_i),np.max(dsq_i))
#         dx, dy = mc.lat_lon_grid_deltas(lon, lat)
#         divi = mc.divergence(u=q_u, v=q_v, dx=dx, dy=dy)*(10**5) #单位为10-6 kg/(m**2*s)
#         #print(np.min(divi),np.max(divi),np.max(q_u),np.min(q_u),np.max(q_v),np.min(q_v))
#         # div_q = np.zeros((level.shape[0], lat.shape[0], lon.shape[0]))
#         # # 计算单层散度
#         # for i in range(level.shape[0]):
#         #     div_q[i] = calc.divergence(u=sh_u[i], v=sh_v[i], dx=dx, dy=dy)
#         # # 计算整层
#         # total_div_q = np.trapz(div_q[::-1], level[::-1], axis=0) * 10 ** 5  # 单位为10-5kg/(m**2*s)
#         # total_u = np.trapz(sh_u[::-1], level[::-1], axis=0) / 100
#         # total_v = np.trapz(sh_v[::-1], level[::-1], axis=0) / 100
#
#         # fig = plt.figure(figsize=(8,6))
#         # ax = fig.add_axes([0.06,0.05,0.85,0.85], projection=cc.PlateCarree())
#         # cb_posi = fig.add_axes([0.93,0.15,0.02,0.65])
#         #ax.coastlines(edgecolor='grey',linewidth=2)
#         ax1[i3,i2].set_xticks(np.arange(60,161,20))
#         ax1[i3,i2].set_xticklabels(['60°E','80°E','100°E','120°E','140°E','160°E'])
#         ax1[i3,i2].set_yticks(np.arange(0,61,10))
#         ax1[i3,i2].set_yticklabels(['EQ','10°N','20°N','30°N','40°N','50°N','60°N'])
#         ax1[i3,i2].add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#         ax1[i3,i2].add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#         shp1.plot(ax=ax1[i3,i2], edgecolor='grey',facecolor='none',alpha=0.5,zorder=2) #shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
#         rect = Rectangle((114,30),7,4, edgecolor='#9900fa',facecolor='none',alpha=0.5,zorder=2)
#         ax1[i3,i2].add_patch(rect)
#
#         if i3 == 1:
#             color = ['#4169E1','#1E90FF','#87CEFA','#FFFFE0','#F0E68C','#FFD700']#, #069af3', '#6dedfd', '#c6fcff', ,'#04d9ff'   '#f97306', #ffd8b1', '#ffb16d', '#ff5b00'
#             lev = [-0.9,-0.6,-0.3,0,0.3,0.6,0.9]#np.arange(-15, 157, 2) -1.2,,1.2
#             qi = ax1[i3,i2].quiver(lon_,lat_,q_u[::10,::10],q_v[::10,::10],angles='uv',pivot='tail',zorder=2,scale=20)#
#             ax1[i3,i2].quiverkey(qi,0.45+0.44*i2,0.75,1,label='1',labelpos='S',coordinates='figure',zorder=2)
#             ci = ax1[i3,i2].contourf(lon1,lat1,divi,levels=lev, zorder=1,colors=color)
#             cb_posi = fig1.add_axes([0.47+0.44*i2,0.3,0.01,0.38])
#             cbi = plt.colorbar(ci,cax=cb_posi,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
#             cbi.ax.tick_params(labelsize=8)
#         elif i3 == 0:
#             print(np.min(dsq_i),np.max(dsq_i))
#             #cbi.set_ticks([-1.2e-5,-0.9e-5,-0.6e-5,-0.3e-5,0,0.3e-5,0.6e-5,0.9e-5,1.2e-5])
#             # 自定义格式化刻度标签（使用 LaTeX 格式）
#             #def format_ticks(x, pos):
#                 # 返回以 LaTeX 格式显示的标签，如 '-1.2 × 10^{-5}'
#             #    return r'${:.1f} \times 10^{{{}}}$'.format(abs(x), int(np.log10(abs(x))))
#             # 设置刻度标签的格式
#             #cbi.ax.yaxis.set_major_formatter(FuncFormatter(format_ticks))
#             #cbi.set_ticklabels([r'$10^{-5}$', r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$', r'$10^0$'])
#             # 添加额外标签（*10^-5）
#             #cbi.ax.text(0.97, -0.03, r'$\times 10^{-5}$', ha='center', va='center', transform=cbi.ax.transAxes, fontsize=8)
#         ax1[i3,i2].set_title(ple1[cnt],fontsize=8, loc='left')
#         #plt.savefig(r'D:\pythonProject5\NJ_Storm\water_vapor_yrwithvent(%shpa).png'%(str(ple1[ind5])))
#     cnt += 1
# plt.savefig(r'D:\FD\ana4.png',dpi=500)
# plt.show()

# #sst 1960-2020
# dfi_ = pd.read_csv('merged_data.csv')
# dfi_['58237'] = dfi_['58237'].replace(-999,0)
# dfi_['datetime'] = pd.to_datetime(dfi_['datetime'])
# dfi_['yr'], dfi_['mn'] = dfi_['datetime'].dt.year, dfi_['datetime'].dt.month
# dfi2 = pd.DataFrame( index=range(1961,2021))
# for yri in range(1961,2021):
#     for mni in range(6,8):
#         dfi1 = dfi_[(dfi_['yr']==yri) & (dfi_['mn']==mni)]
#         p1, p2, p3, p4, p5 = dfi1['58235'].sum(), dfi1['58237'].sum(), dfi1['58238'].sum(), dfi1['58339'].sum(), dfi1['58340'].sum()
#         pi = p1*0.170724 + p2*0.261094 + p3*0.140436 + p4*0.206107 + p5*0.221638
#         dfi2.loc[yri,mni] = pi
# dfi2['s'] = dfi2[6] + dfi2[7]# + dfi2[8]
# #print(dfi2)
# ds_sst = xr.open_dataset('sst.mnmean.nc')
# #print(ds_sst)
# #mn_sst = ds_sst['sst'].where((ds_sst.time.dt.month.isin([1]) & ds_sst.time.dt.year.isin(range(1961,2021))) | (ds_sst.time.dt.month.isin([12]) & ds_sst.time.dt.year.isin(range(1960,2020))), drop=True)
# mn_sst = ds_sst['sst'].where((ds_sst.time.dt.month.isin([5,6]) & ds_sst.time.dt.year.isin(range(1961,2021))), drop=True)
# #print(mn_sst)
# mn_sst1 = mn_sst.values.reshape(60,2,89,180)
# lon, lat = ds_sst.lon, ds_sst.lat
# lon1, lat1 = np.meshgrid(lon,lat)
# mn_mean_ = np.mean(mn_sst1, axis=1)
# np_cor, np_p = np.zeros((180,89)), np.zeros((180,89))
# for i in range(180):
#     for j in range(89):
#         dai = mn_mean_[:,j,i]
#         if np.isnan(dai).all( ):
#             np_cor[i, j], np_p[i, j] = np.nan, np.nan
#             continue
#         else:
#             cori, pi1 = pea(dfi2['s'], dai)
#             np_cor[i,j], np_p[i,j] = cori, pi1
# #print(np_p,np.nanmax(np_cor), np.nanmin(np_cor))
# np_cor_ds, np_p_ds = xr.DataArray(np_cor, dims=['lon', 'lat']), xr.DataArray(np_p, dims=['lon', 'lat'])
# # regiosst_P, reginsst_I = mn_sst.where((np_cor_ds > 0.4) & (np_p_ds < 0.05), drop=True), mn_sst.where((np_cor_ds > 0.4) & (np_p_ds < 0.05), drop=True)
# # regiosst_P1, reginsst_I1 = regiosst_P.sel(lat=slice(40,20), lon=slice(120,180)), reginsst_I.sel(lat=slice(10,-10), lon=slice(90,110))
# regiosst_P1, reginsst_I1 = mn_sst.sel(lat=slice(40,20), lon=slice(120,180)), mn_sst.sel(lat=slice(10,-10), lon=slice(90,110))
# #lat14,lon20    31,55
# z1, u1, v1, q1 = xr.open_dataset('6-7hgt.nc'), xr.open_dataset('6-7uwnd.nc'), xr.open_dataset('6-7vwnd.nc'), xr.open_dataset('6-7shum.nc')
# print(q1)
# shp1_ = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/China_shp/province_shp/province.shp')
# z2, u2, v2 = z1['z'].sel(plev=85000, lon=slice(60,160), lat=slice(0,60)), u1['u'].sel(plev=85000, lon=slice(60,160), lat=slice(0,60)), v1['v'].sel(plev=85000, lon=slice(60,160), lat=slice(0,60))
# z3, u3, v3 = z1['z'].sel(plev=50000, lon=slice(60,160), lat=slice(0,60)), u1['u'].sel(plev=50000, lon=slice(60,160), lat=slice(0,60)), v1['v'].sel(plev=50000, lon=slice(60,160), lat=slice(0,60))
# lat2, lon2 = z2.lat[::10], z2.lon[::10]
# lon3, lat3 = np.meshgrid(lon2, lat2)
# lat4, lon4 = z2.lat, z2.lon
# lon5, lat5 = np.meshgrid(lon4, lat4)
# dx, dy = calc.lat_lon_grid_deltas(lon4, lat4)
# div_q = np.zeros((8, 241, 401))#q1.plev.shape[0]
# qu, qv = np.zeros((8, 241, 401)),np.zeros((8, 241, 401))#q1.plev.shape[0]
# tq, tqu, tqv = np.zeros(( q1.yr.shape[0], 241, 401)), np.zeros(( q1.yr.shape[0], 241, 401)), np.zeros(( q1.yr.shape[0], 241, 401))
# # 计算单层散度
# for ind1, yri in enumerate(list(np.arange(1961,2021))):
#     for ind_, i in enumerate(q1.plev.values[:8]):
#         u4, v4, q4 = u1['u'].sel(yr=yri, plev=i, lat=slice(0,60), lon=slice(60,160)), v1['v'].sel(yr=yri, plev=i,lat=slice(0,60), lon=slice(60,160)), q1['q'].sel(yr=yri, plev=i,lat=slice(0,60), lon=slice(60,160))
#         q_u, q_v = u4.values * q4.values / (cons.g * 10 ** (-2)), v4.values * q4.values / (cons.g * 10 ** (-2))  # 单位是 kg/m*hPa*s
#         #print(q_u.shape)
#         qu[0, :, :], qv[0,:,:] = q_u, q_v
#         div_q[0,:,:] = calc.divergence(u=q_u, v=q_v, dx=dx, dy=dy)
#     #tq[ind1,:,:], tqu[ind1,:,:], tqv[ind1,:,:] = div_q, qu, qv
# # 计算整层
#     total_div_qi = np.trapz(div_q[::-1], q1.plev[:8:-1], axis=0) * 10 ** 5  # 单位为10-5kg/(m**2*s)
#     total_ui = np.trapz(qu[::-1], q1.plev[:8:-1], axis=0) / 100
#     total_vi = np.trapz(qv[::-1], q1.plev[:8:-1], axis=0) / 100
#     tq[ind1,:,:], tqu[ind1,:,:], tqv[ind1,:,:] = total_div_qi, total_ui, total_vi
# print(tq.shape, tq)
# print(tqu.shape, tqu)
# print(tqv.shape, tqv)
# np_sstP1, np_sstI1 = np.zeros((60,2,21,61)), np.zeros((60,2,21,21))
# regiosst_P1['yr'], reginsst_I1['yr'] = regiosst_P1.time.dt.year, reginsst_I1.time.dt.year
# P1_yr, I1_yr = regiosst_P1.groupby('yr'), reginsst_I1.groupby('yr')
# print(P1_yr.get_group(2020))
# print(regiosst_P1.shape, reginsst_I1.shape)
# n = 0
# for yri in range(1961,2021):
#     sst_P1, sst_I1 = regiosst_P1.where(regiosst_P1.time.dt.year == yri, drop=True), reginsst_I1.where(reginsst_I1.time.dt.year == yri, drop=True)
#     #print(sst_P1.values.shape, sst_P1.values)
#     np_sstP1[n,:,:,:] = sst_P1.values#.reshape(1,3,14,20)
#     np_sstI1[n, :, :, :] = sst_I1.values#.reshape(1,3,31,55)
#     n += 1
# np_sstP2, np_sstI2 = np.nanmean(np_sstP1, axis=(1,2,3)), np.nanmean(np_sstI1, axis=(1,2,3))
# #print(np_sstI2,np_sstP2)
# resst_l = [np_sstI2]#, np_sstP2]
# for ind2, ssti in enumerate(resst_l):
#     figi, axi = plt.subplots(2,2,figsize=(12,7.5), subplot_kw={'projection': cc.PlateCarree()})
#     for n1 in range(3):
#         z_corri, z_pi = np.zeros((241,401)), np.zeros((241,401))
#         u_corri, u_pi = np.zeros((241,401)), np.zeros((241,401))
#         v_corri, v_pi = np.zeros((241,401)), np.zeros((241,401))
#         q_corri, q_pi = np.zeros((241,401)), np.zeros((241,401))
#         if n1 == 0:
#             for i in range(241):
#                 for j in range(401):
#                     zi, ui, vi = z2[:,i,j], u2[:,i,j], v2[:,i,j]
#                     if np.isnan(zi).any():
#                         z_corri[i,j], z_pi[i,j] = np.nan, np.nan
#                         continue
#                     else:
#                         corri1, p1 = pea(ssti, zi)
#                         if p1 <= 0.05:
#                             z_corri[i, j], z_pi[i, j] = corri1, p1
#                     if np.isnan(ui).any():
#                         u_corri[i,j], u_pi[i,j] = np.nan, np.nan
#                         continue
#                     else:
#                         corri2, p2 = pea(ssti, ui)
#                         #if p2 <= 0.05:
#                         u_corri[i, j], u_pi[i, j] = corri2, p2
#                     if np.isnan(vi).any():
#                         v_corri[i,j], v_pi[i,j] = np.nan, np.nan
#                         continue
#                     else:
#                         corri3, p3 = pea(ssti, vi)
#                         #if p3 <= 0.05:
#                         v_corri[i, j], v_pi[i, j] = corri3, p3
#             print(np.max(z_corri), np.min(z_corri))
#             axi[0,0].set_xticks(np.arange(60,161,20))
#             axi[0,0].set_xticklabels(['60°E','80°E','100°E','120°E','140°E','160°E'])
#             axi[0,0].set_yticks(np.arange(0,61,10))
#             axi[0,0].set_yticklabels(['EQ','10°N','20°N','30°N','40°N','50°N','60°N'])
#             axi[0,0].add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#             axi[0,0].add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#             shp1_.plot(ax=axi[0,0], edgecolor='grey',facecolor='none',alpha=0.5,zorder=2) #shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
#             rect = Rectangle((114,30),7,4, edgecolor='#e50000',facecolor='none',alpha=0.5,zorder=2)#9900fa
#             axi[0,0].add_patch(rect)
#             color = ['steelblue','skyblue','aliceblue','seashell', 'lightsalmon', 'orangered']#['#069af3','#04d9ff','#6dedfd','#c6fcff','#ffffff','#ffd8b1','#ffb16d','#f97306','#ff5b00']
#             lev = [-0.6,-0.4,-0.2,0,0.2,0.4,0.6]
#             qi = axi[0,0].quiver(lon3,lat3,u_corri[::10,::10],v_corri[::10,::10],angles='uv',pivot='tail',zorder=2,scale=20)#scale=180
#             axi[0,0].quiverkey(qi,0.45,0.91,1,label='1',labelpos='S',coordinates='figure',zorder=2)
#             ci = axi[0,0].contourf(lon5,lat5,z_corri,levels=lev, zorder=1,colors=color)
#             #ciu = axi[1, 0].contour(lon5, lat5, u_corri, levels=[0, 0.05], zorder=2, facecolor='none', edgecolor='gold', linewidths=0.5)
#             #civ = axi[1, 0].contour(lon5, lat5, v_corri, levels=[0, 0.05], zorder=2, facecolor='none', edgecolor='gold', linewidths=0.5)
#             cb_posi = figi.add_axes([0.47,0.57,0.01,0.27])
#             cbi = plt.colorbar(ci,cax=cb_posi,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
#             axi[0,0].set_title('(a)', loc='left', fontsize=10)
#         elif n1 == 1:
#             for i in range(241):
#                 for j in range(401):
#                     zi, ui, vi = z3[:,i,j], u3[:,i,j], v3[:,i,j]
#                     if np.isnan(zi).any():
#                         z_corri[i,j], z_pi[i,j] = np.nan, np.nan
#                         continue
#                     else:
#                         corri1, p1 = pea(ssti, zi)
#                         if p1 <= 0.05:
#                             z_corri[i, j], z_pi[i, j] = corri1, p1
#                     if np.isnan(ui).any():
#                         u_corri[i,j], u_pi[i,j] = np.nan, np.nan
#                         continue
#                     else:
#                         corri2, p2 = pea(ssti, ui)
#                         #if p2 <= 0.05:
#                         u_corri[i, j], u_pi[i, j] = corri2, p2
#                     if np.isnan(vi).any():
#                         v_corri[i,j], v_pi[i,j] = np.nan, np.nan
#                         continue
#                     else:
#                         corri3, p3 = pea(ssti, vi)
#                         #if p3 <= 0.05:
#                         v_corri[i, j], v_pi[i, j] = corri3, p3
#             print(np.max(z_corri), np.min(z_corri))
#             axi[0,1].set_xticks(np.arange(60,161,20))
#             axi[0,1].set_xticklabels(['60°E','80°E','100°E','120°E','140°E','160°E'])
#             axi[0,1].set_yticks(np.arange(0,61,10))
#             axi[0,1].set_yticklabels(['EQ','10°N','20°N','30°N','40°N','50°N','60°N'])
#             axi[0,1].add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#             axi[0,1].add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#             shp1_.plot(ax=axi[0,1], edgecolor='grey',facecolor='none',alpha=0.5,zorder=2) #shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
#             rect = Rectangle((114,30),7,4, edgecolor='#e50000',facecolor='none',alpha=0.5,zorder=2)#9900fa
#             axi[0,1].add_patch(rect)
#             color = ['steelblue','skyblue','aliceblue','seashell', 'lightsalmon', 'orangered']#['#069af3','#04d9ff','#6dedfd','#c6fcff','#ffffff','#ffd8b1','#ffb16d','#f97306','#ff5b00']
#             lev = [-0.6,-0.4,-0.2,0,0.2,0.4,0.6]
#             qi = axi[0,1].quiver(lon3,lat3,u_corri[::10,::10],v_corri[::10,::10],angles='uv',pivot='tail',zorder=2,scale=20)#,scale=180
#             axi[0,1].quiverkey(qi,0.88,0.91,1,label='1',labelpos='S',coordinates='figure',zorder=2)
#             ci = axi[0,1].contourf(lon5,lat5,z_corri,levels=lev, zorder=1,colors=color)
#             #ciu = axi[1, 0].contour(lon5, lat5, u_corri, levels=[0, 0.05], zorder=2, facecolor='none', edgecolor='gold', linewidths=0.5)
#             #civ = axi[1, 0].contour(lon5, lat5, v_corri, levels=[0, 0.05], zorder=2, facecolor='none', edgecolor='gold', linewidths=0.5)
#             cb_posi = figi.add_axes([0.91, 0.57, 0.01, 0.27])
#             cbi = plt.colorbar(ci, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1,shrink=0.8)
#             axi[0,1].set_title('(b)', loc='left', fontsize=10)
#         elif n1 == 2:
#             for i in range(241):
#                 for j in range(401):
#                     qi, qui, qvi = tq[:,i,j], tqu[:,i,j], tqv[:,i,j]
#                     if np.isnan(qi).any():
#                         q_corri[i,j], q_pi[i,j] = np.nan, np.nan
#                         continue
#                     else:
#                         corri1, p1 = pea(ssti, qi)
#                         if p1 <= 0.05:
#                             q_corri[i, j], q_pi[i, j] = corri1, p1
#                     if np.isnan(qui).any():
#                         u_corri[i,j], u_pi[i,j] = np.nan, np.nan
#                         continue
#                     else:
#                         corri2, p2 = pea(ssti, qui)
#                         if p2 <= 0.05:
#                             u_corri[i, j], u_pi[i, j] = corri2, p2
#                     if np.isnan(qvi).any():
#                         v_corri[i,j], v_pi[i,j] = np.nan, np.nan
#                         continue
#                     else:
#                         corri3, p3 = pea(ssti, qvi)
#                         #if p3 <= 0.05:
#                         v_corri[i, j], v_pi[i, j] = corri3, p3
#             print(np.max(q_corri), np.min(q_corri))
#             axi[1,0].set_xticks(np.arange(60,161,20))
#             axi[1,0].set_xticklabels(['60°E','80°E','100°E','120°E','140°E','160°E'])
#             axi[1,0].set_yticks(np.arange(0,61,10))
#             axi[1,0].set_yticklabels(['EQ','10°N','20°N','30°N','40°N','50°N','60°N'])
#             axi[1,0].add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
#             axi[1,0].add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
#             shp1_.plot(ax=axi[1,0], edgecolor='grey',facecolor='none',alpha=0.5,zorder=2) #shp2.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.1)
#             rect = Rectangle((114,30),7,4, edgecolor='#e50000',facecolor='none',alpha=0.5,zorder=2)#9900fa
#             axi[1,0].add_patch(rect)
#             color = ['steelblue','skyblue','aliceblue','seashell', 'lightsalmon', 'orangered']#['#069af3','#04d9ff','#6dedfd','#c6fcff','#ffffff','#ffd8b1','#ffb16d','#f97306','#ff5b00']
#             lev = [-0.6,-0.4,-0.2,0,0.2,0.4,0.6]
#             qi = axi[1,0].quiver(lon3,lat3,u_corri[::10,::10],v_corri[::10,::10],angles='uv',pivot='tail',zorder=2,scale=20)#,scale=180
#             axi[1,0].quiverkey(qi,0.45,0.49,1,label='1',labelpos='S',coordinates='figure',zorder=2)
#             ci = axi[1, 0].contourf(lon5, lat5, q_corri, levels=lev, zorder=1, colors=color)
#             #ciu = axi[1, 0].contour(lon5, lat5, u_corri, levels=[0, 0.05], zorder=2, facecolor='none', edgecolor='gold',linewidths=0.5)
#             #civ = axi[1, 0].contour(lon5, lat5, v_corri, levels=[0, 0.05], zorder=2, facecolor='none', edgecolor='gold', linewidths=0.5)
#             cb_posi = figi.add_axes([0.47, 0.15, 0.01, 0.27])
#             cbi = plt.colorbar(ci, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1,shrink=0.8)
#             axi[1,0].set_title('(c)', loc='left', fontsize=10)
#     axi[1,1].axis('off')
#     if ind2 == 1:
#         plt.savefig('sstp21_meiyu(1000-300hPawatervapor).jpg',dpi=500)
#     elif ind2 == 0:
#         plt.savefig('ssti21_meiyu(1000-300hPawatervapor)(early_1mn).jpg', dpi=500)
#     plt.show()
# fig2 = plt.figure(figsize=(8,6))
# ax1 = fig2.add_axes([0.1,0.15,0.8,0.75], projection=cc.PlateCarree(central_longitude=180))
# ax1.set_extent([-180,180,-90,90], crs=cc.PlateCarree(central_longitude=180))
# ax1.set_xticks(np.arange(-180,181,60))
# ax1.set_xticklabels(['0°','60°E','120°E','180°','120°W','60°W','0°'])
# ax1.set_yticks(np.arange(90,-91,-30))
# ax1.set_yticklabels(['90°N','60°N','30°N','EQ','30°S','60°S','90°S'])
# #ax1.add_feature(cf.COASTLINE, color='white',edgecolor='black',alpha=0.5)
# ax1.add_feature(cf.LAND,facecolor='none',edgecolor='black')
# lev1 = [-0.6,-0.4,-0.2,0,0.2,0.4,0.6]
# color1 = ['steelblue','skyblue','aliceblue','seashell', 'lightsalmon', 'orangered']
# ci = ax1.contourf(lon1, lat1, np_cor.T, transform=cc.PlateCarree(),colors=color1,levels=lev1)
# ci2 = ax1.contourf(lon1, lat1, np_p.T, transform=cc.PlateCarree(),colors='none',levels=[0,0.05],zorder=1, hatches=['...'],linewidths=0.6)
# cb_poi = fig2.add_axes([0.15,0.15,0.7,0.02])
# cbi = plt.colorbar(ci,cax=cb_poi,extend='neither',orientation='horizontal')
# plt.savefig(r'D:\pythonProject5\NJ_Storm\补充修改内容\pre_sst_meiyu.jpg', dpi=500)
# plt.show()

# baseline_ = np.mean(mn_mean_, axis=0)
# mn_ano_ = mn_mean_ - baseline_
# event_sstano = np.zeros((13,180,360))
# yr_l = [1962,1969,1972,1987,1991,1999,2002,2007,2010,2012,2013,2016,2020]
# for ind1, i1 in enumerate(yr_l):
#     i11 = i1 - 1961
#     event_sstano[ind1,:,:] = mn_ano_[i11,:,:]
# event_sstano1 = np.mean(event_sstano, axis=0)
# #print(np.nanmax(event_sstano1), np.nanmin(event_sstano1))
# levi = [-0.6,-0.4,-0.2,0,0.2,0.4,0.6]
# #coli = []
# fig1 = plt.figure(figsize=(8,6))
# axi = fig1.add_axes([0.1,0.15,0.8,0.75], projection=cc.PlateCarree(central_longitude=180))
# axi.set_extent([-180,180,-90,90], crs=cc.PlateCarree(central_longitude=180))
# axi.set_xticks(np.arange(-180,181,60))
# axi.set_xticklabels(['0°','60°E','120°E','180°','120°W','60°W','0°'])
# axi.set_yticks(np.arange(90,-91,-30))
# axi.set_yticklabels(['90°N','60°N','30°N','EQ','30°S','60°S','90°S'])
# # axi.add_feature(cf.COASTLINE, edgecolor='grey',alpha=0.5)
# # axi.add_feature(cf.BORDERS,edgecolor='grey',alpha=0.5)
# ci = axi.contourf(lon1, lat1, event_sstano1, transform=cc.PlateCarree(),cmap='coolwarm',levels=levi)
# cb_poi = fig1.add_axes([0.15,0.15,0.7,0.02])
# cbi = plt.colorbar(ci,cax=cb_poi,extend='neither',orientation='horizontal')
# plt.savefig(r'D:\FD\sst_ano1.png',dpi=500)
# plt.show()