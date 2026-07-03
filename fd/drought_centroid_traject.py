# -*- coding：utf-8 -*-
import xarray as xr
import numpy as np
import pandas as pd
import os
import calendar
from scipy import stats
from sklearn.preprocessing import StandardScaler,RobustScaler
import geopandas as gpd
from shapely import Point,Polygon
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
import alphashape
from scipy.interpolate import interpolate
from shapely.geometry import MultiPoint
from scipy.stats import spearmanr, pearsonr
import cartopy.crs as crs
import cartopy.feature as cf
from shapely.geometry import box
import ast
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from collections import Counter
import os
os.environ['NUMBA_DISABLE_JIT'] = '1'  # 禁用Numba JIT编译
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import Rectangle
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter
import math
import seaborn as sns
from func_to_process_droughtcharacter0816 import dbscan_param, calc_Moran_Iindex, event_start_end_month, calc_Getis_ordGistar, draw_hot_coldspot, mauual_cal_Getis_ordGistar

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']

# fd_high_l = [10, 15, 1447, 1553, 1637, 1971, 3997, 4784, 4981, 5186, 5850, 6037, 6402, 7120, 7125, 7140, 7951, 9640, 9947, 10456, 12371, 13198, 13935, 15138, 15709, 17165, 17706, 18569,
#         18900, 19470, 19811, 20467, 21330, 21840, 23308, 24780, 25785, 26460, 26908, 27880, 28700, 28797, 28829, 29521, 29557, 29931, 31293, 33993, 34528, 35394, 36035, 36126,
#         36131, 36783, 36964, 37555, 37891, 42626, 42768, 43487, 43527, 44119, 44915, 46838, 47753, 48502, 50402, 50441, 50655, 50747, 52094, 53759, 55134, 55907, 56112, 56664,
#         58448, 60096, 60237, 60324, 60327, 60492, 60543, 61235, 61434, 61763, 62112, 62481, 62998, 63192, 63343, 66406, 66460, 66504, 69365, 70087, 71215, 71257, 71901, 71905,
#         72834, 72889, 73287, 73647, 73862, 74221, 74284, 76332, 78166, 78352, 78873, 78914, 79082, 79555, 87132, 88380, 92782, 93315, 94045, 95183, 97487, 100770, 101083,
#         107288, 110504, 111252, 111713, 111832, 113471, 113955, 114388, 114556, 118526, 119256, 120401, 121121, 123003, 123690, 124419, 126114, 126477, 129688, 134284, 134829]

fd_event = pd.read_csv(r'D:\FD\fd_3d改仅用长江上游shp内的格点_917.csv',index_col=0)
sd_event = pd.read_csv(r'D:\FD\sd_3d改仅用长江上游shp内的格点_917.csv',index_col=0)
sm_ = xr.open_dataset(r'D:\FD\data_\1979_per_alltime.nc')
#sm_1 = xr.open_dataset(r'D:\FD\data_\sm_1m_79dayper.nc')
la_f, la_s = np.unique(fd_event['label'].values), np.unique(sd_event['label'].values)
shp_ = gpd.read_file(r'D:\FD\data_\Ytz_upper\Ytz_up.shp')
ytz_ = gpd.read_file(r'D:\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp')#
ytz_ = ytz_.to_crs(epsg=4326)
pro_ = gpd.read_file(r'D:\FD\data_\China_shp\province_shp\province.shp')
lat1, lon1 = sm_.lat, sm_.lon
def cal_event(l,df):
    l1, l2 = [], []
    for i in l:
        ri = df[df['label'] == i]
        if len(set(ri['grid1'])) > 1:
            l1.append(i)
    for i1 in l1:
        p_l = 0
        row = df[df['label'] == i1]
        lengthi = row['length'].values[0]
        for i2, r_i in row.iterrows():
            cxi, cyi = r_i['centroid_x'], r_i['centroid_y']
            pi_gdf = gpd.GeoDataFrame(geometry=[Point(cxi, cyi)], crs="EPSG:4326")#"EPSG:4326")
            pi_crs = pi_gdf.to_crs(shp_.crs)
            if shp_['geometry'].contains(pi_crs).any():
                #print(pi_crs)
                p_l += 1
        if p_l / lengthi >= 0.5:
            l2.append(i1)
    return l2

# # fd_l1, sd_l1 = pd.read_excel(r'D:\FD\sd_label.xlsx', sheet_name=1,header=None), pd.read_excel(r'D:\FD\sd_label.xlsx', sheet_name=0,header=None)
# #fd_l, sd_l = cal_event(la_f, fd_event), cal_event(la_s, sd_event)#fd_l1.iloc[:,0].tolist(), sd_l1.iloc[:,0].tolist()
# #print(sm_1['sm'].values)
# #label centroidpoint geopandas(crs same as shp) fig one by one
# def centrajec_draw(ax,df,l,n, flag1=0,flag=1, **kwargs):
#     for axi in ax:
#         axi.set_extent([88, 114, 22, 38],crs=crs.PlateCarree())#20 85 40 115
#         axi.set_xticks(np.arange(90, 115, 5))
#         axi.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'], fontname='Times New Roman', fontsize=8)
#         axi.set_yticks(np.arange(25, 39, 5))
#         axi.set_yticklabels(['25°N', '30°N', '35°N'],fontname='Times New Roman',fontsize=8)
#         shp1_feature = cf.ShapelyFeature(ytz_.geometry, crs.PlateCarree(), edgecolor='#978a84', facecolor='none', alpha=0.8,zorder=0)
#         axi.add_feature(shp1_feature)
#         shp2_feature = cf.ShapelyFeature(pro_.geometry, crs.PlateCarree(), edgecolor='lightgrey', facecolor='none', alpha=0.5,zorder=0)
#         axi.add_feature(shp2_feature)
#
#     ax[1].set_title('(b)', loc='left', fontsize=8)
#     ax[0].set_title('(a)', loc='left', fontsize=8)
#     #ax.set_title(ti, loc='left', fontsize=8)
#     a_l, x_l1, y_l1, p_l= [], [], [], []
#     p_l1, tg_l1, inten_l1 = [], [], []
#     for ind_, ri in enumerate(l):
#         rowi = df[df['label']==ri]
#         x_l, y_l = rowi['centroid_x'].values, rowi['centroid_y'].values
#         tg_l, intan_l = rowi['total_grid'].values, rowi['intensity'].values
#         #print(x_l)
#         for ind2,(xi, yi) in enumerate(zip(x_l,y_l)):
#             if np.isnan(xi).any():
#                 g_l, g_l1 = [], []
#                 girdi = rowi['grid1'].values[ind2]
#                 g1 = girdi.replace(', ',',')
#                 g2 = ast.literal_eval(g1)
#                 for i in g2:
#                     for i2 in i:
#                         if isinstance(i2, list):
#                             g_l.append(i2)
#                         else:
#                             g_l.append(i)
#                             continue
#                     for g_li in g_l:
#                         if g_li not in g_l1:
#                             g_l1.append(g_li)
#                 x1, y1 = np.mean(list(lon1[g3[1]] for g3 in g_l1)), np.mean(list(lat1[g3[0]] for g3 in g_l1))
#                 x_l, y_l = np.delete(x_l, ind2), np.delete(y_l, ind2)
#                 x_l, y_l = np.insert(x_l,ind2,x1), np.insert(y_l,ind2,y1)
#                     #x_l.insert(ind2, x1), y_l.insert(ind2, y1)
#         #print(x_l)
#         # x_l1 += x_l
#         # y_l1 += y_l
#         if flag1 == 0:
#             p_l += [Point(x1,y1) for (x1, y1) in zip(x_l, y_l)]
#             p_l1 += [(x1,y1) for (x1, y1) in zip(x_l, y_l)]
#             tg_l1 += [_ for _ in tg_l]
#             gdf_pl = gpd.GeoDataFrame(geometry=p_l)
#             gdf_pl.crs = 'EPSG:4326'
#             if n == 0:
#                 ax[0].scatter(x_l, y_l,s=0.5, color='#ffb7ce')
#             elif n == 1:
#                 ax[0].scatter(x_l, y_l, s=0.5, color='steelblue')
#         elif flag1 == 1:#干旱面积最大时的质心
#             max_ind_ = np.argmax(tg_l)
#             p_l += [Point(x_l[max_ind_], y_l[max_ind_])]
#             p_l1 += [(x_l[max_ind_], y_l[max_ind_])]
#             tg_l1 += [tg_l[max_ind_]]
#             gdf_pl = gpd.GeoDataFrame(geometry=p_l)
#             gdf_pl.crs = 'EPSG:4326'
#             if n == 0:
#                 ax[0].scatter(x_l[max_ind_], y_l[max_ind_],s=0.5, color='#ffb7ce')
#             elif n == 1:
#                 ax[0].scatter(x_l[max_ind_], y_l[max_ind_], s=0.5, color='steelblue')
#         elif flag1 == 2:#干旱烈度最大时质心
#             max_ind_ = np.argmax(intan_l)
#             p_l += [Point(x_l[max_ind_], y_l[max_ind_])]
#             p_l1 += [(x_l[max_ind_], y_l[max_ind_])]
#             inten_l1 += [intan_l[max_ind_]]
#             gdf_pl = gpd.GeoDataFrame(geometry=p_l)
#             gdf_pl.crs = 'EPSG:4326'
#             if n == 0:
#                 ax[0].scatter(x_l[max_ind_], y_l[max_ind_],s=0.5, color='#ffb7ce')
#             elif n == 1:
#                 ax[0].scatter(x_l[max_ind_], y_l[max_ind_], s=0.5, color='steelblue')
#         elif flag1 == 3: #同flag1=1时，取每一候的值，但将此侯面积与烈度标准化后加权合并
#             p_l += [Point(x1, y1) for (x1, y1) in zip(x_l, y_l)]
#             p_l1 += [(x1, y1) for (x1, y1) in zip(x_l, y_l)]
#             tg_l1 += [_ for _ in tg_l]
#             inten_l1 += [_ for _ in intan_l]
#             gdf_pl = gpd.GeoDataFrame(geometry=p_l)
#             gdf_pl.crs = 'EPSG:4326'
#             if n == 0:
#                 ax[0].scatter(x_l, y_l, s=0.5, color='#ffb7ce')
#             elif n == 1:
#                 ax[0].scatter(x_l, y_l, s=0.5, color='steelblue')
#         ###判断质心是否在shp内，现不需要
#         # gdfi = gpd.GeoDataFrame(geometry=[Point(xi2, yi2) for (xi2, yi2) in zip(x_l, y_l)], crs="EPSG:4326")
#         # for ind3, i3 in enumerate(gdfi.geometry):
#         #
#         #     p_l.append(i3)
#         #     if 0 < ind3 < len(gdfi.geometry):
#         #
#         #         dx3, dy3 = i3.x - gdfi.geometry[ind3-1].x, i3.y - gdfi.geometry[ind3-1].y
#         #         arrow_len3, angl3 = np.sqrt(dx3 ** 2 + dy3 ** 2), np.arctan2(dy3, dx3)
#         #         a_l.append(angl3), x_l1.append(dx3), y_l1.append(dy3)
#         #
#         # #pi_crs = gdfi.to_crs(ytz_.crs)
#         # # 筛选出位于边界内的质心
#         # inside_centroids = [centroid for centroid in gdfi.geometry if any(centroid.within(geom) for geom in ytz_.geometry)]
#         # #print(len(inside_centroids))
#         # for i2 in range(len(inside_centroids)):
#         #     if n == 0:
#         #         ax[0].scatter(inside_centroids[i2].x, inside_centroids[i2].y,s=0.5, color='#ffb7ce')
#         #     elif n == 1:
#         #         ax[0].scatter(inside_centroids[i2].x, inside_centroids[i2].y, s=0.5, color='steelblue')
#                 # if 0< i2 < len(inside_centroids):
#                 #         dx, dy = inside_centroids[i2-1].x-inside_centroids[i2].x,inside_centroids[i2-1].y-inside_centroids[i2].y
#                 #         arrow_leni = np.sqrt(dx**2+dy**2)
#
#         #                 #print(arrow_leni)
#         #                 #if 0.25<= arrow_leni < 0.5:
#         #                 #'darkorange'
#         #                     #ax.quiver(inside_centroids[i2 - 1].x, inside_centroids[i2 - 1].y, dx, dy, angles='xy', scale_units='xy', scale=1.5,color='k',alpha=0.8)
#         #             # if 0.5<=arrow_leni <1:
#         #             #         #ax.scatter(inside_centroids[i2-1].x, inside_centroids[i2-1].y, marker='o', color='red', s=1)width=0.01,headwidth=0.5,headlength=0.8,
#         #             #         ax.scatter(inside_centroids[i2].x, inside_centroids[i2].y, marker='o', color='red', s=1)
#         #             #         ax.quiver(inside_centroids[i2 - 1].x, inside_centroids[i2 - 1].y, dx, dy, angles='xy', scale_units='xy', width=0.005,scale=2.5,color='k',alpha=0.8)
#         #             # if 1<= arrow_leni <2:
#         #             #         #ax.scatter(inside_centroids[i2-1].x, inside_centroids[i2-1].y, marker='o', color='red', s=1)
#         #             #         ax.scatter(inside_centroids[i2].x, inside_centroids[i2].y, marker='o', color='red', s=1)
#         #             #         ax.quiver(inside_centroids[i2 - 1].x, inside_centroids[i2 - 1].y, dx, dy, angles='xy', scale_units='xy', scale=5,color='k',alpha=0.8)
#         #             # if 2<= arrow_leni <= 4:
#         #             #         #ax.scatter(inside_centroids[i2-1].x, inside_centroids[i2-1].y, marker='o', color='red', s=1)
#         #             #         ax.scatter(inside_centroids[i2].x, inside_centroids[i2].y, marker='o', color='red', s=1)
#         #             #         ax.quiver(inside_centroids[i2 - 1].x, inside_centroids[i2 - 1].y, dx, dy, angles='xy',scale_units='xy', scale=10, color='k',alpha=0.8)
#         #             # if 4 <= arrow_leni :
#         #             #         # ax.scatter(inside_centroids[i2-1].x, inside_centroids[i2-1].y, marker='o', color='red', s=1)
#         #             #         ax.scatter(inside_centroids[i2].x, inside_centroids[i2].y, marker='o', color='red', s=1)
#         #             #         ax.quiver(inside_centroids[i2 - 1].x, inside_centroids[i2 - 1].y, dx, dy, angles='xy',scale_units='xy', scale=20, color='k', alpha=0.8)
#         #             # ax.annotate('', xy=(inside_centroids[i2].x,inside_centroids[i2].y),xytext=(inside_centroids[i2-1].x,inside_centroids[i2-1].y),
#         #             #             arrowprops={'facecolor':'k','edgecolor':'k','arrowstyle':'->','lw':0.5,'mutation_scale':5,'alpha':0.7},zorder=3)
#         #             #ax.quiver(inside_centroids[i2-1].x,inside_centroids[i2-1].y,dx,dy,angles='xy',scale_units='xy',scale=10,color='k')
#         #
#         #                 # if arrow_leni >= 0.5:
#         #                 #         arrowi = FancyArrowPatch((inside_centroids[i2-1].x,inside_centroids[i2-1].y),(inside_centroids[i2].x,inside_centroids[i2].y),
#         #                 #                                          arrowstyle='-|>',mutation_scale=8,linewidth=1,color='k')#np.sqrt(dx**2+dy**2)  inside_centroids[i2-1].x+0.1*dx,inside_centroids[i2-1].y+0.1*dy
#         #                 #         ax.add_patch(arrowi)
#         #                 ax.scatter(inside_centroids[i2].x, inside_centroids[i2].y, marker='o', color=ci, s=1)
#         #                 # if 1 <= arrow_leni :
#         #                 #     ax.quiver(inside_centroids[i2 - 1].x, inside_centroids[i2 - 1].y, dx, dy, angles='xy', scale_units='xy', scale=10,color='k',alpha=0.8)
#         #                 #ax.scatter(inside_centroids[i2-1].x, inside_centroids[i2-1].y, marker='o', color=ci, s=2)
#         #                 # if 0.1<=arrow_leni<1:
#         #                 #         arrowi = FancyArrowPatch((inside_centroids[i2 - 1].x , inside_centroids[i2 - 1].y ),(inside_centroids[i2 ].x , inside_centroids[i2 ].y ),
#         #                 #                 arrowstyle='-|>', mutation_scale=3, linewidth=0, color='k',lw=1)  #
#         #                 #         ax.add_patch(arrowi)
#
#     if flag == 1:#画聚类图
#         albers_china_wkt = """
#         PROJCS["China_Albers_Equal_Area_Conic",
#             GEOGCS["GCS_WGS_1984",
#                 DATUM["D_WGS_1984",
#                     SPHEROID["WGS_1984",6378137,298.257223563]],
#                 PRIMEM["Greenwich",0],
#                 UNIT["Degree",0.017453292519943295]],
#             PROJECTION["Albers_Conic_Equal_Area"],
#             PARAMETER["False_Easting",0],
#             PARAMETER["False_Northing",0],
#             PARAMETER["longitude_of_center",105],
#             PARAMETER["Standard_Parallel_1",25],
#             PARAMETER["Standard_Parallel_2",47],
#             PARAMETER["latitude_of_center",0],
#             UNIT["Meter",1]]
#         """
#         gdf_p_projected = gdf_pl.to_crs(albers_china_wkt)
#         inten_arr, tg_arr = np.array(inten_l1).reshape(-1,1), np.array(tg_l1).reshape(-1,1)
#         cen_pi = np.array([[p.x, p.y] for p in p_l])
#         cen_pi1 = np.array(list(zip(gdf_p_projected.geometry.x, gdf_p_projected.geometry.y)))
#         cen_tg_ = np.column_stack([cen_pi1, tg_arr])
#         s_ = StandardScaler()
#         cen_tg_s_ = s_.fit_transform(cen_tg_)
#         if n == 1:
#             best_minpts, best_eps, si_score, _ = dbscan_param(cen_tg_s_, eps=np.arange(0.01, 1.01, 0.05), mipts=np.arange(3,21,1))
#             cen_db = DBSCAN(eps=best_eps, min_samples=best_minpts)
#             #cen_db, dir_db = DBSCAN(eps=0.14, min_samples=4), DBSCAN(eps=1, min_samples=2)#eps=0.15, min_samples=2
#         elif n == 0:
#             best_minpts, best_eps, si_score, _ = dbscan_param(cen_tg_s_, eps=np.arange(0.01, 1.01, 0.05),mipts=np.arange(3, 21, 1))
#             cen_db = DBSCAN(eps=best_eps, min_samples=best_minpts)
#             #cen_db, dir_db = DBSCAN(eps=0.15, min_samples=2), DBSCAN(eps=1, min_samples=2)  # eps=0.15, min_samples=2
#         cen_la = cen_db.fit_predict(cen_tg_s_)
#         #cen_la, dir_la = cen_db.fit_predict(cen_pi), dir_db.fit_predict(a_re)
#         cen_score = silhouette_score(cen_tg_s_, cen_la)
#         #cen_score, dir_score = silhouette_score(cen_pi, cen_la), silhouette_score(a_re, dir_la)
#         la_count = Counter(cen_la)
#         print(len(la_count),la_count, cen_score)
#         top_la = [lai for lai in la_count if lai != -1]#[lai for lai, cots in la_count.most_common(10) if lai != -1]
#         #print(top_la)
#         # for ai in cen_la:
#         #     if ai != 0:
#         #         print(ai)
#         # 颜色映射
#         unique_centroid_labels = set(cen_la)
#         if n == 0:
#             colors_centroid = plt.cm.jet(np.linspace(0, 1, len(unique_centroid_labels)))
#         elif n == 1:
#             colors_centroid = plt.cm.viridis(np.linspace(0, 1, len(unique_centroid_labels)))
#         centroid_colors = [colors_centroid[label] if label != -1 else 'gray' for label in cen_la]
#         #print(cen_la, unique_centroid_labels, colors_centroid)
#         # unique_direction_labels = set(dir_la)
#         # colors_direction = plt.cm.viridis(np.linspace(0, 1, len(unique_direction_labels)))
#         # direction_colors = [colors_direction[label] if label != -1 else 'gray' for label in dir_la]
#         # 画质心点，按质心聚类分类
#         for i in range(len(p_l)):
#
#             if cen_la[i] in top_la:
#                 if any(p_l[i].within(geom) for geom in ytz_.geometry):
#                     colori = colors_centroid[cen_la[i]] if cen_la[i] != -1 else 'gray'
#                     if n == 1:
#                         s1 = ax[1].scatter(p_l[i].x, p_l[i].y, color='steelblue', s=0.5, marker='o', label=f"Centroid Cluster {cen_la[i]}" if i == 0 else "")
#                     elif n == 0:
#                         s1 = ax[1].scatter(p_l[i].x, p_l[i].y, color='#ffb7ce', s=0.5, marker='o', label=f"Centroid Cluster {cen_la[i]}" if i == 0 else "")
#                 #ax.legend()
#             #for i4 in l_l:
#             #if 0 < i < len(p_l):
#         # 画箭头，按方向聚类分类
#         # for i in range(len(a_l)):
#         #     ind4 = next((i4 for i4, num in enumerate(l_l) if num > i+1), -1)
#         #     # 计算箭头方向
#         #     dx = x_l1[i]#np.cos(np.radians(theta[i])) * 0.5  # X 方向分量
#         #     dy = y_l1[i]#np.sin(np.radians(theta[i])) * 0.5  # Y 方向分量
#         #     colori = colors_direction[dir_la[i]] if dir_la[i] != -1 else 'gray'
#         #     ax.quiver(p_l[i+ind4].x, p_l[i+ind4].y, dx, dy, color=colori, angles='xy', scale_units='xy', scale=1, width=0.005)
#
#     elif flag == 2:###计算Moran&hot spot,cold spot
#         #增加投影才能计算空间及距离
#         # 或者使用WKT格式
#         albers_china_wkt = """
#         PROJCS["China_Albers_Equal_Area_Conic",
#             GEOGCS["GCS_WGS_1984",
#                 DATUM["D_WGS_1984",
#                     SPHEROID["WGS_1984",6378137,298.257223563]],
#                 PRIMEM["Greenwich",0],
#                 UNIT["Degree",0.017453292519943295]],
#             PROJECTION["Albers_Conic_Equal_Area"],
#             PARAMETER["False_Easting",0],
#             PARAMETER["False_Northing",0],
#             PARAMETER["longitude_of_center",105],
#             PARAMETER["Standard_Parallel_1",25],
#             PARAMETER["Standard_Parallel_2",47],
#             PARAMETER["latitude_of_center",0],
#             UNIT["Meter",1]]
#         """
#         gdf_p_projected = gdf_pl.to_crs(albers_china_wkt)
#         #Global Moran'I index
#         # moran_l = []
#         # for ki in range(2,21):
#         #     #通过Moran指数判断其是否具有聚类或分散或没有空间分布特征
#         #     morani, moranp, moranz = calc_Moran_Iindex(gdf_p_projected, tg_l1, ki)
#         #     moran_l.append([morani, moranp, moranp])
#         #     print(morani, moranp, moranz)
#         #冷点、热点区域
#         if flag1 == 0 or flag1 == 1:
#             getis_star, param_of_getis_ = mauual_cal_Getis_ordGistar(tg_l1, gdf_p_projected, threshold=kwargs.get('thre'))
#         elif flag1 == 2:
#             getis_star, param_of_getis_ = mauual_cal_Getis_ordGistar(inten_l1, gdf_p_projected, threshold=kwargs.get('thre'))
#         elif flag1 == 3:
#             s_ = StandardScaler()
#             tg_s_, inten_s_ = s_.fit_transform(np.array(tg_l1).reshape(-1,1)), s_.fit_transform(np.array(inten_l1).reshape(-1,1))
#             sum_l1 = (tg_s_ + inten_s_) / 2
#             getis_star, param_of_getis_ = mauual_cal_Getis_ordGistar(sum_l1, gdf_p_projected,threshold=kwargs.get('thre'))
#         if n == 1:
#             with open(r'D:\FD\pic\3dfd_hotspot_spalmatrix_取面积和烈度综合threshold0826.txt', 'a', encoding='utf-8') as f:
#                 f.write('distance_%s\n'%(str(kwargs.get('thre'))))
#                 f.writelines(str(param_of_getis_)+'\n')
#             draw_hot_coldspot(p_l1, getis_star, ax[1], symbol=0)
#         elif n == 0:
#             with open(r'D:\FD\pic\3dsd_hotspot_spalmatrix_取面积和烈度综合threshold0826.txt', 'a', encoding='utf-8') as f:
#                 f.write('distance_%s\n'%(str(kwargs.get('thre'))))
#                 f.writelines(str(param_of_getis_)+'\n')
#             draw_hot_coldspot(p_l1, getis_star, ax[1])
# la_f_grow, la_s_grow = event_start_end_month(fd_event, la_f, 4, 9, 1, [_ for _ in range(1979, 2024)]), event_start_end_month(sd_event, la_s, 4, 9, 1, [_ for _ in range(1979, 2024)])
# # fig,ax = plt.subplots(2,1, figsize=(10,8.5),subplot_kw={'projection': crs.PlateCarree()})
# # centrajec_draw(ax, fd_event, la_f, n=0, flag1=1, flag=1)
# # centrajec_draw(ax, sd_event, la_s, n=1, flag1=1, flag=1)
# # plt.savefig(r'D:\FD\pic\3fsd_centraject仅长江上游流域(取最大干旱面积聚类).jpg',dpi=300)
# thre_l = [_ for _ in range(1000, 5001, 1000)] + [_ for _ in range(10000, 50001, 10000)]#直线距离，单位米 + [_ for _ in range(100000,500001,100000)]#经纬度点[0.01,0.02,0.05] + [0.1,0.2,0.3,0.5,0.8] + [_ for _ in np.arange(1,10.1,0.5)]
# for threi in thre_l:
#     fig,ax = plt.subplots(2,1, figsize=(10,8.5),subplot_kw={'projection': crs.PlateCarree()})
#     centrajec_draw(ax, fd_event, la_f,n=0, flag1=3, flag=2, thre=threi)
#     centrajec_draw(ax, sd_event, la_s,n= 1, flag1=3, flag=2, thre=threi)
#     plt.savefig(r'D:\FD\pic\干旱特征\干旱质心\3fsd_centraject_仅长江上游流域(取面积和烈度综合hotspot)(矩阵距离%s).jpg'%(str(threi)),dpi=300)
#     #plt.show()


# # fig1, ax1 = plt.subplots(2,2,figsize=(10,8))
# # ax1[0, 0].set_xticks([])  # 关闭x轴刻度线
# # ax1[0, 0].set_yticks([])  # 关闭y轴刻度线
# fig1 = plt.figure(figsize=(10,8))
# #def cen_draw(df,l1,fig,min_lon,max_lon,min_lat,max_lat):
# for i in range(4):
#         if i == 0:
#                 ri = fd_event[fd_event['label'] == 129322]
#                 x_l, y_l = ri['centroid_x'].values, ri['centroid_y'].values
#                 #gdf_focus = ytz_.cx[min_lon:max_lon, min_lat:max_lat]
#                 ax = fig1.add_axes([0.07,0.48,0.3,0.3],projection=crs.PlateCarree())
#                 gdf_focus = ytz_.clip(box(103.7, 31, 104.5, 31.8))#104-1, 31-1, 104.5+1, 31.5+1
#                 # box_ = box(min_lon-1, min_lat-1, max_lon+1, max_lat+1)
#                 # gdf_focus = ytz_[ytz_.geometry.intersects(box_)]
#                 clip_bounds = gpd.GeoSeries([box(103.7, 31, 104.5, 31.8)], crs=ytz_.crs)
#                 gdf_focus.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=0.5,alpha=0.8)
#                 clip_bounds.plot(ax=ax,edgecolor='black',facecolor='none',linewidth=1,linestyle='--')
#                 for ind2,(xi, yi) in enumerate(zip(x_l,y_l)):
#                         if np.isnan(xi).any():
#                                 girdi = ri['grid1'].values[ind2]
#                                 g1 = girdi.replace(', ',',')
#                                 g2 = ast.literal_eval(g1)
#                                 x1, y1 = np.mean(list(lon1[g3[1]] for g3 in g2)), np.mean(list(lon1[g3[1]] for g3 in g2))
#                                 np.insert(x_l,ind2,x1), np.insert(y_l,ind2,y1)
#                                 #x_l.insert(ind2, x1), y_l.insert(ind2, y1)
#                 gdfi = gpd.GeoDataFrame(geometry=[Point(xi2, yi2) for (xi2, yi2) in zip(x_l, y_l)], crs="EPSG:4326")
#                 for pi in gdfi.geometry:
#                         print(pi)
#                         ax.scatter(pi.x, pi.y, marker='o',color='darkorange', s=5)
#                 # buffer_c = gdfi.geometry.buffer(0.01)
#                 # buffer_c.plot(ax=ax, color='red', alpha=0.3, edgecolor='red')
#                 for i in range(1,len(gdfi.geometry)):
#                         dx, dy = gdfi.geometry[i].x - gdfi.geometry[i-1].x, gdfi.geometry[i].y - gdfi.geometry[i-1].y
#                         arri = np.sqrt(dx**2+dy**2)
#                         #print(arri)
#                         arrowi = FancyArrowPatch((gdfi.geometry[i - 1].x+0.2*dx, gdfi.geometry[i - 1].y+0.2*dy), (gdfi.geometry[i].x-0.2*dx, gdfi.geometry[i].y-0.2*dy),
#                                                         arrowstyle='-|>', mutation_scale=5, linewidth=0, color='k',lw=1)
#                         ax.add_patch(arrowi)
#                 insert_ = fig1.add_axes([0.118,0.472,0.08,0.08])#右下角0.118,0.472,0.08,0.08
#                 ytz_.plot(ax=insert_,edgecolor='black',facecolor='none',linewidth=0.5,alpha=0.5)
#                 box_ = Rectangle((103.7,31),0.8, 0.8,linewidth=0.5,edgecolor='red',facecolor='none')
#                 insert_.add_patch(box_)
#                 insert_.set_xticks([])
#                 insert_.set_yticks([])
#                 ax.set_extent([103.7, 104.5, 31,  31.8], crs=crs.PlateCarree())
#                 #ax.set_aspect('auto')
#                 ax.set_xticks([103.7,104,104.5])#103,103.5,104,104.5,105,105.5
#                 ax.set_xticklabels(['103.7°E', '104°E', '104.5°E'], fontname='Times New Roman', fontsize=8)#'103°E', '103.5°E', '104°E', '104.5°E', '105°E','105.5°E'
#                 ax.set_yticks([31,31.4,31.8])#30,30.5,31,31.5,32,32.5
#                 ax.set_yticklabels(['31°N','31.4°N', '31.8°N'], fontname='Times New Roman', fontsize=8)#'30°N', '30.5°N', '31°N','31.5°N', '32°N', '32.5°N'
#                 ax.set_title('(a)',fontsize=10,loc='left')
#         elif i == 1:
#                 l1 = []
#                 ax1 = fig1.add_axes([0.4,0.48,0.4,0.3])
#                 ri = fd_event[fd_event['label'] == 89902]
#                 #print((ri['intensity'].values))
#                 si = ri['start_'].values[0]
#                 time_range = pd.date_range(start='2009-02-08',end='2009-02-28', freq='D')
#                 for i1 in range(4):#gi in ri['grid1'].values:
#                         g1 = ri['grid1'].values[i1].replace(', ',',')
#                         g2 = ast.literal_eval(g1)
#                         print(g2)
#                         g_l, g_l1 = [] ,[]
#                         for i in g2:
#                             for i2 in i:
#                                 if isinstance(i2, list):
#                                     g_l.append(i2)
#                                 else:
#                                     g_l.append(i)
#                                     continue
#                         for g_li in g_l:
#                             if g_li not in g_l1:
#                                 g_l1.append(g_li)
#                         print(g_l1)
#                         npi = np.zeros((len(g_l1),5))
#                         for i2, g2i in enumerate(g_l1):
#                                 #print(lat1[g2i[0]], lon1[g2i[1]])
#                                 sm_11 = sm_1['sm'].sel(lat=lat1[g2i[0]], lon=lon1[g2i[1]], year=2009,day=slice(40+i1*5, 40+4+i1*5)).values
#                                 npi[i2,:] = sm_11
#                         smi = np.nanmean(npi,axis=0)#sm_11.mean(dim=('lon','lat'))
#                         l1 += list(smi)
#                 #print(l1)
#                 data_series1 = pd.Series(l1)
#                 #smooth_c = data_series1.rolling(window=3).mean()
#                 smooth_c = gaussian_filter(data_series1, sigma=1)#savgol_filter(data_series1, window_length=5,polyorder=2)
#                 #print(smooth_c)
#                 ax1.plot(np.arange(0,20,1), smooth_c, color='black')
#                 ax1.axhline(y=20, color='red' )
#                 ax1.axhline(y=40, color='orange')
#                 ax1.axvline(x=5, color='black', linewidth=0.5, linestyle='--')
#                 ax1.axvline(x=0, color='black', linewidth=0.5, linestyle='--')
#                 ax1.axvline(x=19, color='black', linewidth=0.5, linestyle='--')
#                 ax1.annotate('', xy=(5,5), xytext=(0,5), arrowprops=dict(facecolor='black', arrowstyle = '<|-|>'))
#                 ax1.text(0,2.5, 'onset', ha='center', fontsize=10)
#                 ax1.annotate('', xy=(19, 5), xytext=(5, 5), arrowprops=dict(facecolor='black', arrowstyle='<|-|>'))
#                 ax1.text(10, 2.5, 'recovery', ha='center', fontsize=10)
#
#                 ax1.set_xticks([i3*5 for i3 in range(5)])#
#                 xlabel = [time_range[i3*5].strftime('%Y-%m-%d') if i3 == 0 else time_range[i3*5].strftime('%m-%d') for i3 in range(5)]
#                 ax1.set_xticklabels(xlabel, fontname='Times New Roman', fontsize=8)
#                 ax1.set_xlabel('时间/（月 日）', fontsize=8)
#                 ax1.set_yticks(np.arange(0,51,10))
#                 ax1.set_yticklabels([0,10,20,30,40,50], fontname='Times New Roman', fontsize=8)
#                 ax1.set_ylabel('土壤湿度/%', fontsize = 8)
#                 ax1.tick_params(axis='both', direction='in', labelsize=8)
#                 ax1.set_title('(b)', fontsize=10, loc='left')
#         elif i == 2:
#                 ri = sd_event[sd_event['label'] == 98932]
#                 x_l, y_l = ri['centroid_x'].values, ri['centroid_y'].values
#                 # gdf_focus = ytz_.cx[min_lon:max_lon, min_lat:max_lat]
#                 ax = fig1.add_axes([0.07, 0.1, 0.3, 0.3], projection=crs.PlateCarree())
#                 gdf_focus = ytz_.clip(box(108.4, 30.9, 108.8, 31.3))#103, 28, 107, 32
#                 # box_ = box(min_lon-1, min_lat-1, max_lon+1, max_lat+1)
#                 # gdf_focus = ytz_[ytz_.geometry.intersects(box_)]
#                 clip_bounds = gpd.GeoSeries([box(108.4, 30.9, 108.8, 31.3)], crs=ytz_.crs)
#                 gdf_focus.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=0.5, alpha=0.8)
#                 clip_bounds.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1, linestyle='--')
#                 for ind2, (xi, yi) in enumerate(zip(x_l, y_l)):
#                         if np.isnan(xi).any():
#                                 girdi = ri['grid1'].values[ind2]
#                                 g1 = girdi.replace(', ', ',')
#                                 g2 = ast.literal_eval(g1)
#                                 x1, y1 = np.mean(list(lon1[g3[1]] for g3 in g2)), np.mean( list(lon1[g3[1]] for g3 in g2))
#                                 np.insert(x_l, ind2, x1), np.insert(y_l, ind2, y1)
#                                 # x_l.insert(ind2, x1), y_l.insert(ind2, y1)
#                 gdfi = gpd.GeoDataFrame(geometry=[Point(xi2, yi2) for (xi2, yi2) in zip(x_l, y_l)], crs="EPSG:4326")
#                 for pi in gdfi.geometry:
#                         print(pi)
#                         ax.scatter(pi.x, pi.y, marker='o', color='steelblue', s=2)
#                 # buffer_c = gdfi.geometry.buffer(0.01)
#                 # buffer_c.plot(ax=ax, color='red', alpha=0.3, edgecolor='red')
#                 for i in range(1, len(gdfi.geometry)):
#                         dx, dy = gdfi.geometry[i].x - gdfi.geometry[i - 1].x, gdfi.geometry[i].y - gdfi.geometry[ i - 1].y
#                         arri = np.sqrt(dx**2+dy**2)
#                         if arri >= 0.1:
#                                 arrowi = FancyArrowPatch((gdfi.geometry[i - 1].x + 0.2 * dx, gdfi.geometry[i - 1].y + 0.2 * dy), (gdfi.geometry[i].x - 0.2 * dx, gdfi.geometry[i].y - 0.2 * dy),
#                                                          arrowstyle='-|>', mutation_scale=5, linewidth=0, color='k', lw=1)
#                                 ax.add_patch(arrowi)
#                         else:
#                                 arrowi = FancyArrowPatch( (gdfi.geometry[i - 1].x + 0.2 * dx, gdfi.geometry[i - 1].y + 0.2 * dy), (gdfi.geometry[i].x - 0.2 * dx, gdfi.geometry[i].y - 0.2 * dy),
#                                         arrowstyle='-|>', mutation_scale=2, linewidth=0, color='k', lw=0.5)
#                                 ax.add_patch(arrowi)
#                 insert_ = fig1.add_axes([0.118, 0.092, 0.08, 0.08])#0.242
#                 ytz_.plot(ax=insert_, edgecolor='black', facecolor='none', linewidth=0.5, alpha=0.5)
#                 box_ = Rectangle((108, 30), 1, 1.5, linewidth=0.5, edgecolor='red', facecolor='none')
#                 insert_.add_patch(box_)
#                 insert_.set_xticks([])
#                 insert_.set_yticks([])
#                 ax.set_extent([108.4, 108.8, 30.9, 31.3], crs=crs.PlateCarree())
#                 ax.set_xticks([108.4, 108.6,108.8])
#                 ax.set_xticklabels(['108.4°E', '108.6°E', '108.8°E'], fontname='Times New Roman', fontsize=8)
#                 ax.set_yticks([30.9, 31.1, 31.3])
#                 ax.set_yticklabels(['30.9°N', '30.1°N','31.3°N'], fontname='Times New Roman', fontsize=8)
#                 ax.set_title('(c)', fontsize=10, loc='left')
#         elif i == 3:
#                 l1 = []
#                 ax1 = fig1.add_axes([0.4,0.1,0.4,0.3])
#                 ri = sd_event[sd_event['label'] == 68642]
#                 #print(ri['intensity'].values)
#                 si = ri['start_'].values[0]
#                 time_range = pd.date_range(start='2009-02-13',end='2009-03-30', freq='D')
#                 for i1 in range(9):#gi in ri['grid1'].values:
#                         g1 = ri['grid1'].values[i1].replace(', ',',')
#                         g2 = ast.literal_eval(g1)
#                         g_l, g_l1 = [], []
#                         for i in g2:
#                             for i2 in i:
#                                 if isinstance(i2, list):
#                                     g_l.append(i2)
#                                 else:
#                                     g_l.append(i)
#                                     continue
#                             for g_li in g_l:
#                                 if g_li not in g_l1:
#                                     g_l1.append(g_li)
#                         npi = np.zeros((len(g_l1),5))
#                         for i2, g2i in enumerate(g_l1):
#                                 #print(lat1[g2i[0]], lon1[g2i[1]])
#                                 sm_11 = sm_1['sm'].sel(lat=lat1[g2i[0]], lon=lon1[g2i[1]], year=2009, day=slice(45 + i1 * 5, 45 + 4 + i1 * 5)).values
#                                 # if i1 <= 6:
#                                 #         sm_11 = sm_1['sm'].sel(lat=lat1[g2i[0]], lon=lon1[g2i[1]], year=2022,day=slice(330+i1*5, 330+4+i1*5)).values
#                                 # else:
#                                 #         sm_11 = sm_1['sm'].sel(lat=lat1[g2i[0]], lon=lon1[g2i[1]], year=2023,day=slice((i1-6) * 5, 4 + (i1-6) * 5)).values
#                                 npi[i2,:] = sm_11
#                         smi = np.nanmean(npi,axis=0)#sm_11.mean(dim=('lon','lat'))
#                         l1 += list(smi)
#                 #print(l1)
#                 data_series1 = pd.Series(l1)
#                 #smooth_c = data_series1.rolling(window=3).mean()
#                 smooth_c = gaussian_filter(data_series1, sigma=1)#savgol_filter(data_series1, window_length=5,polyorder=2)
#                 #print(smooth_c)
#                 ax1.plot(np.arange(0,45,1), smooth_c, color='black')
#                 ax1.axhline(y=20, color='red' )
#                 ax1.axhline(y=40, color='orange')
#                 ax1.axvline(x=36, color='black', linewidth=0.5, linestyle='--')
#                 ax1.axvline(x=0, color='black', linewidth=0.5, linestyle='--')
#                 ax1.axvline(x=44, color='black', linewidth=0.5, linestyle='--')
#                 ax1.annotate('', xy=(36,2), xytext=(0,2), arrowprops=dict(facecolor='black', arrowstyle = '<|-|>'))
#                 ax1.text(17,2.5, 'onset', ha='center', fontsize=10)
#                 ax1.annotate('', xy=(44, 2), xytext=(36, 2), arrowprops=dict(facecolor='black', arrowstyle='<|-|>'))
#                 ax1.text(40, 2.5, 'recovery', ha='center', fontsize=10)
#
#                 #xtick = [13,44,74,105,136,165,196,226,257]
#                 ax1.set_xticks([i3*5 for i3 in range(9)])#i3*5 for i3 in range(8)
#                 xlabel = [time_range[i3*5].strftime('%Y-%m-%d') if i3 == 0 else time_range[i3*5].strftime('%m-%d') for i3 in range(9)]
#                 ax1.set_xticklabels(xlabel, fontname='Times New Roman', fontsize=8)
#                 ax1.set_xlabel('时间/（月 日）', fontsize=8)
#                 ax1.set_yticks(np.arange(0,51,10))
#                 ax1.set_yticklabels([0,10,20,30,40,50], fontname='Times New Roman', fontsize=8)
#                 ax1.set_ylabel('土壤湿度/%', fontsize = 8)
#                 ax1.tick_params(axis='both', direction='in', labelsize=8)
#                 ax1.set_title('(d)', fontsize=10, loc='left')
#
#
# #plt.savefig(r'D:\FD\pic\78873&32188_0331.jpg',dpi=300)#
# plt.show()
#
# cen_draw(fd_event,123690,fig1,104, 104.5,31, 31.5)#ax1[0,0],
#
# typical variabletl =
#
# fig1 , ax1 = plt.subplots(2,1, figsize=(8,8), sharey=True)
# pre_, rh_, e_, pev_ = xr.open_dataset(r'D:\FD\data_\tp_79day_per.nc'), xr.open_dataset(r'D:\FD\data_\rh_79day_per.nc'), xr.open_dataset(r'D:\FD\data_\e_79day_per.nc'), xr.open_dataset(r'D:\FD\data_\pev_79day_per.nc')
# ssr_, t2_, w10_  = xr.open_dataset(r'D:\FD\data_\ssr_79day_per.nc'), xr.open_dataset(r'D:\FD\data_\t2m_79day_per.nc'), xr.open_dataset(r'D:\FD\data_\w10_79day_per.nc')
# var_l = [pre_, rh_, e_, pev_, ssr_, t2_, w10_]
# print(pre_, rh_, e_, pev_, ssr_, t2_, w10_)
#
# def var_dar(vari, g, l1, flag, yri, d1, d2):
#     npi = np.zeros((len(g), 5))
#     k_ = list(vari.data_vars.keys())[0]
#     for i3, gi in enumerate(g):
#         var11 = vari[k_].sel(lat=lat1[gi[0]], lon=lon1[gi[1]], yr=yri, day=slice(d1, d2)).values
#         npi[i3, :] = var11
#     if flag == 0:
#         var2 = np.nanmean(npi, axis=0)
#         l1 += list(var2) #.append(var2)
#     elif flag == 1:
#         var2 = np.nanmean(npi)
#         l1.append(var2)  # .append(var2)
#     return l1
#
# for i in range(2):
#     if i == 0:
#         pre_l, rh_l, e_l, pev_l, ssr_l, t2_l, w10_l = [], [], [], [], [], [], []
#         var_l_l = [pre_l, rh_l, e_l, pev_l, ssr_l, t2_l, w10_l]
#         ri = fd_event[fd_event['label'] == 123690]
#         ti_ = pd.date_range(start='2019-9-18', end='2019-10-22', freq='D')
#         for i1 in range(7):#gi in ri['grid1'].values:
#                 g1 = ri['grid1'].values[i1].replace(', ',',')
#                 g2 = ast.literal_eval(g1)
#                 for ind3, vari in enumerate(var_l):
#                     var_l_l[ind3] = var_dar(vari, g2, var_l_l[ind3], 0, 2019, 260+i1*5, 260+4+i1*5)
#                 # npi = np.zeros((len(g2),5))
#                 # for i2, g2i in enumerate(g2):
#                 #         #print(lat1[g2i[0]], lon1[g2i[1]])
#                 #         sm_11 = sm_1['sm'].sel(lat=lat1[g2i[0]], lon=lon1[g2i[1]], year=2019,day=slice(260+i1*5, 260+4+i1*5)).values
#                 #
#                 #         npi[i2,:] = sm_11
#                 # smi = np.nanmean(npi,axis=0)#sm_11.mean(dim=('lon','lat'))
#                 # l1 += list(smi)
#         #print(l1)
#         data_series1, ser2, ser3, ser4, ser5, ser6, ser7 = pd.Series(pre_l), pd.Series(rh_l), pd.Series(e_l), pd.Series(pev_l), pd.Series(ssr_l), pd.Series(t2_l), pd.Series(w10_l)
#         #smooth_c = data_series1.rolling(window=3).mean()
#         smooth_c, smoo2, smoo3, smoo4 = gaussian_filter(data_series1, sigma=1), gaussian_filter(ser2, sigma=1), gaussian_filter(ser3, sigma=1), gaussian_filter(ser4, sigma=1)#savgol_filter(data_series1, window_length=5,polyorder=2)
#         smoo5, smoo6, smoo7 = gaussian_filter(ser5,sigma=1), gaussian_filter( ser6, sigma=1), gaussian_filter(ser7, sigma=1)
#         #print(smooth_c)
#         ax1[0].plot(np.arange(0,35,1), smooth_c, color='#00429d', label='降水')
#         ax1[0].plot(np.arange(0,35,1), smoo2, color='#73a2c6', label='相对湿度')
#         ax1[0].plot(np.arange(0,35,1), smoo3, color='#1a936f', label='蒸发')
#         ax1[0].plot(np.arange(0,35,1), smoo4, color='#ffcb69', label='潜在蒸发')
#         ax1[0].plot(np.arange(0,35,1), smoo5, color='#d62839', label='太阳辐射')
#         ax1[0].plot(np.arange(0,35,1), smoo6, color='#800080', label='温度')
#         ax1[0].plot(np.arange(0,35,1), smoo7, color='#ff1493', label='风速')
#
#
#         ax1[0].axvline(x=15, color='grey', linewidth=0.5, linestyle='--')
#         ax1[0].axvline(x=0, color='grey', linewidth=0.5, linestyle='--')
#         ax1[0].axvline(x=34, color='grey', linewidth=0.5, linestyle='--')
#         # ax1[0].annotate('', xy=(15,5), xytext=(0,5), arrowprops=dict(facecolor='black', arrowstyle = '<|-|>'))
#         # ax1[0].text(7,5.5, 'onset', ha='center', fontsize=10)
#         # ax1[0].annotate('', xy=(34, 5), xytext=(15, 5), arrowprops=dict(facecolor='black', arrowstyle='<|-|>'))
#         # ax1[0].text(24, 5.5, 'recovery', ha='center', fontsize=10)
#
#         ax1[0].set_xticks([i3*5 for i3 in range(7)])#
#         xlabel = [ti_[i3*5].strftime('%Y-%m-%d') if i3 == 0 else ti_[i3*5].strftime('%m-%d') for i3 in range(7)]
#         ax1[0].set_xticklabels(xlabel, fontname='Times New Roman', fontsize=8)
#         #ax1[0].set_xlabel('时间/（月 日）', fontsize=8)
#         ax1[0].set_yticks(np.arange(0,101,20))
#         ax1[0].set_yticklabels([0,20,40,60,80,100], fontname='Times New Roman', fontsize=8)
#         ax1[0].set_ylabel('要素相对百分位数/%', fontsize = 8)
#         ax1[0].tick_params(axis='both', direction='in', labelsize=8)
#         ax1[0].set_title('(a)', fontsize=10, loc='left')#,y=0.9,x=0.01
#     elif i == 1:
#         pre_l, rh_l, e_l, pev_l, ssr_l, t2_l, w10_l = [], [], [], [], [], [], []
#         var_l_l = [pre_l, rh_l, e_l, pev_l, ssr_l, t2_l, w10_l]
#         ri = sd_event[sd_event['label'] == 95204]
#         ti_ = pd.date_range(start='2019-9-18', end='2020-6-29', freq='D')
#         ti_1 = pd.date_range(start='2019-9-18', end='2020-6-29', freq='5D')
#         for i1 in range(57):  # gi in ri['grid1'].values:
#             g1 = ri['grid1'].values[i1].replace(', ', ',')
#             g2 = ast.literal_eval(g1)
#             for ind3, vari in enumerate(var_l):
#                 if i1 <= 20:
#                     var_l_l[ind3] = var_dar(vari, g2, var_l_l[ind3], 1, 2019, 260 + i1 * 5, 260 + 4 + i1 * 5)
#                 else:
#                     var_l_l[ind3] = var_dar(vari, g2, var_l_l[ind3], 1, 2020, (i1-21) * 5, 4 + (i1-21) * 5)
#
#         data_series1, ser2, ser3, ser4, ser5, ser6, ser7 = pd.Series(pre_l), pd.Series(rh_l), pd.Series(e_l), pd.Series(pev_l), pd.Series(ssr_l), pd.Series(t2_l), pd.Series(w10_l)
#         # smooth_c = data_series1.rolling(window=3).mean()
#         smooth_c, smoo2, smoo3, smoo4 = gaussian_filter(data_series1, sigma=1), gaussian_filter(ser2, sigma=1), gaussian_filter(ser3, sigma=1), gaussian_filter(ser4, sigma=1)  # savgol_filter(data_series1, window_length=5,polyorder=2)
#         smoo5, smoo6, smoo7 = gaussian_filter(ser5, sigma=1), gaussian_filter(ser6, sigma=1), gaussian_filter(ser7, sigma=1)
#         # print(smooth_c)
#         ax1[1].plot(np.arange(0, 57, 1), smooth_c, color='#00429d', label='降水')
#         ax1[1].plot(np.arange(0, 57, 1), smoo2, color='#73a2c6', label='相对湿度')
#         ax1[1].plot(np.arange(0, 57, 1), smoo3, color='#1a936f', label='蒸发')
#         ax1[1].plot(np.arange(0, 57, 1), smoo4, color='#ffcb69', label='潜在蒸发')
#         ax1[1].plot(np.arange(0, 57, 1), smoo5, color='#d62839', label='太阳辐射')
#         ax1[1].plot(np.arange(0, 57, 1), smoo6, color='#800080', label='温度')
#         ax1[1].plot(np.arange(0, 57, 1), smoo7, color='#ff1493', label='风速')
#
#         ax1[1].axvline(x=37, color='grey', linewidth=0.5, linestyle='--')
#         ax1[1].axvline(x=0, color='grey', linewidth=0.5, linestyle='--')
#         ax1[1].axvline(x=56, color='grey', linewidth=0.5, linestyle='--')
#         # ax1[1].annotate('', xy=(190,2), xytext=(0,2), arrowprops=dict(facecolor='black', arrowstyle = '<|-|>'))
#         # ax1[1].text(95,2.5, 'onset', ha='center', fontsize=10)
#         # ax1[1].annotate('', xy=(284, 2), xytext=(190, 2), arrowprops=dict(facecolor='black', arrowstyle='<|-|>'))
#         # ax1[1].text(237, 2.5, 'recovery', ha='center', fontsize=10)
#
#         xtick = [i2*8 for i2 in range(8)]#[13,44,74,105,136,165,196,226,257]
#         ax1[1].set_xticks(xtick)#i3*5 for i3 in range(8)
#         xlabel = [ti_1[i3].strftime('%Y-%m-%d') if i3 == 0 or i3 == 24 else ti_1[i3].strftime('%m-%d') for i3 in xtick]
#         ax1[1].set_xticklabels(xlabel, fontname='Times New Roman', fontsize=8)
#         ax1[1].set_xlabel('时间/（月 日）', fontsize=8)
#         ax1[1].set_ylabel('要素相对百分位数/%', fontsize=8)
#         ax1[1].set_yticks(np.arange(0,101,20))
#         ax1[1].set_yticklabels([0,20,40,60,80,100], fontname='Times New Roman', fontsize=8)
#         #ax1[1].set_ylabel('要素相对百分位数/%', fontsize = 8)
#         ax1[1].tick_params(axis='both', direction='in', labelsize=8)
#         ax1[1].set_title('(b)', fontsize=10, loc='left')#,y=0.9,x=0.01
# handl1, lable1 = ax1[0].get_legend_handles_labels()
# fig1.legend(handl1, lable1, loc='upper center', ncol=7, fontsize=8, bbox_to_anchor=(0.5,0.96))
#
# plt.savefig(r'D:\FD\pic\sfd_typical_varevo12.jpg', dpi=500)
# plt.show()