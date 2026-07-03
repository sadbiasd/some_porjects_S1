# -*- coding：utf-8 -*-
import os
import geopandas as gpd
import pandas as pd
import numpy as np
import xarray as xr
import ast
import json
from scipy.stats import linregress
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import cartopy.feature as cf
import cartopy.crs as ccrs
from func_to_process_droughtcharacter0816 import day_of_year_to_date, event_start_end_month
from shapely import Point
import matplotlib
matplotlib.use('TKAgg')

#df = pd.read_csv(r'E:\FD\file_re\fd19_3d5.csv',header=0,index_col=0)
df = pd.read_csv(r'D:\yilw\FD\fd_3d改仅用长江上游shp内的格点_0115_补充时间.csv',header=0,index_col=0)
ds = xr.open_dataset(r'D:\yilw\FD\data_\1979_per_alltime.nc')
ds1 = xr.open_dataset(r'D:\yilw\FD\data_\sm_1m_1979_per.nc')
shp1_path = r'D:\yilw\FD\data_\Ytz_upper\Ytz_up.shp'
shp2_path = r'D:\yilw\FD\data_\China_shp\province_shp\province.shp'
shp_file1 = r'D:\yilw\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp'
pre_fir = r'D:\yilw\FD\pic\event_sm\3dsd_0115'
ytz_shp, pro_shp, city_shp = gpd.read_file(shp1_path), gpd.read_file(shp2_path), gpd.read_file(shp_file1)
lon,lat, ms = ds['lon'].values,ds['lat'].values, ds['sm'].values
n = np.zeros((len(ds.lon),len(ds.lat)))
n1_, n1_trend, n1_pvalue = np.zeros((len(ds.lon), len(ds.lat), 45)), np.zeros((len(ds.lon),len(ds.lat))), np.zeros((len(ds.lon),len(ds.lat)))
dic_t = {'lon':None,'lat':None,'freq':n}
lon_mesh, lat_mesh = np.meshgrid(lon,lat)

#由阈值分类导向label
with open(r'D:\yilw\FD\pic\水文气象要素pic\result_ET_perpentad_0115.json','r') as f:
    data_ = json.load(f)
la_s2_0, la_f2_0 = data_['sd_type1'],data_['fd_type1']
# #event_average/ cal_grid_freq & sel typical event
unique_val1 = np.unique(df['label'].values)
l_, l1, l2 = [], [], []
df2 = pd.DataFrame()
for yri in range(1979,2024):
    unique_val2 = event_start_end_month(df,la_f2_0,1,12,2,[_ for _ in range(yri, yri+1)])
    l_1 = []
    for ind_, i in enumerate(unique_val2):
        row = df[df['label'] == i]
        if len(set(row['grid1'].values)) > 1:
             l_1.append(i)
        #l_ += [i for subli in row['grid1'].values if subli == row['grid1'].values[0]]
    #unique_val = [item for item in unique_val1 if item not in l_]
    #判断事件质心是否在shp内
    # for i1 in l_:
    #     p_l = 0
    #     row = df[df['label'] == i1]
    #     lengthi = row['length'].values[0]
    #     for i2, r_i in row.iterrows():
    #         cxi, cyi = r_i['centroid_x'], r_i['centroid_y']
    #         pi_gdf = gpd.GeoDataFrame(geometry=[Point(cxi, cyi)], crs="EPSG:4326")#"EPSG:4326")
    #         pi_crs = pi_gdf.to_crs(ytz_shp.crs)
    #         if ytz_shp['geometry'].contains(pi_crs).any():
    #             p_l += 1
    #     if p_l / lengthi >= 0.5:
    #         l1.append(i1)
    # df1 = pd.DataFrame(l1)
    for ind_, i in enumerate(l_1):
        row = df[df['label'] == i]
    #     # df2 = pd.concat([df2,row])#row.to_frame().T
    #     # print(df2)
        g_l2, g_l21 = [], []
        for i1, r_i in row.iterrows():
            #print(r_i['grid1'])
            g_l, g_l1 =[], []
            grid_2 = r_i['grid1'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
            grid_1 = grid_2.replace(', ',',')#replace('\n ', ' ')
            grid_ = ast.literal_eval(grid_1)
            #print(grid_)
            for g_i in grid_:
                for i2 in g_i:
                    if isinstance(i2, list):
                        g_l.append(i2)
                    else:
                        g_l.append(g_i)
                        #print(i, g_l)
                        continue
            for g_li in g_l:
                if g_li not in g_l21:
                    g_l21.append(g_li)
            g_l2.append(len(g_l21))
    #判断典型事件（当面积达到最大时，烈度也最大）
    #     if np.argmax(g_l2) == np.argmax(row['intensity'].values):
    #         l2.append(i)
    # # df3 = pd.DataFrame(l2)
    # # df1.to_csv(r'D:\FD\sd28_ytzlabel.csv'), df3.to_csv(r'D:\FD\sd28_ytz_typicalabel.csv')
    #     print(row['grid1'].values,row['grid1'].values[1])
    #     g_l = []
    #     for i1,r_i in row.iterrows():
    #
    #         g_l.append(grid_)
    #     if g_l.count(g_l[0]) == len(g_l):  #len(set(g_l)) == 1
    #         l_.append(i)
    # unique_val = [i for i in unique_val1 if i not in l_]
    # s_l = []
    # print(unique_val)
    # for i in unique_val:
    #     g_l = []  # np.unique(df[df['label'] == i]['grid'].values)
    #     row = df[df['label'] == i]
    #     for i1, r_i in row.iterrows():
    #         grid_2 = r_i['grid1'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
    #         # print(r_i['grid'],grid_2)
    #         grid_1 = grid_2.replace('\n ', ' ').replace(' ', ',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
    #         grid_ = ast.literal_eval(grid_1)
    #         g_l += [i2 for i2 in grid_ if i2 not in g_l]
    #     if '_' not in i:
    #         row = df[df['label'] == i]#np.unique(df[df['label'] == i]['grid'].values)
    #         for i1, r_i in row.iterrows():
    #             grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
    #             # print(r_i['grid'],grid_2)
    #             grid_1 = grid_2.replace('\n ', ' ').replace(' ',',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
    #             grid_ = ast.literal_eval(grid_1)
    #             g_l += [i2 for i2 in grid_ if i2 not in g_l]
    #     else:
    #         s_i = i.split('_')[0]
    #         if s_i in s_l:
    #             continue
    #         #print(s_i)
    #         row = df[(df['label'].str.contains(s_i))]
    #         s_l.append(s_i)
    #         for i1, r_i in row.iterrows():
    #             grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
    #             # print(r_i['grid'],grid_2)
    #             grid_1 = grid_2.replace('\n ', ' ').replace(' ',',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
    #             grid_ = ast.literal_eval(grid_1)
    #             g_l += [i2 for i2 in grid_ if i2 not in g_l]
        for i3,g_i in enumerate(g_l21):
            #print(g_i)
            if g_i is Ellipsis:
                continue
            lon_i,lat_i = lon[g_i[1]],lat[g_i[0]]
            n[g_i[1],g_i[0]] += 1
            n1_[g_i[1], g_i[0],  yri-1979] += 1
            # if n1_[g_i[1], g_i[0],  yri-1979]>1:
            #     print(n1_[g_i[1], g_i[0],  yri-1979])
    #df1 = pd.DataFrame(n,[('lon',ds['lon'].values),('lat',ds['lat'].values)])
    #print(np.repeat(lon, len(lat)),np.tile(lat, len(lon)))
df2 = pd.DataFrame({'lon': np.repeat(lon, len(lat)),'lat': np.tile(lat, len(lon)),'freq': n.flatten()})  # n 为对应的值
print(df2)
df2.to_csv(r'D:\yilw\FD\highenergy_fd_grid_freq仅长江上游内格点_0525.csv')
# print(n1_)
# for i in range(len(ds.lon)):
#     for j in range(len(ds.lat)):
#         grid_da = n1_[i,j,:]
#         treni, _, _, pi, _ = linregress(np.array([_ for _ in range(1979,2024)]), grid_da.reshape(45,))
#         n1_trend[i,j], n1_pvalue[i,j] = treni, pi
# df3 = pd.DataFrame({'lon': np.repeat(lon, len(lat)),'lat': np.tile(lat, len(lon)),'trend': n1_trend.flatten(),'p_value': n1_pvalue.flatten()})  # n 为对应的值
# print(df3)
# df3.to_csv(r'D:\yilw\FD\fd_grid_trend仅长江上游内格点_0214_全部事件.csv')


# # #mkdir
# # #label = pd.read_excel(r'D:\FD\sd_label.xlsx', sheet_name=0, header=None)
# # labels = pd.read_csv(r'D:\FD\fd28_ytzlabel.csv',index_col=0)#np.unique(df['label'].values)#label.iloc[:,0].tolist()
#
# labels = np.unique(df['label'].values)
# for li in labels:
#     os.makedirs(os.path.join(pre_fir,str(li)))
# # event_sm
# #print(len(labels))
# #label=[1770]
# #for li in labels:
# for i1 in range(0,879):
#     dir1 = os.path.join(pre_fir,str(labels[i1]))
#     rowi = df[df['label'] == labels[i1]]
#     #print(i1,labels[i1],len(rowi))
#     t_cnt = 0
#     for ind2, rowi2 in rowi.iterrows():
#             g_l, g_l1 = [], []
#         #if t_cnt > 72:
#             girdi = rowi2['grid1'].replace('  ',',')
#             girdi2 = ast.literal_eval(girdi)
#             #print(type(girdi2))
#             for i in girdi2:
#                 # if len(i) == 2:
#                 #     g_l.append(i)
#                 # elif len(i) != 2:
#                 #if len(i) == 2:#isinstance(i, np.ndarray):#
#                     for i2 in i:
#                         if isinstance(i2, list):
#                             g_l.append(i2)
#                             #print(type(i2))
#                             #print(rowi2['grid1'])
#                         else:
#                             g_l.append(i)
#                             #print(i, g_l)
#                             continue
#                     for g_li in g_l:
#                         if g_li not in g_l1:
#                             g_l1.append(g_li)
#             centroid_point = Point(rowi2['centroid_x'],rowi2['centroid_y'])
#             #print(rowi2['centroid_x'])
#
#             ti = rowi2['start_'] + t_cnt
#             lat_l, lon_l, ms_l = [], [] ,[]
#             val_grid = np.full(lon_mesh.shape, np.nan)
#             for gridi2 in g_l1:
#                 #print(gridi2)
#                 lati, loni = lat[gridi2[0]], lon[gridi2[1]]
#                 # if isinstance(gridi2, np.ndarray):
#                 #     print(gridi2)
#                 #     print(loni)
#                 #     print(rowi2)
#                 msi = ms[gridi2[0],gridi2[1],ti]
#                 lat_l.append(lati), lon_l.append(loni), ms_l.append(msi)
#                 #print(gridi2,ti,msi)
#             # for i in lon_l:
#             #     if isinstance(i, np.ndarray):
#             #         print(i)
#                     #print(lon_l)
#             figi = plt.figure(figsize=(8,6))
#             for i2 in range(len(lon_l)):
#                 #print(type(lon_l[i2]))
#                 lon_ind = np.where(lon == lon_l[i2])[0][0]
#                 lat_ind = np.where(lat == lat_l[i2])[0][0]
#                 val_grid[lat_ind,lon_ind] = ms_l[i2]
#                 # print(val_grid[lon_ind,lat_ind])
#             #print(lon_l,lat_l)
#             #print(val_grid[~np.isnan(val_grid)])
#             axi = figi.add_axes([0.08,0.05,0.85,0.85], projection=ccrs.PlateCarree())
#             axi.set_extent([88,114,22,38], crs=ccrs.PlateCarree())
#             axi.set_xticks(np.arange(90,115,5))
#             axi.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'],fontsize=10)
#             axi.set_yticks(np.arange(25, 39, 5))
#             axi.set_yticklabels(['25°N', '30°N', '35°N'], fontsize=10)
#
#             normi = matplotlib.colors.Normalize(vmin=0, vmax=40)
#             # aci = axi.contourf(lon_mesh,lat_mesh,val_grid,levels=np.arange(0,41,5),norm=normi,cmap='Spectral',transform=ccrs.PlateCarree())#
#             aci = axi.pcolormesh(lon_mesh,lat_mesh,val_grid,norm=normi,cmap='Spectral',transform=ccrs.PlateCarree())
#             if centroid_point.is_empty:
#                 continue
#             else:
#                 c_x, c_y = centroid_point.x, centroid_point.y
#                 axi.scatter(c_x, c_y,color='k',marker='o',s=2,label='centroid_point')
#
#             shp1_feature = cf.ShapelyFeature(ytz_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
#             axi.add_feature(shp1_feature)
#             shp2_feature = cf.ShapelyFeature(pro_shp.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none', zorder=0)
#             axi.add_feature(shp2_feature)
#             shp3_feature = cf.ShapelyFeature(city_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
#             axi.add_feature(shp3_feature)
#             cbi = figi.add_axes((0.15,0.05,0.7,0.02))
#             plt.colorbar(aci,cax=cbi,orientation='horizontal',extend='neither',pad=0.02,fraction=0.03,aspect=20)
#             plt.savefig(os.path.join(dir1,'%s_1.png'%(str(ti))))
#             plt.close()#释放此幅图的内存
#             #plt.show()
#             #dfi = pd.DataFrame({'lat':lat_l, 'lon':lon_l, 'sm':ms_l})
#             #if t_cnt < rowi2['length'] - 1:
#             #(dfi[dfi['sm'] > 40])
#             print(i1, t_cnt)
#             t_cnt += 1



# plt.rcParams['font.sans-serif'] = ['SimSun']
# plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# plt.rcParams['font.serif'] = ['Times New Roman']
# for i in labels['0'].values:
#     fig2, ax2 = plt.subplots(figsize=(5, 5))
#     ri = df[df['label'] == int(i)]
#     si, leni = ri['start_'].values[0], ri['length'].values[0]
#
#     ax2.plot(np.arange(0, leni, 1), (40-ri['intensity'].values*100), color='black')
#     ax2.set_xticks(np.arange(0, leni, 1))
#     ax2.set_xlabel('时间/侯', fontsize=8)
#     ax2.set_yticks(np.arange(0, 51, 10))
#     ax2.set_yticklabels([0, 10, 20, 30, 40, 50], fontname='Times New Roman', fontsize=8)
#     ax2.set_ylabel('土壤湿度/%', fontsize=8)
#     ax2.tick_params(axis='both', direction='in', labelsize=8)
#     plt.savefig(r'D:\FD\pic\fd_event_smevolution\%s.jpg'%(i))
#     #plt.show()




