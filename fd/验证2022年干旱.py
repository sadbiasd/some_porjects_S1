# -*- coding：utf-8 -*-
import pandas as pd
import xarray as xr
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cf
from shapely import Point
from scipy.ndimage import label
from func_to_process_droughtcharacter0816 import convert_to_list
import matplotlib
matplotlib.use('TKAgg')

ds = xr.open_dataset(r'D:\FD\data_\1979_per_alltime.nc')
ds1 = xr.open_dataset(r'D:\FD\data_\sm_1m_1979_per.nc')
shp1_path = r'D:\FD\data_\Ytz_upper\Ytz_up.shp'
shp2_path = r'D:\FD\data_\China_shp\province_shp\province.shp'
shp_file1 = r'D:\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp'
ytz_shp, pro_shp, city_shp = gpd.read_file(shp1_path), gpd.read_file(shp2_path), gpd.read_file(shp_file1)
lon, lat, ms = ds['lon'].values,ds['lat'].values, ds['sm'].values
n = np.zeros((len(ds.lon),len(ds.lat)))
n1_, n1_trend, n1_pvalue = np.zeros((len(ds.lon), len(ds.lat), 45)), np.zeros((len(ds.lon),len(ds.lat))), np.zeros((len(ds.lon),len(ds.lat)))
lon_mesh, lat_mesh = np.meshgrid(lon,lat)

df_fd_1d_ = pd.read_csv(r'D:\FD\file_re\drought_event_protype\fd_1979_6.csv',index_col=0)
df_sd_1d = pd.read_csv(r'D:\FD\file_re\drought_event_protype\sd_1979_5.csv', index_col=0)
fd_np = np.zeros((len(ds.lat),len(ds.lon),len(ds.time)))
df_fd_1d_['fd.start'] = df_fd_1d_['fd.start'].apply(convert_to_list)
df_fd_1d_['fd.end'] = df_fd_1d_['fd.end'].apply(convert_to_list)
for i,lat_i in enumerate(ds.lat):
    for j, lon_j in enumerate(ds.lon):
        fd_target = df_fd_1d_[(df_fd_1d_['lat'] == lat_i.values) & (df_fd_1d_['lon'] == lon_j.values)]
        l1 = fd_target['fd.start'].values.item()
        l21 = fd_target['fd.end'].values.item()
        if not l1:
            continue
        else:
            fd_start1 = [i for i in l1]
            fd_end1 = [i for i in l21]
            for i1,i2 in zip(fd_start1,fd_end1):
                #print(i1,i2)
                #date = np.arange(i1,i2+1)#list(range(str(i1),str(i2+1)))
                fd_np[i,j,i1:i2] = 1
shp_ = gpd.read_file(r'D:\FD\data_\Ytz_upper\Export_Output.shp')
boundary_ = shp_.geometry.unary_union
bounds_ = shp_.geometry.iloc[0]
#print(bounds_.bounds)
mask_np = np.zeros((len(ds.lat),len(ds.lon)), dtype=bool)
for i,lat_i in enumerate(ds.lat):
    for j, lon_j in enumerate(ds.lon):
        pi_ = Point(lon_j, lat_i)
        mask_np[i,j] = boundary_.contains(pi_)
mask_3d = np.broadcast_to(mask_np[:,:,np.newaxis], fd_np.shape)
fd_np1 = np.where(mask_3d, fd_np, 0)

# for ti in range(3284,3285):
#     fd_np1i = fd_np1[:,:,ti]
#     labeli, featurei = label(fd_np1i, structure=np.ones((3,3)))
#     label_num_ = np.unique(labeli)
#     print(labeli, featurei)
# #验证2022年干旱
# # for ti in range(3175,3200):
# #     #dai  = ds['sm'].sel(time=ti).values#year=2022, pentad=ti
# #
#     dai = np.ma.masked_where(labeli==0, labeli)
#     figi, axi = plt.subplots(1,1,figsize=(8,6), subplot_kw={'projection':ccrs.PlateCarree()})
#     axi.set_extent([88,114,22,38], crs=ccrs.PlateCarree())
#     axi.set_xticks(np.arange(90,115,5))
#     axi.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'],fontsize=10)
#     axi.set_yticks(np.arange(25, 39, 5))
#     axi.set_yticklabels(['25°N', '30°N', '35°N'], fontsize=10)
#
#     cmp = plt.cm.Spectral
#     cmp.set_bad('white', alpha=0)
#
#     normi = matplotlib.colors.Normalize(vmin=1, vmax=50)
#     # aci = axi.contourf(lon_mesh,lat_mesh,val_grid,levels=np.arange(0,41,5),norm=normi,cmap='Spectral',transform=ccrs.PlateCarree())#
#     aci = axi.pcolormesh(lon_mesh,lat_mesh,dai,norm=normi,cmap=cmp,transform=ccrs.PlateCarree())
#
#     shp1_feature = cf.ShapelyFeature(ytz_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
#     axi.add_feature(shp1_feature)
#     shp2_feature = cf.ShapelyFeature(pro_shp.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none', zorder=0)
#     axi.add_feature(shp2_feature)
#     shp3_feature = cf.ShapelyFeature(city_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
#     axi.add_feature(shp3_feature)
#     cbi = figi.add_axes((0.15,0.05,0.7,0.02))
#     plt.colorbar(aci,cax=cbi,orientation='horizontal',extend='neither',pad=0.02,fraction=0.03,aspect=20)
#     #plt.savefig(os.path.join(dir1,'%s_1.png'%(str(ti))))
#     plt.show()

# test function
#if df_i2 is not None and not df_i2.empty:
# cnt_testi = 1
# fd_np_test_ = np.zeros((81, 121))
# for li in df_i3['label'].values:
#     if li != 0:
#         rowi_testi = df_i3[df_i3['label'] == li]
#         for gi in rowi_testi['grid'].values[0]:
#             x_test, y_test = gi[1], gi[0]
#             fd_np_test_[y_test, x_test] = cnt_testi
#         cnt_testi += 1
# fd_np_test1 = np.ma.masked_where(fd_np_test_ == 0, fd_np_test_)
# ds = xr.open_dataset(r'D:\FD\data_\1979_per_alltime.nc')
slt_ds = xr.open_dataset(r'D:\FD\data_\soil type.nc')
slt_da = slt_ds['slt'].sel(longitude=slice(85,115), latitude=slice(40,20)).values[:,::-1,:].reshape(81,121)
slt_mask = np.where(mask_np, slt_da, 0)
shp1_path = r'D:\FD\data_\Ytz_upper\Ytz_up.shp'
shp2_path = r'D:\FD\data_\China_shp\province_shp\province.shp'
shp_file1 = r'D:\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp'
ytz_shp, pro_shp, city_shp = gpd.read_file(shp1_path), gpd.read_file(shp2_path), gpd.read_file(shp_file1)
lon, lat, ms = ds['lon'].values, ds['lat'].values, ds['sm'].values
# n = np.zeros((len(ds.lon), len(ds.lat)))
n1_, n1_trend, n1_pvalue = np.zeros((len(ds.lon), len(ds.lat), 45)), np.zeros(
    (len(ds.lon), len(ds.lat))), np.zeros((len(ds.lon), len(ds.lat)))
lon_mesh, lat_mesh = np.meshgrid(lon, lat)

figi, axi = plt.subplots(1, 1, figsize=(8, 6), subplot_kw={'projection': ccrs.PlateCarree()})
axi.set_extent([88, 114, 22, 38], crs=ccrs.PlateCarree())
axi.set_xticks(np.arange(90, 115, 5))
axi.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'], fontsize=10)
axi.set_yticks(np.arange(25, 39, 5))
axi.set_yticklabels(['25°N', '30°N', '35°N'], fontsize=10)

cmp = plt.cm.Spectral
cmp.set_bad('white', alpha=0)

normi = matplotlib.colors.Normalize(vmin=1, vmax=7)
# aci = axi.contourf(lon_mesh,lat_mesh,val_grid,levels=np.arange(0,41,5),norm=normi,cmap='Spectral',transform=ccrs.PlateCarree())#
aci = axi.pcolormesh(lon_mesh, lat_mesh, slt_mask, norm=normi, cmap=cmp, transform=ccrs.PlateCarree())
shp1_feature = cf.ShapelyFeature(ytz_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',
                                 zorder=1)
axi.add_feature(shp1_feature)
shp2_feature = cf.ShapelyFeature(pro_shp.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',
                                 zorder=0)
axi.add_feature(shp2_feature)
shp3_feature = cf.ShapelyFeature(city_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',
                                 zorder=1)
axi.add_feature(shp3_feature)
cbi = figi.add_axes((0.15, 0.05, 0.7, 0.02))
plt.colorbar(aci, cax=cbi, orientation='horizontal', extend='neither', pad=0.02, fraction=0.03, aspect=20)
# plt.savefig(os.path.join(dir1,'%s_1.png'%(str(ti))))
plt.show()
