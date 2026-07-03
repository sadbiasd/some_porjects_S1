# -*- coding：utf-8 -*-
import matplotlib.pyplot as plt
import geopandas as gpd
import matplotlib
matplotlib.use('TkAgg')
import pandas as pd
import xarray as xr
import numpy as np
from scipy.stats import pearsonr
from scipy.interpolate import Rbf
from shapely import Point
import cartopy.crs as cc
plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']

sm_ = xr.open_dataset(r'D:\FD\data_\sm_3285.nc')#画evolve得用percent   sm_3285  1979_per_alltime  sm_scaler_3285
w10_ = xr.open_dataset(r'D:\FD\data_\wind10_speed_3285.nc')
pev_ = xr.open_dataset(r'D:\FD\data_\pev_new_3285.nc')
e_ = xr.open_dataset(r'D:\FD\data_\e_new_3285.nc')
ssr_ = xr.open_dataset(r'D:\FD\data_\ssr_3285.nc')
lats, lons = sm_.coords['lat'].values, sm_.coords['lon'].values
pre_ = xr.open_dataset(r'D:\FD\data_\tp_3285.nc')
tem_ = xr.open_dataset(r'D:\FD\data_\t2m_3285.nc')
q_ = xr.open_dataset(r'D:\FD\data_\q_3285.nc')
wp_ = xr.open_dataset(r'D:\FD\data_\wp_3285.nc')
L_ = [pre_,tem_,w10_,pev_,e_,ssr_,q_, wp_]

shp1_ = gpd.read_file(r'D:\FD\data_\Ytz_upper\Ytz_up.shp')
shp1_ = shp1_.to_crs(epsg=4326)
shp2_ = gpd.read_file(r'D:\FD\data_\China_shp\province_shp\province.shp')
shp_ = gpd.read_file(r'D:\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp')
lat1, lon1 = np.linspace(20,40,200), np.linspace(85,115,250)
lon1_mesh, lat1_mesh = np.meshgrid(lon1, lat1)
lat2, lon2 = np.arange(20,40.1,0.25), np.arange(85,115.1,0.25)
lon2_mesh, lat2_mesh = np.meshgrid(lon2, lat2)
point_ = [Point(x,y) for (x,y) in zip(lon1_mesh.ravel(), lat1_mesh.ravel())]
mask_ = np.array([shp1_.contains(pi).any() for pi in point_])
mask_ = mask_.reshape(lon1_mesh.shape)

#def growing_season():
indcies_ = np.r_[tuple(slice(18+73*i, 55+73*i) for i in range(45))]
sm_grow = sm_.isel(time=indcies_)#[[18+73*i, 55+73*i]  for i in range(45)]
w10_grow = w10_.isel(time=indcies_)
pev_grow = pev_.isel(time=indcies_)
e_grow = e_.isel(time=indcies_)
ssr_grow = ssr_.isel(time=indcies_)
pre_grow = pre_.isel(time=indcies_)
tem_grow = tem_.isel(time=indcies_)
q_grow = q_.isel(time=indcies_)
wp_grow = wp_.isel(time=indcies_)
L_grow = [e_grow]#pre_grow,tem_grow,w10_grow,pev_grow,e_grow,ssr_grow,q_grow, wp_grow
sm_73, sm_37 = sm_.coarsen(time=73, boundary='trim').mean(), sm_grow.coarsen(time=37, boundary='trim').mean()
for li in L_:
    corr_arr, p_arr = np.zeros((81,121)), np.zeros((81,121))
    li_73 = li.coarsen(time=73, boundary='trim').mean()
    sm_values, li_values = sm_73['sm'].values, li_73[list(li.data_vars.keys())[0]].values
    for i in range(81):
        for j in range(121):
            sm_da, li_da = sm_values[i,j,:], li_values[i,j,:]
            if np.isnan(sm_da).any() and np.isnan(li_da).any():
                corr_arr[i, j], p_arr[i, j] = np.nan, np.nan
            else:
                corri, pi = pearsonr(sm_da, li_da)
                corr_arr[i, j], p_arr[i, j] = corri, pi
    corr_zi, p_zi = Rbf(lon2_mesh.ravel(), lat2_mesh.ravel(),corr_arr.ravel()), Rbf(lon2_mesh.ravel(), lat2_mesh.ravel(),p_arr.ravel())
    corr_z, p_z = corr_zi(lon1_mesh,lat1_mesh), p_zi(lon1_mesh, lat1_mesh)
    mask_corr, mask_p = np.where(mask_, corr_z, np.nan), np.where(mask_, p_z, np.nan)
    mask_corr1, mask_p1 = mask_corr.reshape(lon1_mesh.shape), mask_p.reshape(lon1_mesh.shape)
    print(np.isnan(mask_corr1).all())#np.nanmax(mask_corr1), np.nanmin(mask_corr1)

    fig1, ax1 = plt.subplots(1,1,figsize=(8,6), subplot_kw={'projection': cc.PlateCarree()})
    c1 = ax1.contourf(lon1_mesh, lat1_mesh, mask_corr1, levels=np.arange(-1,1.1,0.2), cmap='coolwarm')
    ax1.contourf(lon1_mesh, lat1_mesh, mask_p1, levels=[0,0.05], hatches=['....'],colors='none',zorder=4,linewidths=0.6)

    ax1.set_extent([88, 114, 22, 38], crs=cc.PlateCarree())  # 20 85 40 115
    ax1.set_xticks(np.arange(90, 115, 5))
    ax1.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'], fontname='Times New Roman', fontsize=12)
    ax1.set_yticks(np.arange(25, 39, 5))
    ax1.set_yticklabels(['25°N', '30°N', '35°N'], fontname='Times New Roman', fontsize=12)
    shp2_.plot(ax=ax1,edgecolor='grey', facecolor='none',alpha=0.5,zorder=2)
    shp_.plot(ax=ax1,edgecolor='k', facecolor='none',alpha=0.5,zorder=2)
    fig1.colorbar(c1, orientation='vertical',shrink=0.75,fraction=0.1, pad=0.03, ticks=[-1,-0.8,-0.6,-0.4,-0.2,0,0.2,0.4,0.6,0.8,1], format='%0.1f')
    plt.tight_layout()
    fig1.savefig(r'D:\FD\pic\水文气象要素pic\土壤湿度与其他要素相关系数的空间分布\长江上游流域-%s_与土壤湿度相关系数分布.jpg'%(list(li.data_vars.keys())[0]), dpi=300)
    #plt.show()
