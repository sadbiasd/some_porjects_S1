# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import xarray as xr
import os
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
from shapely.geometry import shape,Point
import cartopy.feature as cf
from pykrige.ok import OrdinaryKriging
from scipy.interpolate import griddata,Rbf
from sklearn.preprocessing import MinMaxScaler
import rioxarray
import glob
import ast
import matplotlib
matplotlib.use('TkAgg')

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']

re_dir =r'D:\FD\pic'
#freq sum，intensity、duration、onset_v mean
def freq_sum(shp_path1,shp_path2,file_path,var_l,shp_file):
    shp1 = gpd.read_file(shp_path1)
    shp2 = gpd.read_file(shp_path2)
    shp3 = gpd.read_file(shp_file)
    # if shp3.crs != "EPSG:4326":
    #     shp3 = shp3.to_crs(epsg=4326)
    df = pd.read_csv(file_path,index_col=0,header=0)
    print(df)
    # df = df.groupby(['lat','lon'],as_index=False)[var_l[0]].sum()
    # print(df)

    # lat_val,lon_val = np.unique(df['lat']),np.unique(df['lon'])
    # lat1,lon1 = np.meshgrid(lat_val,lon_val)
    mask1 = ~np.isnan(df[var_l[0]].values )
    filter_lat,filter_lon,filter_val = df['lat'].values[mask1],df['lon'].values[mask1],df[var_l[0]].values[mask1]
    print(filter_lat)
    #print(filter_lat,filter_lon,filter_val)
    lat_inter,lon_inter = np.linspace(df['lat'].values.min(),df['lat'].values.max(),200),np.linspace(df['lon'].values.min(),df['lon'].values.max(),200)
    lons,lats = np.meshgrid(lon_inter,lat_inter)
    lon2,lat2 = np.meshgrid(np.unique(df['lon'].values),np.unique(df['lat'].values))
    n = np.zeros((len(np.unique(df['lon'].values)),len(np.unique(df['lat'].values))))
    # for i1 ,lat_i in enumerate(np.unique(df['lon'].values)):
    #     for i2 ,lon_i in enumerate(np.unique(df['lat'].values)):
    #         target_ = df[(df['lon'] == lat_i) & (df['lat'] == lon_i)]
    #         #print(target_['freq'].values.shape)
    #         n[i1,i2] = target_['freq'].values

    # rbf1 = Rbf(filter_lat,filter_lon,filter_val,function='multiquadric',smooth=0.05)
    # z1 = rbf1(lats,lons)
    # z1_da = xr.DataArray(z1,coords=[lat_inter,lon_inter],dims=['lat','lon'] )
    rbf2 = Rbf(filter_lon, filter_lat, filter_val, function='multiquadric', smooth=0.05)
    z2 = rbf2(lons, lats)
    z2_da = xr.DataArray(z2, coords=[lat_inter, lon_inter], dims=['lat', 'lon'])
    z2_da = z2_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
    z2_da = z2_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
    #geometries = shp3.geometry.values
    z2_clip = z2_da.rio.clip(shp3.geometry.values, shp3.crs, drop=True)
    print(z2_da.values.max(),z2_da.values.min())
    lat_clip,lon_clip = z2_clip['lat'].values,z2_clip['lon'].values
    lon1,lat1 = np.meshgrid(lon_clip,lat_clip)

    fig,ax = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([88, 114, 22, 38],crs=ccrs.PlateCarree())#20 85 40 115
    ax.set_xticks(np.arange(90, 115, 5))
    ax.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'], fontname='Times New Roman', fontsize=10)
    ax.set_yticks(np.arange(25, 39, 5))
    ax.set_yticklabels(['25°N', '30°N', '35°N'],fontname='Times New Roman',fontsize=10)
    norm = matplotlib.colors.Normalize(vmin=0, vmax=10)  # 设置colorbar显示的最大最小
    # vmin,vmax = 0,200

    ac = ax.contourf(lon1,lat1,z2_clip,norm=norm,cmap='Spectral_r',levels=[0,2,4,6,8,10], extend='both', transform=ccrs.PlateCarree())#np.arange(0,21,4)  20,81,10 levels=np.arange(0,21,4)   RdYlGn_r  np.concatenate((np.arange(0,30,5),np.arange(30,300,20)))  [0,2,4,6,8,10] np.arange(0,20,5)
#lon2,lat2,n
    shp1_feature = cf.ShapelyFeature(shp1.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
    ax.add_feature(shp1_feature)
    shp2_feature = cf.ShapelyFeature(shp2.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=0)
    ax.add_feature(shp2_feature)
    shp3_feature = cf.ShapelyFeature(shp3.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
    ax.add_feature(shp3_feature)

    cb_pos = fig.add_axes([0.15, 0.05, 0.7, 0.02])
    cb = plt.colorbar(ac, cax=cb_pos, orientation='horizontal', shrink=0.75, aspect=20, fraction=0.03, pad=0.02)
    #plt.savefig(r'D:\FD\sd_3d_city21.png')#os.path.join(re_dir,'sd_freq_3d_city.png')
    plt.show()

def freq_mean(shp_path1,shp_path2,file_path,var_l,shp_file):
    shp1 = gpd.read_file(shp_path1)
    shp2 = gpd.read_file(shp_path2)
    shp3 = gpd.read_file(shp_file)
    if shp1.crs != "EPSG:4326":
        shp1 = shp1.to_crs(epsg=4326)
    df = pd.read_csv(file_path,index_col=0,header=0)
    df['freq_mean'] = df['freq'] / 45 #df.groupby(['lat','lon'],as_index=False)[var_l[0]].mean()
    print(df)

    # lat_val,lon_val = np.unique(df['lat']),np.unique(df['lon'])
    # lat1,lon1 = np.meshgrid(lat_val,lon_val)

    mask1 = ~np.isnan(df[var_l[4]].values)
    filter_lat, filter_lon, filter_val = df['lat'].values[mask1], df['lon'].values[mask1], df[var_l[4]].values[mask1]
    # print(filter_lat,filter_lon,filter_val)
    lat_inter, lon_inter = np.linspace(df['lat'].values.min(), df['lat'].values.max(), 200), np.linspace(df['lon'].values.min(), df['lon'].values.max(), 200)
    lons, lats = np.meshgrid(lon_inter, lat_inter)

    rbf1 = Rbf(filter_lon, filter_lat, filter_val, function='multiquadric', smooth=0.05)
    z1 = rbf1(lons, lats)
    z1_da = xr.DataArray(z1, coords=[lon_inter, lat_inter], dims=['lon', 'lat'])
    z1_da = z1_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
    z1_da = z1_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84
    z1_clip = z1_da.rio.clip(shp3.geometry, shp3.crs, drop=True)
    print(z1_da.values.max(), z1_da.values.min())
    level = [0,0.1,0.2,0.3,0.4,0.5]  # ,2.2,2.4    ,1.2,1.4,1.6,1.8   0.05, 0.1, 0.15, 0.2, 0.25    1.0,1.2,1.4,1.6,1.8,2.0
    lat_clip, lon_clip = z1_clip['lat'].values, z1_clip['lon'].values
    lon1, lat1 = np.meshgrid(lon_clip, lat_clip)

    fig,ax = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([88, 114, 22, 38],crs=ccrs.PlateCarree())#20 85 40 115
    ax.set_xticks(np.arange(90, 115, 5))
    ax.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'], fontname='Times New Roman', fontsize=10)
    ax.set_yticks(np.arange(25, 39, 5))
    ax.set_yticklabels(['25°N', '30°N', '35°N'],fontname='Times New Roman',fontsize=10)
    norm = matplotlib.colors.Normalize(vmin=0, vmax=0.5)  # 设置colorbar显示的最大最小

    ac = ax.contourf(lon1,lat1,z1_clip.T,norm=norm,cmap='Spectral_r',levels=level, extend='both', transform=ccrs.PlateCarree())#  RdYlGn_r  np.concatenate((np.arange(0,0.5,0.1),np.arange(0.5,6.0,0.2)))

    shp1_feature = cf.ShapelyFeature(shp1.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
    ax.add_feature(shp1_feature)
    shp2_feature = cf.ShapelyFeature(shp2.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=0)
    ax.add_feature(shp2_feature)
    shp3_feature = cf.ShapelyFeature(shp3.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
    ax.add_feature(shp3_feature)

    cb_pos = fig.add_axes([0.15, 0.05, 0.7, 0.02])
    cb = plt.colorbar(ac, cax=cb_pos, orientation='horizontal', shrink=0.75, aspect=20, fraction=0.03, pad=0.02)
    #plt.savefig(r'D:\FD\fd_freq_mean_city17.png')#os.path.join(re_dir,'sd_freq_mean_3d_basin.png')
    plt.show()

#convert list to float
def convert_(L1):
    l1 = []
    for cell in L1:
        if isinstance(cell,str):
            cell = ast.literal_eval(cell)
            for i in cell:
                l1.append(i)
    print(l1)
    if l1:
        l1_mean = sum(l1) / len(l1)
        return l1_mean
    else:
        l1_mean = 0
        return l1_mean

def relu(z):
    return np.maximum(0,z)

def len_mean(shp_path1, shp_path2,shp_file3, file_path, fig1, ax1,title_na, var_l, need_colorbar=0):
    shp1 = gpd.read_file(shp_path1)
    shp2 = gpd.read_file(shp_path2)
    shp3 = gpd.read_file(shp_file3)
    # if shp1.crs != "EPSG:4326":
    #     shp1 = shp1.to_crs(epsg=4326)
    df = pd.read_csv(file_path, index_col=0, header=0)
    # print(df['fd.length'],df['fd.length'].values)
    # for i in range(1, 4):
    df = df.groupby(['lat', 'lon'], as_index=False)[var_l[1]].agg(convert_)
    print(df)
    #df = df.groupby(['lat', 'lon'], as_index=False).agg({'fd.length': [np.mean], 'fd.severity': [np.mean] , 'fd.onset_v':[np.mean]})
    #df = df.groupby(['lat', 'lon'], as_index=False)[['fd.length','fd.severity','fd.onset_v']].mean()#numeric_only=True
        # lat_val,lon_val = np.unique(df['lat']),np.unique(df['lon'])
        # lat1,lon1 = np.meshgrid(lat_val,lon_val)
    mask1 = ~np.isnan(df[var_l[1]].values)
    filter_lat, filter_lon, filter_val = df['lat'].values[mask1], df['lon'].values[mask1], df[var_l[1]].values[mask1]
    lat_inter, lon_inter = np.linspace(df['lat'].values.min(), df['lat'].values.max(), 200), np.linspace(df['lon'].values.min(), df['lon'].values.max(), 200)
    lons, lats = np.meshgrid(lon_inter, lat_inter)

    rbf2 = Rbf(filter_lon, filter_lat, filter_val, function='multiquadric', smooth=0.05)
    z2 = rbf2(lons, lats)
    z2 = relu(z2)
    z2_da = xr.DataArray(z2, coords=[lat_inter, lon_inter], dims=['lat', 'lon'])
    z2_da = z2_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
    z2_da = z2_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84
    z2_clip = z2_da.rio.clip(shp3.geometry, shp3.crs)
    var_max,var_min = z2_da.values.max(),z2_da.values.min()
    print(var_max,var_min)
    level = np.arange(4,25,4)
    lat_clip, lon_clip = z2_clip['lat'].values, z2_clip['lon'].values
    lon1, lat1 = np.meshgrid(lon_clip, lat_clip)

    #fig1, ax1 = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    ax1.set_extent([88, 114, 22, 38], crs=ccrs.PlateCarree())  # 20 85 40 115
    ax1.set_xticks(np.arange(90, 115, 5))
    ax1.set_xticklabels(['90°E', '95°E', '100°E','105°E', '110°E'], fontname='Times New Roman', fontsize=16)
    ax1.set_yticks(np.arange(25, 39, 5))
    ax1.set_yticklabels([ '25°N', '30°N', '35°N'], fontname='Times New Roman', fontsize=16)
    ax1.set_title(title_na, fontsize=20,loc='left')

    ac1 = ax1.contourf(lon1, lat1, z2_clip, levels=level, cmap='OrRd', extend='both',transform=ccrs.PlateCarree())

    shp1_feature = cf.ShapelyFeature(shp1.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
    ax1.add_feature(shp1_feature)
    shp2_feature = cf.ShapelyFeature(shp2.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=0)
    ax1.add_feature(shp2_feature)
    shp3_feature = cf.ShapelyFeature(shp3.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=2)
    ax1.add_feature(shp3_feature)

    if need_colorbar == 1:
        cb_pos1 = fig1.add_axes([0.15, 0.67, 0.7, 0.01])#
        cb1 = fig1.colorbar(ac1, cax=cb_pos1, orientation='horizontal', shrink=0.75, aspect=20, fraction=0.03, pad=0.02)
        cb1.ax.tick_params(labelsize=16)
    #plt.savefig(os.path.join(re_dir,'79sd_len_6.png'))
    #plt.show()

def se_mean(shp_path1, shp_path2,shp_path3,file_path,fig1,ax1,title_na,var_l, colorb1=0):
    shp1 = gpd.read_file(shp_path1)
    shp2 = gpd.read_file(shp_path2)
    shp3 = gpd.read_file(shp_path3)
    # if shp1.crs != "EPSG:4326":
    #     shp1 = shp1.to_crs(epsg=4326)
    df = pd.read_csv(file_path, index_col=0, header=0)
    # print(df['fd.length'],df['fd.length'].values)
    # for i in range(1, 4):
    df = df.groupby(['lat', 'lon'], as_index=False)[var_l[2]].agg(convert_)
    print(df)
    #df = df.groupby(['lat', 'lon'], as_index=False).agg({'fd.length': [np.mean], 'fd.severity': [np.mean] , 'fd.onset_v':[np.mean]})
    #df = df.groupby(['lat', 'lon'], as_index=False)[['fd.length','fd.severity','fd.onset_v']].mean()#numeric_only=True
        # lat_val,lon_val = np.unique(df['lat']),np.unique(df['lon'])
        # lat1,lon1 = np.meshgrid(lat_val,lon_val)
    mask1 = ~np.isnan(df[var_l[2]].values)
    filter_lat, filter_lon, filter_val = df['lat'].values[mask1], df['lon'].values[mask1], 40 - df[var_l[2]].values[mask1]
    lat_inter, lon_inter = np.linspace(df['lat'].values.min(), df['lat'].values.max(), 200), np.linspace(df['lon'].values.min(), df['lon'].values.max(), 200)
    lats, lons = np.meshgrid(lat_inter, lon_inter)

    rbf2 = Rbf(filter_lat, filter_lon, filter_val, function='multiquadric', smooth=0.05)
    z2 = rbf2(lats, lons)
    z2 = relu(z2)
    z2_da = xr.DataArray(z2, coords=[lat_inter, lon_inter], dims=['lat', 'lon'])
    z2_da = z2_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
    z2_da = z2_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84
    z2_clip = z2_da.rio.clip(shp3.geometry, shp3.crs)
    var_max,var_min = z2_da.values.max(),z2_da.values.min()
    print(var_max,var_min)
    level = np.arange(20,37,2)#[11.5,12,12.5,13,13.5,14]
    lat_clip, lon_clip = z2_clip['lat'].values, z2_clip['lon'].values
    lon1, lat1 = np.meshgrid(lon_clip, lat_clip)

    #fig1, ax1 = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    ax1.set_extent([88, 114, 22, 38], crs=ccrs.PlateCarree())  # 20 85 40 115
    ax1.set_xticks(np.arange(90, 115, 5))
    ax1.set_xticklabels(['90°E', '95°E', '100°E','105°E', '110°E'], fontname='Times New Roman', fontsize=16)
    ax1.set_yticks(np.arange(25, 39, 5))
    ax1.set_yticklabels([ '25°N', '30°N', '35°N'], fontname='Times New Roman', fontsize=16)
    ax1.set_title(title_na, loc='left', fontsize=20)

    ac1 = ax1.contourf(lon1, lat1, z2_clip, levels=level, cmap='OrRd', extend='both',transform=ccrs.PlateCarree())

    shp1_feature = cf.ShapelyFeature(shp1.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=1)
    ax1.add_feature(shp1_feature)
    shp2_feature = cf.ShapelyFeature(shp2.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=0)
    ax1.add_feature(shp2_feature)
    shp3_feature = cf.ShapelyFeature(shp3.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=2)
    ax1.add_feature(shp3_feature)

    if colorb1 == 1:
        cb_pos1 = fig1.add_axes([0.15, 0.35, 0.7, 0.01])
        cb1 = plt.colorbar(ac1, cax=cb_pos1, orientation='horizontal', shrink=0.75, aspect=20, fraction=0.03, pad=0.02)
        cb1.ax.tick_params(labelsize=16)
    #plt.savefig(os.path.join(re_dir,'79sd_se_6.png'))
    #plt.show()

def v_mean(shp_path1, shp_path2,shp_path3, file_path, fig1, ax1, title_na, var_l, need_colorb=0):
    shp1 = gpd.read_file(shp_path1)
    shp2 = gpd.read_file(shp_path2)
    shp3 = gpd.read_file(shp_path3)
    # if shp1.crs != "EPSG:4326":
    #     shp1 = shp1.to_crs(epsg=4326)
    df = pd.read_csv(file_path, index_col=0, header=0)
    # print(df['fd.length'],df['fd.length'].values)
    # for i in range(1, 4):
    df = df.groupby(['lat', 'lon'], as_index=False)[var_l[3]].agg(convert_)
    print(df)
    #df = df.groupby(['lat', 'lon'], as_index=False).agg({'fd.length': [np.mean], 'fd.severity': [np.mean] , 'fd.onset_v':[np.mean]})
    #df = df.groupby(['lat', 'lon'], as_index=False)[['fd.length','fd.severity','fd.onset_v']].mean()#numeric_only=True
        # lat_val,lon_val = np.unique(df['lat']),np.unique(df['lon'])
        # lat1,lon1 = np.meshgrid(lat_val,lon_val)
    mask1 = ~np.isnan(df[var_l[3]].values)
    filter_lat, filter_lon, filter_val = df['lat'].values[mask1], df['lon'].values[mask1], df[var_l[3]].values[mask1]
    lat_inter, lon_inter = np.linspace(df['lat'].values.min(), df['lat'].values.max(), 200), np.linspace(df['lon'].values.min(), df['lon'].values.max(), 200)
    lats, lons = np.meshgrid(lat_inter, lon_inter)

    rbf2 = Rbf(filter_lat, filter_lon, filter_val, function='multiquadric', smooth=0.05)
    z2 = rbf2(lats, lons)
    z2 = relu(z2)
    z2_da = xr.DataArray(z2, coords=[lat_inter, lon_inter], dims=['lat', 'lon'])
    z2_da = z2_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
    z2_da = z2_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84
    z2_clip = z2_da.rio.clip(shp3.geometry, shp3.crs)
    var_max,var_min = z2_da.values.max(),z2_da.values.min()
    print(var_max,var_min)
    level = [5,6,7,8,9,10]
    lat_clip, lon_clip = z2_clip['lat'].values, z2_clip['lon'].values
    lon1, lat1 = np.meshgrid(lon_clip, lat_clip)

    #fig1, ax1 = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    ax1.set_extent([88, 114, 22, 38], crs=ccrs.PlateCarree())  # 20 85 40 115
    ax1.set_xticks(np.arange(90, 115, 5))
    ax1.set_xticklabels(['90°E', '95°E', '100°E','105°E', '110°E'], fontname='Times New Roman', fontsize=16)
    ax1.set_yticks(np.arange(25, 39, 5))
    ax1.set_yticklabels([ '25°N', '30°N', '35°N'], fontname='Times New Roman', fontsize=16)
    ax1.set_title(title_na, loc='left', fontsize=20)

    ac1 = ax1.contourf(lon1, lat1, z2_clip, levels=level, cmap='OrRd', extend='both',transform=ccrs.PlateCarree())

    shp1_feature = cf.ShapelyFeature(shp1.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
    ax1.add_feature(shp1_feature)
    shp2_feature = cf.ShapelyFeature(shp2.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=0)
    ax1.add_feature(shp2_feature)
    shp3_feature = cf.ShapelyFeature(shp3.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=2)
    ax1.add_feature(shp3_feature)

    cb_pos1 = fig1.add_axes([0.1, 0.02, 0.3, 0.01])
    cb1 = plt.colorbar(ac1, cax=cb_pos1, orientation='horizontal', shrink=0.75, aspect=20, fraction=0.03, pad=0.02)
    cb1.ax.tick_params(labelsize=16)
    #plt.savefig(os.path.join(re_dir,'79sd_v_6.png'))
    #plt.show()

#freq_sum(shp1_path,shp2_path,file_path2,var_l2,shp_file1)
#freq_mean(shp1_path,shp2_path,file_path1,var_l1,shp_file1)
# len_mean(shp1_path,shp2_path,file_path2,var_l2)
# se_mean(shp1_path,shp2_path,file_path2,var_l2)
# v_mean(shp1_path,shp2_path,file_path1,var_l1)
def sum_distribution_draw(shp_path1,shp_path2,file_path,var_l,shp_file, fig, ax, norm, lev, cb_pi,t, color1,f1):
    shp1 = gpd.read_file(shp_path1)
    shp2 = gpd.read_file(shp_path2)
    shp3 = gpd.read_file(shp_file)
    # if shp3.crs != "EPSG:4326":
    #     shp3 = shp3.to_crs(epsg=4326)
    df = pd.read_csv(file_path,index_col=0,header=0)
    #print(df)
    # df = df.groupby(['lat','lon'],as_index=False)[var_l[0]].sum()
    # print(df)

    # lat_val,lon_val = np.unique(df['lat']),np.unique(df['lon'])
    # lat1,lon1 = np.meshgrid(lat_val,lon_val)
    mask1 = ~np.isnan(df[var_l[0]].values )
    filter_lat,filter_lon,filter_val = df['lat'].values[mask1],df['lon'].values[mask1],df[var_l[0]].values[mask1]
    #print(filter_lat)
    #print(filter_lat,filter_lon,filter_val)
    lat_inter,lon_inter = np.linspace(df['lat'].values.min(),df['lat'].values.max(),200),np.linspace(df['lon'].values.min(),df['lon'].values.max(),200)
    lons,lats = np.meshgrid(lon_inter,lat_inter)
    lon2,lat2 = np.meshgrid(np.unique(df['lon'].values),np.unique(df['lat'].values))
    n = np.zeros((len(np.unique(df['lon'].values)),len(np.unique(df['lat'].values))))

    rbf2 = Rbf(filter_lon, filter_lat, filter_val, function='multiquadric', smooth=0.05)
    z2 = rbf2(lons, lats)
    #标准化
    s_ = MinMaxScaler()
    normalized_z2 = s_.fit_transform(z2)
    print(np.max(normalized_z2), np.min(normalized_z2))
    z2_da = xr.DataArray(z2, coords=[lat_inter, lon_inter], dims=['lat', 'lon'])
    z2_da = z2_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
    z2_da = z2_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
    #geometries = shp3.geometry.values
    z2_clip = z2_da.rio.clip(shp3.geometry.values, shp3.crs, drop=True)
    #print(z2_clip.values.max(),z2_clip.values.min())
    lat_clip,lon_clip = z2_clip['lat'].values,z2_clip['lon'].values
    lon1,lat1 = np.meshgrid(lon_clip,lat_clip)

    #fig,ax = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([88, 114, 22, 38],crs=ccrs.PlateCarree())#20 85 40 115
    ax.set_xticks(np.arange(90, 115, 5))
    ax.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'], fontname='Times New Roman', fontsize=16)
    ax.set_yticks(np.arange(25, 39, 5))
    ax.set_yticklabels(['25°N', '30°N', '35°N'],fontname='Times New Roman',fontsize=16)
    #norm = matplotlib.colors.Normalize(vmin=0, vmax=10)  # 设置colorbar显示的最大最小
    # vmin,vmax = 0,200


    ac = ax.contourf(lon1,lat1,z2_clip,norm=norm,cmap=color1,levels=lev, extend='both', transform=ccrs.PlateCarree())#np.arange(0,21,4)  20,81,10 levels=np.arange(0,21,4)   RdYlGn_r  np.concatenate((np.arange(0,30,5),np.arange(30,300,20)))  [0,2,4,6,8,10] np.arange(0,20,5)
#lon2,lat2,n  [0,2,4,6,8,10]  'Spectral_r'
    if f1 == 1:
        filter_val3 = df[var_l[1]].values[mask1]
        rbf3 = Rbf(filter_lon, filter_lat, filter_val3, function='multiquadric', smooth=0.05)
        z3 = rbf3(lons, lats)
        z3_da = xr.DataArray(z3, coords=[lat_inter, lon_inter], dims=['lat', 'lon'])
        z3_da = z3_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
        z3_da = z3_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
        # geometries = shp3.geometry.values
        z3_clip = z3_da.rio.clip(shp3.geometry.values, shp3.crs, drop=True)
        ax.contourf(lon1, lat1, z3_clip, levels=[0,0.1], transform=ccrs.PlateCarree(), colors='none',hatches=['....'], linewidths=0.6, zorder=3)

    shp1_feature = cf.ShapelyFeature(shp1.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
    ax.add_feature(shp1_feature)
    shp2_feature = cf.ShapelyFeature(shp2.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=0)
    ax.add_feature(shp2_feature)
    shp3_feature = cf.ShapelyFeature(shp3.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
    ax.add_feature(shp3_feature)

    cb_pos = fig.add_axes(cb_pi)#[0.15, 0.05, 0.7, 0.02]
    cb = plt.colorbar(ac, cax=cb_pos, orientation='vertical', shrink=0.75, aspect=20, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=16)
    ax.set_title(t,loc='left', fontsize=20)
    #plt.savefig(r'D:\FD\sd_3d_city21.png')#os.path.join(re_dir,'sd_freq_3d_city.png')
    #plt.show()


if __name__ == '__main__':
    shp1_path = r'D:\yilw\FD\data_\Ytz_upper\Ytz_up.shp'
    shp2_path = r'D:\yilw\FD\data_\China_shp\province_shp\province.shp'
    shp_file = r'D:\yilw\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\polygon_clip.shp'
    shp_file1 = r'D:\yilw\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp'
    # shp2_path = r'D:\2024tri\世界国家\China\Export_Output.shp'
    file_path1 = r'D:\yilw\FD\fd_grid_freq仅长江上游内格点_0214.csv'
    file_path2 = r'D:\yilw\FD\file_re\drought_event_protype\fd_1979_6.csv'
    var_l1 = [u'freq', u'fd.length', u'fd.severity', u'fd.onset_v', u'freq_mean']
    var_l2 = [u'fd.freq', u'fd.length', u'fd.severity', u'fd.onset_v', u'freq_mean']
    file_path4 = r'D:\yilw\FD\sd_grid_freq仅长江上游内格点_0214.csv'
    file_path3 = r'D:\yilw\FD\file_re\drought_event_protype\sd_1979_5.csv'
    var_l3 = [u'sd.freq', u'sd.length', u'sd.severity', u'fd.onset_v', u'freq_mean']
    var_l4 = [u'freq', u'sd.length', u'sd.severity', u'fd.onset_v', u'freq_mean']

    # #一维特征
    # # fig_1d,ax1d = plt.subplots(1,2,figsize=(8,4),subplot_kw={'projection': ccrs.PlateCarree()})
    # fig_1d, ax1d = plt.subplots(1, 1, figsize=(4, 4), subplot_kw={'projection': ccrs.PlateCarree()})
    # v_mean(shp1_path,shp2_path,shp_file1,file_path2,fig_1d,ax1d,'(a) 骤旱',var_l2)
    # #se_mean(shp1_path, shp2_path,shp_file1, file_path3, fig_1d, ax1d[1],'(b)缓旱', var_l4, colorb1=1)
    # plt.tight_layout()
    # #plt.savefig(r'D:\FD\pic\干旱特征\1dfd_onsetspeed_dis.jpg', dpi=300)
    # plt.show()

    # #一维&三维比较分布图
    # fig1,ax1 = plt.subplots(2,2,figsize=((9,6)), subplot_kw={'projection': ccrs.PlateCarree()})
    # plt.subplots_adjust(wspace=0.3, hspace=0.1)
    # norm1, norm2, norm3, norm4 = matplotlib.colors.Normalize(vmin=0, vmax=40), matplotlib.colors.Normalize(vmin=20, vmax=80), matplotlib.colors.Normalize(vmin=0, vmax=20), matplotlib.colors.Normalize(vmin=0, vmax=20)
    # l1, l2, l3, l4 = np.arange(0,41,4), np.arange(20,81,10), np.arange(0,21,4), np.arange(0,21,4)
    # normi, li = matplotlib.colors.Normalize(vmin=0, vmax=1), [0,0.2,0.4,0.6,0.8,1]
    # cb_p1, cb_p2, cb_p3, cb_p4 = [0.47+0.44, 0.57, 0.01, 0.27], [0.47, 0.57, 0.01, 0.27], [0.47+0.44, 0.16, 0.01, 0.27], [0.47, 0.16, 0.01, 0.27]
    # sum_distribution_draw(shp1_path,shp2_path,file_path2,var_l2,shp_file1, fig1, ax1[0,0],norm2, l2, cb_p2,'(a)', 'Spectral_r',0)
    # sum_distribution_draw(shp1_path,shp2_path,file_path1,var_l1,shp_file1, fig1, ax1[0,1],norm1, l1, cb_p1,'(b)', 'Spectral_r',0)
    # sum_distribution_draw(shp1_path,shp2_path,file_path4,var_l4,shp_file1, fig1, ax1[1,1],norm3, l3, cb_p3,'(d)', 'Spectral_r',0)
    # sum_distribution_draw(shp1_path,shp2_path,file_path3,var_l3,shp_file1, fig1, ax1[1,0],norm4, l4, cb_p4,'(c)', 'Spectral_r',0)
    # plt.savefig(r'D:\FD\pic\干旱特征\fsd_sum_dis(3d事件的格点仅取长江上游内)1108.jpg', dpi=300)
    # plt.show()

    #三维事件分段
    # fig1,ax1 = plt.subplots(3,2, figsize=((9,9)), subplot_kw={'projection': ccrs.PlateCarree()})
    # ax1[2,1].axis('off')
    # plt.subplots_adjust(wspace=0.2, hspace=0.15)
    # files = glob.glob(r'D:\FD\sd_grid_freq([0-9][0-9][0-9][0-9]-[0-9][0-9][0-9][0-9])仅长江上游内格点.csv')
    # yr_range = ['(a) 1979-1987', '(b) 1988-1996', '(c) 1997-2005', '(d) 2006-2014', '(e) 2015-2023']
    # norm1, l1 = matplotlib.colors.Normalize(vmin=0, vmax=5), np.arange(0,6,1)
    # for indi, fi in enumerate(files):
    #     rown, coln = indi // 2, indi % 2
    #     cb_p4 = [0.92, 0.15, 0.015, 0.7]
    #     sum_distribution_draw(shp1_path, shp2_path, fi, var_l3, shp_file1, fig1, ax1[rown, coln], norm1, l1, cb_p4, yr_range[indi],'Spectral_r',0)
    # plt.savefig(r'D:\FD\pic\sd_sum_dis分时段(3d事件的格点仅取长江上游内）.jpg', dpi=300)
    # plt.show()


    # #三维事件趋势
    # fig1,ax1 = plt.subplots(1,2, figsize=((9,3)), subplot_kw={'projection': ccrs.PlateCarree()})
    # var_l = [u'trend', u'p_value']
    # fd_trend, sd_trend = r'D:\yilw\FD\fd_grid_trend仅长江上游内格点_0214_全部事件.csv', r'D:\yilw\FD\sd_grid_trend仅长江上游内格点_0214_全部事件.csv'
    # normi, li, cb_pi = matplotlib.colors.Normalize(vmin=-0.5, vmax=0.5), np.arange(-0.5,0.51,0.1), [0.92,0.15,0.01,0.7]
    # sum_distribution_draw(shp1_path,shp2_path,fd_trend,var_l,shp_file1, fig1, ax1[0],normi, li, cb_pi,'(a)骤旱', 'coolwarm',1)
    # sum_distribution_draw(shp1_path,shp2_path,sd_trend,var_l,shp_file1, fig1, ax1[1],normi, li, cb_pi,'(b)缓旱', 'coolwarm',1)
    # plt.savefig(r'D:\yilw\FD\pic\干旱特征\3d_fsd_freq_trend0215.jpg', dpi=300)
    # plt.show()


    #事件分类
    # fig1,ax1 = plt.subplots(2,2,figsize=((9,6)), subplot_kw={'projection': ccrs.PlateCarree()})
    # plt.subplots_adjust(wspace=0.3, hspace=0.1)
    # norm1, norm2, norm3, norm4 = matplotlib.colors.Normalize(vmin=0, vmax=10), matplotlib.colors.Normalize(vmin=0, vmax=10), matplotlib.colors.Normalize(vmin=0, vmax=10), matplotlib.colors.Normalize(vmin=0, vmax=10)
    # l1, l2, l3, l4 = np.arange(0,11,2), np.arange(0,11,2), np.arange(0,11,2), np.arange(0,11,2)
    # normi, li = matplotlib.colors.Normalize(vmin=0, vmax=1), [0,0.2,0.4,0.6,0.8,1]
    # cb_p1, cb_p2, cb_p3, cb_p4 = [0.47+0.44, 0.57, 0.01, 0.27], [0.47, 0.57, 0.01, 0.27], [0.47+0.44, 0.16, 0.01, 0.27], [0.47, 0.16, 0.01, 0.27]
    # fd_df2_1, fd_df2_0 = r'D:\FD\pic\水文气象要素pic\fd二类_gridfreq.csv',r'D:\FD\pic\水文气象要素pic\fd一类_gridfreq.csv'
    # sd_df2_1, sd_df2_0 = r'D:\FD\pic\水文气象要素pic\sd二类_gridfreq.csv',r'D:\FD\pic\水文气象要素pic\sd一类_gridfreq.csv'
    # sum_distribution_draw(shp1_path,shp2_path,fd_df2_0,var_l2,shp_file1, fig1, ax1[0,0],norm2, l2, cb_p2,'(a)', 'Spectral_r',0)
    # sum_distribution_draw(shp1_path,shp2_path,fd_df2_1,var_l1,shp_file1, fig1, ax1[0,1],norm1, l1, cb_p1,'(b)', 'Spectral_r',0)
    # sum_distribution_draw(shp1_path,shp2_path,sd_df2_0,var_l4,shp_file1, fig1, ax1[1,1],norm3, l3, cb_p3,'(d)', 'Spectral_r',0)
    # sum_distribution_draw(shp1_path,shp2_path,sd_df2_1,var_l3,shp_file1, fig1, ax1[1,0],norm4, l4, cb_p4,'(c)', 'Spectral_r',0)
    # plt.show()


    # #一维 or 三维比较分布图
    # fig1,ax1 = plt.subplots(1,2,figsize=((10,5)), subplot_kw={'projection': ccrs.PlateCarree()})
    # plt.subplots_adjust(wspace=0.5)
    # norm1, norm2, norm3, norm4 = matplotlib.colors.Normalize(vmin=0, vmax=40), matplotlib.colors.Normalize(vmin=20, vmax=80), matplotlib.colors.Normalize(vmin=0, vmax=20), matplotlib.colors.Normalize(vmin=0, vmax=20)
    # l1, l2, l3, l4 = np.arange(0,41,4), np.arange(20,81,10), np.arange(0,21,4), np.arange(0,21,4)
    # normi, li = matplotlib.colors.Normalize(vmin=0, vmax=1), [0,0.2,0.4,0.6,0.8,1]
    # #cb_p1, cb_p2, cb_p3, cb_p4 = [0.47+0.44, 0.57, 0.01, 0.27], [0.47, 0.57, 0.01, 0.27], [0.47+0.44, 0.16, 0.01, 0.27], [0.47, 0.16, 0.01, 0.27]
    # cb_p1, cb_p2, cb_p3, cb_p4 = [0.445, 0.3, 0.01, 0.4], [0.445, 0.3, 0.01, 0.4], [0.47 + 0.44, 0.3, 0.01, 0.4], [0.47+0.44, 0.3, 0.01, 0.4]
    # #sum_distribution_draw(shp1_path,shp2_path,file_path2,var_l2,shp_file1, fig1, ax1[0],norm2, l2, cb_p2,'(a)骤旱', 'Spectral_r',0)
    # sum_distribution_draw(shp1_path,shp2_path,file_path1,var_l1,shp_file1, fig1, ax1[0],norm1, l1, cb_p1,'(a)骤旱', 'Spectral_r',0)
    # sum_distribution_draw(shp1_path,shp2_path,file_path4,var_l4,shp_file1, fig1, ax1[1],norm3, l3, cb_p3,'(b)缓旱', 'Spectral_r',0)
    # #sum_distribution_draw(shp1_path,shp2_path,file_path3,var_l3,shp_file1, fig1, ax1[1],norm4, l4, cb_p4,'(b)缓旱', 'Spectral_r',0)
    # #plt.tight_layout()
    # plt.savefig(r'D:\yilw\FD\pic\干旱特征\3dfsd_sum_dis0215.jpg', dpi=300)
    # plt.show()

    # # 一维特征
    # # fig_1d,ax1d = plt.subplots(1,2,figsize=(8,4),subplot_kw={'projection': ccrs.PlateCarree()})
    # fig_1d, ax1d = plt.subplots(3, 2, figsize=(15, 18), subplot_kw={'projection': ccrs.PlateCarree()})
    # ax1d[2,1].axis('off')
    # v_mean(shp1_path, shp2_path, shp_file1, file_path2, fig_1d, ax1d[2,0], '(e) 骤旱—爆发速度', var_l2)
    # se_mean(shp1_path, shp2_path,shp_file1, file_path3, fig_1d, ax1d[1,1],'(d)缓旱—干旱烈度', var_l4, colorb1=1)
    # se_mean(shp1_path, shp2_path,shp_file1, file_path2, fig_1d, ax1d[1,0],'(c)骤旱—干旱烈度', var_l2)
    # len_mean(shp1_path, shp2_path,shp_file1, file_path2, fig_1d, ax1d[0,0],'(a)骤旱—持续时间', var_l2)
    # len_mean(shp1_path, shp2_path, shp_file1, file_path3, fig_1d, ax1d[0, 1], '(b)缓旱—持续时间', var_l4, need_colorbar=1)
    # plt.tight_layout()
    # plt.savefig(r'D:\yilw\FD\pic\干旱特征\1dfsd_character_dis0405.jpg', dpi=300)
    # plt.show()

    #补充全部事件freq和high-energy的freq
    file_path5 = r'D:\yilw\FD\highenergy_fd_grid_freq仅长江上游内格点_0525.csv'
    file_path6 = r'D:\yilw\FD\highenergy_sd_grid_freq仅长江上游内格点_0525.csv'
    fig1,ax1 = plt.subplots(2,2,figsize=((18,12)), subplot_kw={'projection': ccrs.PlateCarree()})
    plt.subplots_adjust(wspace=0.3, hspace=0.1)
    norm1, norm2, norm3, norm4 = matplotlib.colors.Normalize(vmin=0, vmax=40), matplotlib.colors.Normalize(vmin=0, vmax=20), matplotlib.colors.Normalize(vmin=0, vmax=5), matplotlib.colors.Normalize(vmin=0, vmax=20)
    l1, l2, l3, l4 = np.arange(0,41,4), np.arange(0,21,4), np.arange(0,6,1), np.arange(0,21,4)
    normi, li = matplotlib.colors.Normalize(vmin=0, vmax=1), [0,0.2,0.4,0.6,0.8,1]
    cb_p1, cb_p2, cb_p3, cb_p4 = [0.47+0.44, 0.57, 0.01, 0.27], [0.47, 0.57, 0.01, 0.27], [0.47+0.44, 0.16, 0.01, 0.27], [0.47, 0.16, 0.01, 0.27]
    sum_distribution_draw(shp1_path,shp2_path,file_path1,var_l1,shp_file1, fig1, ax1[0,0],norm1, l1, cb_p2,'(a)flash drought', 'Spectral_r',0)
    sum_distribution_draw(shp1_path,shp2_path,file_path4,var_l1,shp_file1, fig1, ax1[0,1],norm4, l4, cb_p1,'(b)slow drought', 'Spectral_r',0)
    sum_distribution_draw(shp1_path,shp2_path,file_path6,var_l1,shp_file1, fig1, ax1[1,1],norm3, l3, cb_p3,'(d)high-energy slow drought', 'Spectral_r',0)
    sum_distribution_draw(shp1_path,shp2_path,file_path5,var_l1,shp_file1, fig1, ax1[1,0],norm2, l2, cb_p4,'(c)high-energy flash drought', 'Spectral_r',0)
    plt.savefig(r'D:\yilw\FD\pic_fdessay\highenergy_fsd_character_dis0525.jpg', dpi=300)
    plt.show()