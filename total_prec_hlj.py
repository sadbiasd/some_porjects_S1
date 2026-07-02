# -*- coding：utf-8 -*-
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as cc
import os
import calendar
import xarray as xr
import cartopy.feature as cf
import geopandas as gpd
from shapely.geometry import Point, MultiPoint, Polygon
from shapely.ops import voronoi_diagram
from shapely.vectorized import contains
from scipy.interpolate import Rbf



def tp_calc(yr,mn):
    tp_dir = '/data1/data/ERA5-daily/single_levels/total_precipitation'
    tp_dir1 = os.path.join(tp_dir, str(yr))
    tp_npi = np.zeros((13,17,calendar.monthrange(yr,mn)[1]))
    for di in range(1, calendar.monthrange(yr,mn)[1]+1):
        ds = xr.open_dataset(os.path.join(tp_dir1,'total_precipitation%04d_%02d_%02d.nc')%(yr,mn,di))
        dsi = ds.sel(latitude=slice(49,46),longitude=slice(131,135))
        tp_npi[:,:, di-1] = dsi['tp'].values.reshape(13,17)[::-1,:]
    tp_np1 = np.nanmean(tp_npi,axis=2)*1000
    return tp_np1
yr_l = [2001,2010,2019]
level = [[0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5],[0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5],[0,0.25,0.5,0.75,1,1.25,1.5,1.75,2],[0,0.25,0.5,0.75,1,1.25,1.5,1.75,2],
[_ for _ in np.arange(2,6.1,0.5)],[_ for _ in np.arange(0,6.1,1)],[_ for _ in np.arange(4,8.1,0.5)],[_ for _ in np.arange(1,12.1,1)],[_ for _ in np.arange(0,4.1,0.5)],[0,0.25,0.5,0.75,1,1.25,1.5,1.75,2],[0,0.25,0.5,0.75,1,1.25,1.5],[0,0.25,0.5,0.75,1,1.25,1.5,1.75,2]]
for mi in range(1,13):
    fig1, ax1 = plt.subplots(1, 3, figsize=(16,3), subplot_kw={'projection': cc.PlateCarree()})
    for ini, yi in enumerate(yr_l):
        tp_arr = tp_calc(yi,mi)
        merge_shp = gpd.read_file('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/研究区边界gis图(2)/研究区边界gis图/研究区由边界线转面.shp')
        lon1i, lat1i = np.linspace(131, 135, 200), np.linspace(46,49, 200)
        lon_25i, lat_25i = np.arange(131,135.1,0.25), np.arange(46,49.1,0.25)
        lon_25, lat_25 = np.meshgrid(lon_25i, lat_25i)
        lon_raval, lat_raval, tp_raval = lon_25.ravel(), lat_25.ravel(), tp_arr.reshape(13,17).ravel()
        lon1, lat1 = np.meshgrid(lon1i, lat1i)
        mask = contains(merge_shp.unary_union, lon1, lat1)
        print(merge_shp.unary_union.bounds)
        ax1[ini].set_extent([131, 135, 46.5, 48.5])
        ax1[ini].set_xticks(np.arange(131,135.1,1))
        ax1[ini].set_xticklabels(['131°E', '132°E', '133°E', '134°E', '135°E'], fontsize=12)
        ax1[ini].set_yticks(np.arange(46.5, 48.6, 1))
        ax1[ini].set_yticklabels(['46.5°N', '47.5°N', '48.5°N'], fontsize=12)
        ax1[ini].set_title('%04d.%02d'%(yi,mi))
        merge_shp.plot(ax=ax1[ini], edgecolor='k', facecolor='none', zorder=2)
        rbf1 = Rbf(lon_raval, lat_raval, tp_raval, method='gaussian')# dai.values.astype(float)
        z1 = rbf1(lon1, lat1)
        clipz1 = np.where(mask, z1, np.nan)
        clipped_zi1 = np.clip(clipz1, 0, None)
        print(yi,np.nanmin(clipped_zi1), np.nanmax(clipped_zi1))
        c1 = ax1[ini].contourf(lon1, lat1, clipped_zi1, cmap='GnBu', zorder=1,levels=level[mi-1], extend='max')
    cbpi = fig1.add_axes([0.9, 0.15, 0.008, 0.68])
    cbi = plt.colorbar(c1, cax=cbpi, orientation='vertical', extend='neither')
    fig1.savefig('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/研究区边界gis图(2)/%d月降水.jpg'%(mi), dpi=300)
    plt.show()


