# -*- coding:utf-8 -*-
import pandas as pd
import numpy as np
import xarray as xr
from windspharm.standard import VectorWind
from windspharm.tools import prep_data, recover_data, order_latdim
import calendar
import os
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cf
import geopandas as gpd

def cal_waf_by_TN(u,v,hgt, umean, vmean, hgtmean):
    #一些常量值
    #lon, lat = [j for j in np.arange(-90, 180.1, 0.25)], [i for i in np.arange(0, 80.1, 0.25)]
    lon, lat = [j for j in np.arange(60, 140.1, 0.25)], [i for i in np.arange(0, 60.1, 0.25)]
    omega = 7.292e-5
    a = 6400000
    p = 250 / 1000

    #经纬度，以弧度制进行计算
    lon_pi, lat_pi = np.array(lon)*np.pi/180, np.array(lat)*np.pi/180
    #lon_pi_grid, lat_pi_grid = np.meshgrid(lon_pi, lat_pi)
    coslat = np.cos(lat_pi).reshape((-1,1))
    dlon, dlat = np.gradient(lon_pi).reshape((1,-1)), np.gradient(lat_pi).reshape((1,-1))

    #计算准地转流函数相对于气候场的扰动：位势/科氏参数
    f = 2*omega*np.sin(lat_pi)
    hgta = hgt - hgtmean
    disturban_ = hgta / f
    ddisturban_ = np.gradient(disturban_)

    #ua, va = u - umean, v - vmean

    U_ = np.sqrt(umean**2 + vmean**2)

    #计算波作用通量
    comp_ = p*coslat/(2*U_)
    ucomp1 = umean / (a**2 * coslat**2)
    ucomp2 = (np.gradient(ddisturban_) / dlon)**2 - disturban_*(np.gradient(ddisturban_)**2/dlon**2)
    ucomp3 = vmean / (a**2 * coslat)
    ucomp4 = (np.gradient(ddisturban_) / dlon) * (np.gradient(ddisturban_) / dlat) - disturban_*(np.gradient(ddisturban_)**2/(dlon*dlat))

    vcomp1 = umean / (a ** 2 * coslat)
    vcomp2 = ucomp4
    vcomp3 = vmean / (a ** 2)
    vcomp4 = (np.gradient(ddisturban_) / dlat)** 2 - disturban_*(np.gradient(ddisturban_)**2/(dlat**2))

    fx = comp_*(ucomp1*ucomp2+ucomp3*ucomp4)
    fy = comp_*(vcomp1*vcomp2+vcomp3*vcomp4)

    #计算波源
    #u_shiftaxis, v_shiftaxis =
    vectow = VectorWind(u,v)
    abosalutevorticity_ = vectow.absolutevorticity()
    div_ = vectow.divergence()
    uchi_, vchi_ = vectow.irrotationalcomponent()
    etax_, etay_ = vectow.gradient(abosalutevorticity_)

    S_ = -abosalutevorticity_ * div_ - (uchi_ * etax_ + vchi_ * etay_)

    return S_, fx, fy


if __name__ == "__main__":
    u1, v1, hgt1 = (xr.open_dataset('/data1/data/ERA5-daily/pressure_levels/uwnd/2021/era5.uwnd.20210604.nc'),
                    xr.open_dataset('/data1/data/ERA5-daily/pressure_levels/vwnd/2021/era5.vwnd.20210604.nc'),
                    xr.open_dataset('/data1/data/ERA5-daily/pressure_levels/hgt/2021/era5.hgt.20210604.nc'))
    uds1 = u1['u'].sel(plev=250, lontitude=slice(60, 140), latitude=slice(0, 60)).values
    vds1 = v1['v'].sel(plev=250, lontitude=slice(60, 140), latitude=slice(0, 60)).values
    hgtds1 = hgt1['z'].sel(plev=250, lontitude=slice(60, 140), latitude=slice(0, 60)).values

    u_arr, v_arr, hgt_arr = np.zeros((241,321,30)), np.zeros((241,321,30)), np.zeros((241,321,30))
    for mn in range(6,7):
        for di in range(1, calendar.monthrange(2021,mn)[1]+1):
            u_dsi = xr.open_dataset(os.path.join('/data1/data/ERA5-daily/pressure_levels/uwnd/2021/','era5.uwnd.202106%d.nc'%(di)))
            v_dsi = xr.open_dataset(os.path.join('/data1/data/ERA5-daily/pressure_levels/vwnd/2021/', 'era5.vwnd.202106%d.nc'%(di)))
            hgt_dsi = xr.open_dataset(os.path.join('/data1/data/ERA5-daily/pressure_levels/hgt/2021/', 'era5.hgt.202106%d.nc'%(di)))

            uds = u_dsi['u'].sel(plev=250, lontitude=slice(60,120), latitude=slice(0,60)).values
            vds = v_dsi['v'].sel(plev=250, lontitude=slice(60, 120), latitude=slice(0, 60)).values
            hgtds = hgt_dsi['z'].sel(plev=250, lontitude=slice(60, 120), latitude=slice(0, 60)).values

            u_arr[:,:,di-1], v_arr[:,:, di-1], hgt_arr[:,:,di-1] = uds, vds, hgtds

    u_mean, v_mean, hgt_mean = np.mean(u_arr, axis=2), np.mean(v_arr, axis=2), np.mean(hgt_arr, axis=2)
    S_, fx, fy = cal_waf_by_TN(uds1, vds1, hgtds1, u_mean, v_mean, hgt_mean)

    fig, ax = plt.subplots(111, projection=ccrs.PlateCarree())
    ax.set_xticks(np.arange(60, 141, 10))
    ax.set_xticklabels(['60°E', '70°E', '80°E', '90°E', '100°E', '110°E', '120°E', '130°E', '140°E'], fontsize=18)
    ax.set_yticks(np.arange(0, 61, 10))
    ax.set_yticklabels(['EQ', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N'], fontsize=18)
    ax.add_feature(cf.BORDERS, edgecolor='grey', linewidth=0.8, zorder=1)
    ax.add_feature(cf.COASTLINE, edgecolor='grey', linewidth=0.8, zorder=1)
    ytz_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/shps/Export_Output.shp')
    ytz_shp.plot(ax=ax, edgecolor='k', facecolor='none', zorder=3, linewidth=0.8)

    lon, lat = [j for j in np.arange(60, 140.1, 0.25)], [i for i in np.arange(0, 60.1, 0.25)]
    qi_ = ax.quiver(lon, lat, fx[::10, ::10], fy[::10, ::10], angles='uv', pivot='tail',scale=100, zorder=2)
    qi_key_ = ax.quiverkey(qi_, 0.9, 1.05, 10, label=10, labelpos='S', coordinates='axes',fontproperties={'size': 16}, zorder=2)
    ci = ax.contourf(lon, lat, S_, levels=np.arange(-30,31,10), zorder=1, cmap='coolwarm', extend='both')

    plt.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/Rossby/1.jpg', dpi=300)

