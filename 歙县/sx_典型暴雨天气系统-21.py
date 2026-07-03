import xarray as xr
import matplotlib.pyplot as plt
import  cartopy.crs as cc
import numpy as np
import scipy.constants as cons
import matplotlib.colors as mcolors
import cartopy.feature as cf
from matplotlib.patches import Rectangle
from metpy import calc
import os
import pandas as pd
import geopandas as gpd
from scipy.interpolate import Rbf, griddata
from shapely.vectorized import contains
from datetime import datetime


# ds = xr.open_dataset('/data1/data/ERA5-daily/pressure_levels/SESR/era5.1996typical.nc')
# ds1 = ds.resample(valid_time='3D').mean()
#print(ds['valid_time'].values)


def wind_field(ds, ti):
    fig1, ax1 = plt.subplots(2,2, figsize=(16,12), subplot_kw={'projection': cc.PlateCarree()})
    ax1[1,1].axis('off')#ax1[1,0].axis('off'),
    u_850, v_850, z_850 = ds['u'].sel(pressure_level=850, latitude=slice(60,0), longitude=slice(80,160), valid_time=ti), \
                          ds['v'].sel(pressure_level=850, latitude=slice(60,0), longitude=slice(80,160), valid_time=ti), \
                          ds['z'].sel(pressure_level=850, latitude=slice(60,0), longitude=slice(80,160), valid_time=ti)
    u_500, v_500, z_500 = ds['u'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti), \
                          ds['v'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti), \
                          ds['z'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti)
    u, v, q = ds['u'].sel(latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti, pressure_level=slice(1000,300)), \
              ds['v'].sel(latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti, pressure_level=slice(1000,300)), \
              ds['q'].sel(latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti, pressure_level=slice(1000,300))
    u_850.sortby('latitude'), v_850.sortby('latitude'), z_850.sortby('latitude')
    u_500.sortby('latitude'), v_500.sortby('latitude'), z_500.sortby('latitude')
    u.sortby('latitude'), v.sortby('latitude'), q.sortby('latitude')
    
    lon, lat = u_850.longitude, u_850.latitude
    lon1, lat1 = np.meshgrid(lon, lat)
    lon_10, lat_10 = lon[::10], lat[::10]
    lon_101, lat_101 = np.meshgrid(lon_10, lat_10)

    #lon_q, lat_q = np.arange(80,160.1,0.25), np.arange(0,60.1,0.25)
    #lon_q1, lat_q1 = np.meshgrid(lon_q, lat_q)
    dx, dy = calc.lat_lon_grid_deltas(lon1, lat1)
    u_np, v_np, q_np = np.zeros((u.pressure_level.shape[0], 241, 321)), np.zeros((u.pressure_level.shape[0], 241, 321)), np.zeros((u.pressure_level.shape[0], 241, 321))
    for indi, pi in enumerate(u.pressure_level.values):
        ui, vi, qi = u.sel(pressure_level=pi), v.sel(pressure_level=pi), q.sel(pressure_level=pi)
        qu, qv = ui * qi / (cons.g*10**(-2)), vi * qi / (cons.g*10**(-2))
        qi = calc.divergence(u=qu, v=qv, dx=dx, dy=dy)
        u_np[indi,:,:], v_np[indi,:,:], q_np[indi,:,:] = qu, qv, qi
    total_q = np.trapz(q_np[::-1], u.pressure_level.values[::-1], axis=0) * 10**5
    total_qu, total_qv = np.trapz(u_np[::-1], u.pressure_level.values[::-1], axis=0) / 100, np.trapz(v_np[::-1], u.pressure_level.values[::-1], axis=0) / 100

    t_l = ['(a) 850hPa wind field', '(b) 500hPa wind field', '(c) 1000-300hPa water vapor']
    for i in range(3):
        ri, ci = i // 2, i % 2
        ax1[ri, ci].set_xticks(np.arange(80, 161, 20))
        ax1[ri, ci].set_xticklabels(['80°E', '100°E', '120°E', '140°E', '160°E'],fontsize=12)
        ax1[ri, ci].set_yticks(np.arange(0, 61, 10))
        ax1[ri, ci].set_yticklabels(['EQ', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N'],fontsize=12)
        ax1[ri, ci].add_feature(cf.COASTLINE, edgecolor='k')
        ax1[ri, ci].add_feature(cf.BORDERS, edgecolor='k')
        rect = Rectangle((117, 29), 2, 2, edgecolor='#08ff08', facecolor='none', zorder=3)  # 9900fa, alpha=0.5, 
        ax1[ri, ci].add_patch(rect)
        ax1[ri,ci].set_title(t_l[i], loc='left', fontsize=12)
        if i == 0:
            #print(np.max(z_850.values), np.min(z_850.values))
            q1 = ax1[0,0].quiver(lon_101, lat_101, u_850.values[::10,::10,], v_850.values[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=150)
            ax1[0,0].quiverkey(q1, 0.46, 0.9, 15, label='15', labelpos='S', coordinates='figure', zorder=2)
            c1 = ax1[0,0].contourf(lon1, lat1, z_850.values/(cons.g*10), cmap='GnBu', levels=np.arange(136,161,2), extend='both', zorder=1)
            z588 = ax1[0,0].contour(lon1, lat1, z_500/(cons.g*10), levels=[588], colors='#9B30FF',linewidths=1)
            plt.clabel(z588)
            cb_pos1 = fig1.add_axes([0.48,0.58,0.01,0.27])
            cbi = plt.colorbar(c1, cax=cb_pos1, orientation='vertical')
            cbi.ax.tick_params(labelsize=8)
        elif i == 1:
            #print(np.max(z_850.values), np.min(z_850.values))
            q1 = ax1[0,1].quiver(lon_101, lat_101, u_500.values[::10,::10,], v_500.values[::10, ::10], angles='uv', pivot='tail', zorder=2, scale=200)
            ax1[0,1].quiverkey(q1, 0.88, 0.9, 20, label='20', labelpos='S', coordinates='figure', zorder=2)
            c1 = ax1[0,1].contourf(lon1, lat1, z_500.values/(cons.g*10), cmap='GnBu', levels=np.arange(559, 593, 3), extend='both', zorder=1)
            z588 = ax1[0,1].contour(lon1, lat1, z_500/(cons.g*10), levels=[588], colors='#9B30FF',linewidths=1)
            plt.clabel(z588)
            cb_pos1 = fig1.add_axes([0.905,0.58,0.01,0.27])
            cbi = plt.colorbar(c1, cax=cb_pos1, orientation='vertical')
            cbi.ax.tick_params(labelsize=10)
        elif i == 2:
            print(np.max(total_q), np.min(total_q))
            q1 = ax1[1,0].quiver(lon_101, lat_101, total_qu[::10, ::10, ], total_qv[::10, ::10], angles='uv',pivot='tail', zorder=2, scale=50)
            ax1[1,0].quiverkey(q1, 0.46, 0.48, 5, label='5', labelpos='S', coordinates='figure', zorder=2)
            c1 = ax1[1,0].contourf(lon1, lat1, total_q, cmap='coolwarm', levels=np.arange(-50, 51, 10),extend='both', zorder=1)
            cb_pos1 = fig1.add_axes([0.48, 0.15, 0.01, 0.27])
            cbi = plt.colorbar(c1, cax=cb_pos1, orientation='vertical')
            cbi.ax.tick_params(labelsize=10)
    #ti_str = ti.astype(datetime).strftime('%Y-%m-%d %H:%M:%S')
    ti_str = np.datetime_as_string(ti, unit='s').replace('T', '_').replace(':', '-')
    fig1.savefig(os.path.join('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/pic/1996逐时天气系统图', '%s.jpg'%(ti_str)), dpi=300)

plev = [10, 20, 30,50, 70, 100,150, 200, 250,300, 400, 500,600, 700, 850,925, 1000]
lon_sample, lat_sample = np.arange(80,160.1,0.25), np.arange(60,-0.1,-0.25)
yr_sample, days_sample = [_ for _ in range(1980,2021)], [_ for _ in range(0,15)]
def yr_mean(mn,d1, d2):
    u_dir, v_dir = '/data1/data/ERA5-daily/pressure_levels/uwnd','/data1/data/ERA5-daily/pressure_levels/vwnd'
    hgt_dir, q_dir = '/data1/data/ERA5-daily/pressure_levels/hgt', '/data1/data/ERA5-daily/pressure_levels/shum'
    u_np,v_np,z_np,q_np = np.zeros((17,241,321,41,15)), np.zeros((17,241,321,41,15)), np.zeros((17,241,321,41,15)), np.zeros((17,241,321,41,15))
    for yr in range(1980,2021):
        u_dir1, v_dir1 = os.path.join(u_dir, str(yr)), os.path.join(v_dir, str(yr))
        hgt_dir1, q_dir1 = os.path.join(hgt_dir, str(yr)), os.path.join(q_dir, str(yr))
        cnt = 0
        for days in range(d1, d2):
            u_ds, v_ds, z_ds, q_ds = xr.open_dataset(os.path.join(u_dir1, 'era5.uwnd.%04d%02d%02d.nc'%(yr,mn,days))),\
                                     xr.open_dataset(os.path.join(v_dir1, 'era5.vwnd.%04d%02d%02d.nc'%(yr,mn,days))),\
                                     xr.open_dataset(os.path.join(hgt_dir1, 'era5.hgt.%04d%02d%02d.nc'%(yr,mn,days))),\
                                     xr.open_dataset(os.path.join(q_dir1, 'era5.shum.%04d%02d%02d.nc'%(yr,mn,days)))
            u_ds1, v_ds1, z_ds1, q_ds1 = u_ds.sel(lat=slice(0,60), lon=slice(80,160)),v_ds.sel(lat=slice(0,60), lon=slice(80,160)),\
                                         z_ds.sel(lat=slice(0,60), lon=slice(80,160)),q_ds.sel(lat=slice(0,60), lon=slice(80,160))
            u_np[:,:,:,yr-1980,cnt], v_np[:,:,:,yr-1980,cnt], z_np[:,:,:,yr-1980,cnt], q_np[:,:,:,yr-1980,cnt] = u_ds1['u'].values[:,::-1,:], v_ds1['v'].values[:,::-1,:], \
                                                                                                                 z_ds1['z'].values[:,::-1,:], q_ds1['q'].values[:,::-1,:]
            cnt += 1
    resemble_ds = xr.Dataset({'u':(('pressure_level','latitude','longitude','year','dates'), u_np),
                              'v':(('pressure_level','latitude','longitude','year','dates'), v_np),
                              'z':(('pressure_level','latitude','longitude','year','dates'), z_np),
                              'q':(('pressure_level','latitude','longitude','year','dates'), q_np)},
                             coords={'pressure_level':plev[::-1], 'longitude':lon_sample,'latitude':lat_sample,'year':yr_sample,'dates':days_sample})
    resemble_ds.to_netcdf('1996典型暴雨对应多年环流.nc')
    return resemble_ds
# def cal_var():
#     u_850, v_850, z_850 = ds['u'].sel(pressure_level=850, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti), \
#                           ds['v'].sel(pressure_level=850, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti), \
#                           ds['z'].sel(pressure_level=850, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti)
#     u_500, v_500, z_500 = ds['u'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti), \
#                           ds['v'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti), \
#                           ds['z'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti)
#     u, v, q = ds['u'].sel(latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti,pressure_level=slice(1000, 300)), \
#               ds['v'].sel(latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti,pressure_level=slice(1000, 300)), \
#               ds['q'].sel(latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti,pressure_level=slice(1000, 300))
#     # u_850.sortby('latitude'), v_850.sortby('latitude'), z_850.sortby('latitude')
#     # u_500.sortby('latitude'), v_500.sortby('latitude'), z_500.sortby('latitude')
#     # u.sortby('latitude'), v.sortby('latitude'), q.sortby('latitude')
#     lon, lat = u_850.longitude, u_850.latitude
#     lon1, lat1 = np.meshgrid(lon, lat)
#     lon_10, lat_10 = lon[::10], lat[::10]
#     lon_101, lat_101 = np.meshgrid(lon_10, lat_10)
#     # lon_q, lat_q = np.arange(80,160.1,0.25), np.arange(0,60.1,0.25)
#     # lon_q1, lat_q1 = np.meshgrid(lon_q, lat_q)
#     dx, dy = calc.lat_lon_grid_deltas(lon1, lat1)
#     u_np, v_np, q_np = np.zeros((u.pressure_level.shape[0], 241, 321)), np.zeros(
#         (u.pressure_level.shape[0], 241, 321)), np.zeros((u.pressure_level.shape[0], 241, 321))
#     for indi, pi in enumerate(u.pressure_level.values):
#         ui, vi, qi = u.sel(pressure_level=pi), v.sel(pressure_level=pi), q.sel(pressure_level=pi)
#         qu, qv = ui * qi / (cons.g * 10 ** (-2)), vi * qi / (cons.g * 10 ** (-2))
#         qi = calc.divergence(u=qu, v=qv, dx=dx, dy=dy)
#         u_np[indi, :, :], v_np[indi, :, :], q_np[indi, :, :] = qu, qv, qi
#     total_q = np.trapz(q_np[::-1], u.pressure_level.values[::-1], axis=0) * 10 ** 5
#     total_qu, total_qv = np.trapz(u_np[::-1], u.pressure_level.values[::-1], axis=0) / 100, np.trapz(v_np[::-1],u.pressure_level.values[::-1],axis=0) / 100

def circular_delta(ds,ti,ds1):
    fig1, ax1 = plt.subplots(2, 2, figsize=(16, 12), subplot_kw={'projection': cc.PlateCarree()})
    ax1[1, 1].axis('off')  # ax1[1,0].axis('off'),
    u_850, v_850, z_850 = ds['u'].sel(pressure_level=850, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti), \
                          ds['v'].sel(pressure_level=850, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti), \
                          ds['z'].sel(pressure_level=850, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti)
    u_500, v_500, z_500 = ds['u'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti), \
                          ds['v'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti), \
                          ds['z'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160),valid_time=ti)
    u, v, q = ds['u'].sel(latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti,pressure_level=slice(1000, 300)), \
              ds['v'].sel(latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti,pressure_level=slice(1000, 300)), \
              ds['q'].sel(latitude=slice(60, 0), longitude=slice(80, 160), valid_time=ti,pressure_level=slice(1000, 300))
    # u_850.sortby('latitude'), v_850.sortby('latitude'), z_850.sortby('latitude')
    # u_500.sortby('latitude'), v_500.sortby('latitude'), z_500.sortby('latitude')
    # u.sortby('latitude'), v.sortby('latitude'), q.sortby('latitude')

    lon, lat = u_850.longitude, u_850.latitude
    lon1, lat1 = np.meshgrid(lon, lat)
    lon_10, lat_10 = lon[::10], lat[::10]
    lon_101, lat_101 = np.meshgrid(lon_10, lat_10)

    # lon_q, lat_q = np.arange(80,160.1,0.25), np.arange(0,60.1,0.25)
    # lon_q1, lat_q1 = np.meshgrid(lon_q, lat_q)
    dx, dy = calc.lat_lon_grid_deltas(lon1, lat1)
    u_np, v_np, q_np = np.zeros((u.pressure_level.shape[0], 241, 321)), np.zeros((u.pressure_level.shape[0], 241, 321)), np.zeros((u.pressure_level.shape[0], 241, 321))
    for indi, pi in enumerate(u.pressure_level.values):
        ui, vi, qi = u.sel(pressure_level=pi), v.sel(pressure_level=pi), q.sel(pressure_level=pi)
        qu, qv = ui * qi / (cons.g * 10 ** (-2)), vi * qi / (cons.g * 10 ** (-2))
        qi = calc.divergence(u=qu, v=qv, dx=dx, dy=dy)
        u_np[indi, :, :], v_np[indi, :, :], q_np[indi, :, :] = qu, qv, qi
    total_q = np.trapz(q_np[::-1], u.pressure_level.values[::-1], axis=0) * 10 ** 5
    total_qu, total_qv = np.trapz(u_np[::-1], u.pressure_level.values[::-1], axis=0) / 100, np.trapz(v_np[::-1],u.pressure_level.values[::-1],axis=0) / 100

    u_8501, v_8501, z_8501 = ds1['u'].sel(pressure_level=850, latitude=slice(60, 0), longitude=slice(80, 160)), \
                          ds1['v'].sel(pressure_level=850, latitude=slice(60, 0), longitude=slice(80, 160)), \
                          ds1['z'].sel(pressure_level=850, latitude=slice(60, 0), longitude=slice(80, 160))
    u_5001, v_5001, z_5001 = ds1['u'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160)), \
                          ds1['v'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160)), \
                          ds1['z'].sel(pressure_level=500, latitude=slice(60, 0), longitude=slice(80, 160))
    u1, v1, q1 = ds1['u'].sel(latitude=slice(60, 0), longitude=slice(80, 160), pressure_level=slice(1000, 300)), \
              ds1['v'].sel(latitude=slice(60, 0), longitude=slice(80, 160), pressure_level=slice(1000, 300)), \
              ds1['q'].sel(latitude=slice(60, 0), longitude=slice(80, 160), pressure_level=slice(1000, 300))
    u_np1, v_np1, q_np1 = np.zeros((u.pressure_level.shape[0], 241, 321)), np.zeros((u.pressure_level.shape[0], 241, 321)), np.zeros((u.pressure_level.shape[0], 241, 321))
    for indi, pi in enumerate(u.pressure_level.values):
        ui, vi, qi = u1.sel(pressure_level=pi), v1.sel(pressure_level=pi), q1.sel(pressure_level=pi)
        qu, qv = ui * qi / (cons.g * 10 ** (-2)), vi * qi / (cons.g * 10 ** (-2))
        qi = calc.divergence(u=qu, v=qv, dx=dx, dy=dy)
        u_np1[indi, :, :], v_np1[indi, :, :], q_np1[indi, :, :] = qu, qv, qi
    total_q1 = np.trapz(q_np1[::-1], u.pressure_level.values[::-1], axis=0) * 10 ** 5
    total_qu1, total_qv1 = np.trapz(u_np1[::-1], u.pressure_level.values[::-1], axis=0) / 100, np.trapz(v_np1[::-1],u.pressure_level.values[::-1],axis=0) / 100

    delta_u850, delta_v850, delta_z850 = u_850.values - u_8501.values, v_850.values - v_8501.values, z_850.values - z_8501.values
    delta_u500, delta_v500, delta_z500 = u_500.values - u_5001.values, v_500.values - v_5001.values, z_500.values - z_5001.values
    delta_q, delta_qu, delta_qv = total_qu - total_qu1, total_qv - total_qv1, total_q - total_q1

    t_l = ['(a) 850hPa hgt and wind field difference', '(b) 500hPa hgt and wind field difference', '(c) 1000-300hPa water vapor difference']
    for i in range(3):
        ri, ci = i // 2, i % 2
        ax1[ri, ci].set_xticks(np.arange(80, 161, 20))
        ax1[ri, ci].set_xticklabels(['80°E', '100°E', '120°E', '140°E', '160°E'], fontsize=12)
        ax1[ri, ci].set_yticks(np.arange(0, 61, 10))
        ax1[ri, ci].set_yticklabels(['EQ', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N'], fontsize=12)
        ax1[ri, ci].add_feature(cf.COASTLINE, edgecolor='k')
        ax1[ri, ci].add_feature(cf.BORDERS, edgecolor='k')
        rect = Rectangle((117, 29), 2, 2, edgecolor='#08ff08', facecolor='none', zorder=3)  # 9900fa, alpha=0.5,
        ax1[ri, ci].add_patch(rect)
        ax1[ri, ci].set_title(t_l[i], loc='left', fontsize=12)
        if i == 0:
            print(np.max(delta_z850/ (cons.g * 10)), np.min(delta_z850/ (cons.g * 10)))
            q1 = ax1[0, 0].quiver(lon_101, lat_101, delta_u850[::10, ::10, ], delta_v850[::10, ::10], angles='uv',pivot='tail', zorder=2, scale=150)
            ax1[0, 0].quiverkey(q1, 0.46, 0.9, 15, label='15', labelpos='S', coordinates='figure', zorder=2)
            c1 = ax1[0, 0].contourf(lon1, lat1, delta_z850 / (cons.g * 10), cmap='GnBu', levels=np.arange(136, 161, 2), extend='both', zorder=1)
            z588 = ax1[0, 0].contour(lon1, lat1, z_500 / (cons.g * 10), levels=[588], colors='#9B30FF', linewidths=1)
            z588_1 = ax1[0, 0].contour(lon1, lat1, z_5001 / (cons.g * 10), levels=[588], colors='#9B30FF', linewidths=1,linestyles='dashed')
            plt.clabel(z588), plt.clabel(z588_1)
            cb_pos1 = fig1.add_axes([0.48, 0.58, 0.01, 0.27])
            cbi = plt.colorbar(c1, cax=cb_pos1, orientation='vertical')
            cbi.ax.tick_params(labelsize=8)
        elif i == 1:
            print(np.max(delta_z500/ (cons.g * 10)), np.min(delta_z500/ (cons.g * 10)))
            q1 = ax1[0, 1].quiver(lon_101, lat_101, delta_u500[::10, ::10, ], delta_v500[::10, ::10], angles='uv',pivot='tail', zorder=2, scale=200)
            ax1[0, 1].quiverkey(q1, 0.88, 0.9, 20, label='20', labelpos='S', coordinates='figure', zorder=2)
            c1 = ax1[0, 1].contourf(lon1, lat1, delta_z500 / (cons.g * 10), cmap='GnBu',levels=np.arange(559, 593, 3), extend='both', zorder=1)
            z588 = ax1[0, 1].contour(lon1, lat1, z_500 / (cons.g * 10), levels=[588], colors='#9B30FF', linewidths=1)
            z588_1 = ax1[0, 0].contour(lon1, lat1, z_5001 / (cons.g * 10), levels=[588], colors='#9B30FF', linewidths=1,linestyles='dashed')
            plt.clabel(z588), plt.clabel(z588_1)
            cb_pos1 = fig1.add_axes([0.905, 0.58, 0.01, 0.27])
            cbi = plt.colorbar(c1, cax=cb_pos1, orientation='vertical')
            cbi.ax.tick_params(labelsize=10)
        elif i == 2:
            print(np.max(delta_q), np.min(delta_q))
            q1 = ax1[1, 0].quiver(lon_101, lat_101, delta_qu[::10, ::10, ], delta_qv[::10, ::10], angles='uv',pivot='tail', zorder=2, scale=50)
            ax1[1, 0].quiverkey(q1, 0.46, 0.48, 5, label='5', labelpos='S', coordinates='figure', zorder=2)
            c1 = ax1[1, 0].contourf(lon1, lat1, delta_q, cmap='coolwarm', levels=np.arange(-50, 51, 10), extend='both',zorder=1)
            cb_pos1 = fig1.add_axes([0.48, 0.15, 0.01, 0.27])
            cbi = plt.colorbar(c1, cax=cb_pos1, orientation='vertical')
            cbi.ax.tick_params(labelsize=10)
    # ti_str = ti.astype(datetime).strftime('%Y-%m-%d %H:%M:%S')
    ti_str = np.datetime_as_string(ti, unit='s').replace('T', '_').replace(':', '-')
    fig1.savefig(os.path.join('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/pic/1996逐时天气系统图', '与多年平均差异图.jpg'),dpi=300)#'%s.jpg' % (ti_str)


# for ti in ds1['valid_time'].values:
#     circular_yrmean_ds = xr.open_dataset('1996典型暴雨对应多年环流.nc')#yr_mean(6,15,30)
#     circular_yrmean_ds1 = circular_yrmean_ds.mean(dim=('year','dates'))
#     print(circular_yrmean_ds1)
#     circular_delta(ds1,ti, circular_yrmean_ds1)


# #典型暴雨逐时雨量空间分布
# pre_df= pd.read_excel(r'D:\pythonProject5\歙县\副本新安江流域-逐时降雨 1951-2024.xlsx', index_col=0, usecols=['tm','屯溪', '潜口','洽舍','临溪','黄备', '伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁'])#'屯溪','黄备','王村',  新安江区间以上  '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'
#                                                                                                                                                   #主城区  '潜口','临溪','呈川','溪头','许村','渔梁'
# pre_df.index = pd.to_datetime(pre_df.index)
# pre_df.index = pre_df.index.round("1s")
# pre_df1 = pre_df.replace('*',np.nan)
# typhoon_rain = pd.read_csv(r'D:\pythonProject5\歙县\work_file\8-9月\各台风对应24h区域极值降雨0711.csv')
# yr = [2024]#1999,2009,2012,2016,2019,2021,2024,2005,2007,2013,2018,2023
# name = ['GAEMI']#'SAM', 'MORAKOT', 'HAIKUI', 'MERANTI', 'LEKIMA', 'IN-FA','JONGDARI','TALIM','WIPHA','FITOW','RUMBIA','DOKSURI'
# for yri, ni in zip(yr, name):
#     new_dir = os.makedirs(os.path.join(r'D:\pythonProject5\歙县\work_file\8-9月\典型台风24h雨量分布','%04d%s'%(yri,ni)))
#     dai = typhoon_rain[(typhoon_rain['年'] == yri) & (typhoon_rain['台风'] == ni)]
#     tr = pd.date_range(end=dai['tm'].values[0], freq='h',periods=24)
#     sta_lat, sta_lon = [29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75, 30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.53, 118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
#     #[29.71,29.95,30.14,30.01,30.05,30,29.86], [118.33, 118.2,118.73,118.47,118.25,118.32,118.44]
#     #[29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75, 30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.53, 118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
#     sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
#     merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')
#     lon1i, lat1i = np.linspace(118, 119, 200), np.linspace(29.5, 30.5, 200)
#     lon1, lat1 = np.meshgrid(lon1i, lat1i)
#     mask = contains(merge_shp.unary_union, lon1, lat1)
#     for ti in tr:
#         dai = pre_df1.loc[ti,:]
#         print(dai)
#         #dai_numeric = pd.to_numeric(dai, errors='coerce')
#         # # 假设 sta_lon, sta_lat 是站点坐标，dai.values 是观测值
#         # valid_mask = np.isfinite(dai.values)
#         # valid_lon = np.array(sta_lon)[valid_mask]
#         # valid_lat = np.array(sta_lat)[valid_mask]
#         # valid_data = dai.values[valid_mask]
#         # print(valid_data)
#         #
#         # # 对 NaN 位置进行插值（线性插值）
#         # nan_mask = ~valid_mask
#         # dai_filled = dai.values.copy()
#         # dai_filled[nan_mask] = griddata(
#         #     (valid_lon, valid_lat),
#         #     valid_data,
#         #     (np.array(sta_lon)[nan_mask], np.array(sta_lat)[nan_mask]),
#         #     method='linear')
#         # print(dai_filled)
#         fig1, ax1 = plt.subplots(1,1, figsize=(6, 6), subplot_kw={'projection': cc.PlateCarree()})
#         ax1.set_extent([118, 118.9, 29.5, 30.3])
#         ax1.set_xticks(np.arange(118, 118.9, 0.2))
#         ax1.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=12)
#         ax1.set_yticks(np.arange(29.5, 30.4, 0.2))
#         ax1.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=12)
#         sgp_.plot(ax=ax1, edgecolor='k', facecolor='none', zorder=2)
#         rbf1 = Rbf(sta_lon, sta_lat, dai.values, method='gaussian')  # dai.values.astype(float)
#         z1 = rbf1(lon1, lat1)
#         clipz1 = np.where(mask, z1, np.nan)
#         clipped_zi1 = np.clip(clipz1, 0, None)
#         c1 = ax1.contourf(lon1, lat1, clipped_zi1, cmap='Blues', zorder=1,extend='max', levels = np.arange(0,31,5),)#levels = np.arange(0,201,20),
#         ax1.contour(lon1, lat1, clipped_zi1, levels=[16], colors='red', linewidths=2)
#         cb_pos = fig1.add_axes([0.92,0.15,0.015,0.68])
#         cbi = plt.colorbar(c1,cax=cb_pos, orientation='vertical', extend='neither')
#         cbi.ax.tick_params(labelsize=10)
#         max_sta_idx_ = np.argmax(np.array(dai.values))
#         ax1.scatter(sta_lon[max_sta_idx_], sta_lat[max_sta_idx_], marker='o', s=50, color='red')
#         safe_ti = str(ti).replace(":", "-").replace(" ", "_")
#         fig1.savefig(os.path.join(os.path.join(r'D:\pythonProject5\歙县\work_file\8-9月\典型台风24h雨量分布','%04d%s'%(yri,ni)),'%s.jpg'%(safe_ti)), dpi=300)
#         #plt.show()

#台风24h雨量分布
typhoon_rain = pd.read_csv(r'D:\pythonProject5\歙县\work_file\8-9月\各台风对应24h极值降雨0711.csv')
yr = [2024]#[1999,2009,2012,2016,2019,2021,2024,2005,2007,2013,2018,2023]
name = ['GAEMI']#['SAM', 'MORAKOT', 'HAIKUI', 'MERANTI', 'LEKIMA', 'IN-FA','JONGDARI','TALIM','WIPHA','FITOW','RUMBIA','DOKSURI']
for yri, ni in zip(yr, name):
    dai = typhoon_rain[(typhoon_rain['年'] == yri) & (typhoon_rain['台风'] == ni)]
    print(yri, ni, dai)
    data_values = dai.iloc[0, 7:].astype(float).values
    sta_lat, sta_lon = [29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75, 30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.53, 118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
    sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
    merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')
    lon1i, lat1i = np.linspace(118, 119, 200), np.linspace(29.5, 30.5, 200)
    lon1, lat1 = np.meshgrid(lon1i, lat1i)
    mask = contains(merge_shp.unary_union, lon1, lat1)
    fig1, ax1 = plt.subplots(1,1, figsize=(6, 6), subplot_kw={'projection': cc.PlateCarree()})
    ax1.set_extent([118, 118.9, 29.5, 30.3])
    ax1.set_xticks(np.arange(118, 118.9, 0.2))
    ax1.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=12)
    ax1.set_yticks(np.arange(29.5, 30.4, 0.2))
    ax1.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=12)
    sgp_.plot(ax=ax1, edgecolor='k', facecolor='none', zorder=2)
    rbf1 = Rbf(sta_lon, sta_lat, data_values, method='gaussian')  # dai.values.astype(float)
    z1 = rbf1(lon1, lat1)
    clipz1 = np.where(mask, z1, np.nan)
    clipped_zi1 = np.clip(clipz1, 0, None)
    c1 = ax1.contourf(lon1, lat1, clipped_zi1, cmap='Blues', zorder=1,extend='max', levels = np.arange(0,101,10))#levels = np.arange(0,201,20),
    ax1.contour(lon1, lat1, clipped_zi1, levels=[50], colors='red', linewidths=2)
    cb_pos = fig1.add_axes([0.92,0.15,0.015,0.68])
    cbi = plt.colorbar(c1,cax=cb_pos, orientation='vertical', extend='neither')
    cbi.ax.tick_params(labelsize=10)
    # max_sta_idx_ = np.argmax(np.array(dai.values))
    # ax1.scatter(sta_lon[max_sta_idx_], sta_lat[max_sta_idx_], marker='o', s=50, color='red')
    ax1.set_title('%04d %s'%(yri,ni), fontsize=12)
    fig1.savefig(r'D:\pythonProject5\歙县\work_file\8-9月\%04d_%s24h降雨.jpg'%(yri,ni), dpi=300)
    plt.show()