# -*- coding：utf-8 -*-
import pandas as pd
import xarray as xr
import numpy as np
import os
import calendar
import time, sys
from datetime import datetime, timedelta
import metpy.calc as mc
from metpy.units import units


# dir = '/data1/data/ERA5-daily/pressure_levels/SESR/evaporation/'
# for yr in range(1960,2024):
#     dir1 = os.path.join(dir,str(yr))
#     for mn in range(12,13):
#         for days in range(1,calendar.monthrange(yr,mn)[1]+1):
#             ds = xr.open_dataset(os.path.join(dir1,'era5.evaporation.%04d%02d%02d.nc'%(yr,mn,days)))
#             time = ds.time
#             da = ds['e']
#             da1 = da.expand_dims(dim={'time':time})
#             ds['e_new'] = da1
#             #date = np.array([np.datetime64("%04d-%02d-%02d"%(yr,mn,days))])
#             #time_coord = xr.DataArray(date, dims='time', coords={'time': date})
#             #da1 = da.assign_coords(time=time_coord)
#             ds.to_netcdf(os.path.join(dir1,'era5.evaporation.%04d%02d%02d.1.nc'%(yr,mn,days)))
#             os.remove(os.path.join(dir1,'era5.evaporation.%04d%02d%02d.nc'%(yr,mn,days)))
#             os.rename(os.path.join(dir1,'era5.evaporation.%04d%02d%02d.1.nc'%(yr,mn,days)), os.path.join(dir1,'era5.evaporation.%04d%02d%02d.nc'%(yr,mn,days)))


# ds = xr.open_dataset(r'D:\FD\data_\era5.evaporation.19600101.nc')
# # day_ =
# t_ = ds['time'].values
# t_l = []
# for i in range(1,25):
#     t_l.append(t_[i])
# for lon_i in ds.lon:
#     for lat_i in ds.lat:
#         da = ds['e'].sel(lat=90,lon =90,time=t_l).sum()
# print(da)



# ds_dew =xr.open_dataset(r'D:\FD\2m_dew_temp1960_03_04.nc')
# ds_t = xr.open_dataset(r'D:\FD\era5.2m_temp.19610302.nc')
# # print(ds_t)
# # def cal_RH(temp, dew_point):
# #     """根据气温和露点温度计算相对湿度"""
# #     es = 6.11 * np.exp((17.625 * temp) / (243.04 + temp))
# #     e = 6.11 * np.exp((17.625 * dew_point) / (243.04 + dew_point))
# #     rh = (e / es) * 100
# #     return rh
# # da_t1,da_d1 = ds_t['t2m'].sel(lat=10) , ds_dew['d2m'].sel(latitude=10)
# # rh = cal_RH(da_t1,da_d1)
# # print(rh)
# ds_t1 = ds_t['t2m'].values#time=np.datetime64('1961-03-02')  sel(lat = 10)
# ds_d1 = ds_dew['d2m'].values#valid_time = np.datetime64('1960-03-04')  .sel(latitude = 10 )
# da_t1,da_d1 = ds_t1[:] * units.degC , ds_d1[:]*units.degC
# rh = mc.relative_humidity_from_dewpoint(da_t1,da_d1).to('percent')
# ds_rh = xr.Dataset({'rh':(['time','lat','lon'],rh)},coords = ds_t.coords)
# print(ds_rh)

# for i , lon_i in enumerate(ds_t.lon):
#     for j ,lat_j in enumerate(ds_t.lat):
#         val_t = ds_t['t2m'].sel(lat=lat_j,lon=lon_i)


ds_u = xr.open_dataset(r'D:\FD\10uwind1960_01_01.nc')
ds_v = xr.open_dataset(r'D:\FD\10vwind1960_01_01.nc')
print(ds_v,ds_u)
da_u, da_v = ds_u['u10'].values, ds_v['v10'].values
da_u1,da_v1 = da_u[:]*units('m/s'),da_v[:]*units('m/s')
wind_speed = mc.wind_speed(da_u1,da_v1)
ds_wspeed = xr.Dataset({'wind10_speed':(['valid_time','latitude','longitude'],wind_speed)},coords=ds_u.coords)
print(ds_wspeed)