# -*- coding：utf-8 -*-
import xarray as xr
import numpy as np
import pandas as pd
import os
from scipy import stats

root_dir = '/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/Volumetric_soil_water_top1m/'

# def custom_resampler(nc_path,yr):
#     sm_data = xr.open_dataset(nc_path)
#     new_sm = xr.Dataset()
#     l_yr = []
#     l_yr.append(yr)
#     yr_coord = xr.DataArray(l_yr, dims='year', coords={'year': l_yr})
#     if (yr % 4 == 0 and yr % 100 != 0) or (yr % 400 == 0):  # 判断是否是闰年
#         # 对于闰年，根据日期选择不同的重采样规则
#         dates = sm_data['time'].values
#         date_l1,date_l2,date_l3 = [],[],[]
#         for date in dates:
#             if (date >= pd.Timestamp(f'{yr}-02-25')) & (date <= pd.Timestamp(f'{yr}-03-01')) :
#                 date_l1.append(date)
#             elif (date < pd.Timestamp(f'{yr}-02-25')) :
#                 date_l2.append(date)
#             elif (date > pd.Timestamp(f'{yr}-03-01')) :
#                 date_l3.append(date)
#         #print(date_l1,date_l2)
#         mask = sm_data.time.isin(date_l1)
#         mask1 = sm_data['time'].isin(date_l2)
#         mask2 = sm_data['time'].isin(date_l3)
#         ds_spec = sm_data.where(mask,drop=True)#
#         ds_1 = sm_data.where(mask1,drop=True)
#         ds_2 = sm_data.where(mask2,drop=True)
#         #print(ds_spec,ds_2,ds_1)
#         sm_2 = ds_spec.resample(time='6D').mean(skipna=True)  # 2.25到3.1日期范围内每六天取平均值
#         sm_3 = ds_1.resample(time='5D').mean(skipna=True)  # 其他时间每五天取平均值
#         sm_4 = ds_2.resample(time='5D').mean(skipna=True)
#         sm_3 = xr.concat([sm_3,sm_2],dim='time')
#         sm_4 = xr.concat([sm_4,sm_3],dim='time')
#         sm_5 = sm_4.sortby('time')
#         sm_1 = sm_5.expand_dims(dim='year',axis=3)
#         new_sm = xr.Dataset({'sm':(['pentad','lat', 'lon', 'year'],sm_1['sm_1m'].values)},coords={'pentad':np.arange(73),'lat':sm_1['lat'],'lon':sm_1['lon'],'year':yr_coord})
#         date_l1.clear(),date_l2.clear(),date_l3.clear()
#         return new_sm
#     else:
#         sm_2 = sm_data.resample(time='5D').mean(skipna=True)  # 非闰年期间每五天取平均值
#         sm_1 = sm_2.expand_dims(dim='year',axis=3)
#         new_sm = xr.Dataset({'sm':(['pentad','lat', 'lon', 'year'],sm_1['sm_1m'].values)},coords={'pentad':np.arange(73),'lat':sm_1['lat'],'lon':sm_1['lon'],'year':yr_coord})
#         return new_sm
#
# def percentile():
#     l_yr = [year for year in range(1960,2024)] #for _ in range(1960,1961)
#     l_pentad = [[] for _ in range(73)]
#     FD_data1 = np.zeros((81, 121, 73,64))#73即一年73侯
#     FD_data = np.zeros((81, 121, 73,64))  # 73即一年73侯
#     for yr_i,yr in enumerate(l_yr):
#         nc_path = os.path.join(root_dir,'era5.ytz_up.vsw_1m.%04d.nc'%(yr))
#         sm_pentad1 = custom_resampler(nc_path,yr)  # .groupby(pd.Grouper(freq='A'))
#         # 按时间排序
#         sm_pentad = sm_pentad1.sortby('pentad')
#         for i in range(81):
#             for j in range(121):
#                 for ti in range(73):
#                     da = sm_pentad['sm'].sel(lat = sm_pentad.lat[i],lon = sm_pentad.lon[j],pentad = sm_pentad.pentad[ti])
#                     da1 = da.values.item()
#                     FD_data[i,j,ti,yr_i] = da1
#     for i1 in range(81):
#         for j1 in range(121):
#             for ti1 in range(73):
#                 pentad_i = FD_data[i1,j1,ti1,:]
#                 pen_per = [stats.percentileofscore(pentad_i,x) for x in pentad_i]
#                 FD_data1[i1,j1,ti1,:] = pen_per
#     return FD_data,FD_data1
#
# nc_specific = os.path.join(root_dir,'era5.ytz_up.vsw_1m.1960.nc')
# ds = xr.open_dataset(nc_specific)
#
# da,da1 = percentile()
#
# pentad = np.arange(73)
# year = np.arange(1960,2024)
# sm_nc =xr.Dataset({'sm': (['lat', 'lon', 'pentad', 'year'], da)},coords={'lat': ds.lat,'lon': ds.lon,'pentad': pentad,'year': year})
# sm_nc.to_netcdf('sm_1m_1960.nc')
# sm_per = xr.Dataset({'sm': (['lat', 'lon', 'pentad', 'year'], da1)},coords={'lat': ds.lat,'lon': ds.lon,'pentad': pentad,'year': year})
# sm_per.to_netcdf('sm_1m_1960_per.nc')
# print(sm_nc,sm_per)
nc_specific = os.path.join(root_dir,'era5.ytz_up.vsw_1m.1960.nc')
ds = xr.open_dataset(nc_specific)
def custom_resampler(nc_path,yr):
    sm_data = xr.open_dataset(nc_path)
    new_sm = xr.Dataset()
    l_yr = []
    l_yr.append(yr)
    yr_coord = xr.DataArray(l_yr, dims='year', coords={'year': l_yr})
    if (yr % 4 == 0 and yr % 100 != 0) or (yr % 400 == 0):  # 判断是否是闰年
        sm_data1 = sm_data['sm_1m'].values
        sm_data1 = sm_data1.reshape(81,141,366,1)
        new_sm1 = xr.Dataset({'sm': (['lat', 'lon', 'day', 'year'], sm_data1)}, coords={'lat': ds['lat'], 'lon': ds['lon'], 'day': np.arange(366),  'year': yr_coord})
        new_sm = xr.concat([new_sm, new_sm1],dim='year')
    else:
        # inter_ = pd.date_range(f'{yr}-02-29',periods=1,freq='D')

        # sm_data = sm_data.assign_coords(time=new_t)
        # sm_data = sm_data.interp(time=new_t)
        sm_data1 = sm_data['sm_1m'].values
        sm_data1 = sm_data1.reshape(81, 141, 365, 1)
        new_sm1 = xr.Dataset({'sm': (['lat', 'lon', 'day', 'year'], sm_data1)}, coords={'lat': ds['lat'], 'lon': ds['lon'], 'day': np.arange(365), 'year': yr_coord})
        # new_t1, new_t2 = sm_data['time'][:57], sm_data['time'][57:]
        # new_t = pd.to_datetime(list(new_t1.values)+list(inter_)+list(new_t2))
        inter_da = new_sm1['sm'].sel(day=slice(58,59)).values
        inter_da1 = inter_da.sum(axis=('lat','lon','year')) / 2
        sm_data2 = np.insert(sm_data1, 58, inter_da1,axis=2)
        new_sm2 = xr.Dataset({'sm': (['lat', 'lon', 'day', 'year'], sm_data2)}, coords={'lat': ds['lat'], 'lon': ds['lon'], 'day': np.arange(366), 'year': yr_coord})
        if yr == 1979:
            new_sm = new_sm2
        else:
            new_sm = xr.concat([new_sm, new_sm2],dim='year')
    return new_sm
        # # 对于闰年，根据日期选择不同的重采样规则
        # dates = sm_data['time'].values
        # date_l1,date_l2,date_l3 = [],[],[]
        # for date in dates:
        #     if (date >= pd.Timestamp(f'{yr}-02-25')) & (date <= pd.Timestamp(f'{yr}-03-01')) :
        #         date_l1.append(date)
        #     elif (date < pd.Timestamp(f'{yr}-02-25')) :
        #         date_l2.append(date)
        #     elif (date > pd.Timestamp(f'{yr}-03-01')) :
        #         date_l3.append(date)
        # #print(date_l1,date_l2)
        # mask = sm_data.time.isin(date_l1)
        # mask1 = sm_data['time'].isin(date_l2)
        # mask2 = sm_data['time'].isin(date_l3)
        # ds_spec = sm_data.where(mask,drop=True)#
        # ds_1 = sm_data.where(mask1,drop=True)
        # ds_2 = sm_data.where(mask2,drop=True)
        # #print(ds_spec,ds_2,ds_1)
        # sm_2 = ds_spec.resample(time='6D').mean(skipna=True)  # 2.25到3.1日期范围内每六天取平均值
        # sm_3 = ds_1.resample(time='5D').mean(skipna=True)  # 其他时间每五天取平均值
        # sm_4 = ds_2.resample(time='5D').mean(skipna=True)
        # sm_3 = xr.concat([sm_3,sm_2],dim='time')
        # sm_4 = xr.concat([sm_4,sm_3],dim='time')
        # sm_5 = sm_4.sortby('time')
        # sm_1 = sm_5.expand_dims(dim='year',axis=3)
        # new_sm = xr.Dataset({'sm':(['pentad','lat', 'lon', 'year'],sm_1['sm_1m'].values)},coords={'pentad':np.arange(73),'lat':sm_1['lat'],'lon':sm_1['lon'],'year':yr_coord})
        # date_l1.clear(),date_l2.clear(),date_l3.clear()
        #return new_sm
    # else:
    #     sm_2 = sm_data.resample(time='5D').mean(skipna=True)  # 非闰年期间每五天取平均值
    #     sm_1 = sm_2.expand_dims(dim='year',axis=3)
    #     new_sm = xr.Dataset({'sm':(['pentad','lat', 'lon', 'year'],sm_1['sm_1m'].values)},coords={'pentad':np.arange(73),'lat':sm_1['lat'],'lon':sm_1['lon'],'year':yr_coord})
    #     return new_sm

def percentile():
    l_yr = [year for year in range(1979,2024)] #for _ in range(1960,1961)
    l_pentad = [[] for _ in range(73)]
    FD_data1 = np.zeros((81, 121, 366,45))#73即一年73侯
    FD_data = np.zeros((81, 121, 366,45))  # 73即一年73侯
    for yr_i,yr in enumerate(l_yr):
        nc_path = os.path.join(root_dir,'era5.ytz_up.vsw_1m.%04d.nc'%(yr))
        sm_pentad = custom_resampler(nc_path,yr)  # .groupby(pd.Grouper(freq='A'))
        print(sm_pentad)
        # 按时间排序
        #sm_pentad = sm_pentad1.sortby('pentad')
        for i in range(81):
            for j in range(121):
                for ti in range(366):
                    da = sm_pentad['sm'].sel(lat = sm_pentad.lat[i],lon = sm_pentad.lon[j],pentad = sm_pentad.pentad[ti])
                    da1 = da.values.item()
                    FD_data[i,j,ti,yr_i] = da1
    for i1 in range(81):
        for j1 in range(121):
            for ti1 in range(366):
                pentad_i = FD_data[i1,j1,ti1,:]
                pen_per = [stats.percentileofscore(pentad_i,x) for x in pentad_i]
                FD_data1[i1,j1,ti1,:] = pen_per
    return FD_data,FD_data1



da,da1 = percentile()

day = np.arange(366)
year = np.arange(1979,2024)
sm_nc =xr.Dataset({'sm': (['lat', 'lon', 'day', 'year'], da)},coords={'lat': ds.lat,'lon': ds.lon,'day': day,'year': year})
sm_nc.to_netcdf('sm_1m_79day.nc')
sm_per = xr.Dataset({'sm': (['lat', 'lon', 'day', 'year'], da1)},coords={'lat': ds.lat,'lon': ds.lon,'day': day,'year': year})
sm_per.to_netcdf('sm_1m_79dayper.nc')
print(sm_nc,sm_per)
