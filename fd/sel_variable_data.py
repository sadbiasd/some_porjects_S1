# -*- coding：utf-8 -*-
import xarray as xr
import numpy as np
import pandas as pd
import os
import calendar
from scipy import stats
from sklearn.preprocessing import StandardScaler,RobustScaler

spec_ds = xr.open_dataset('/data1/data/ERA5-daily/single_levels/total_precipitation/1991/total_precipitation1991_03_30.nc')
dta = np.zeros((81,121,45,73))
lat_range, lat_range1, lon_range, yrs, pentads = slice(40,20), slice(20,40), slice(85,115), [i for i in range(1979,2024)], [i for i in range(0,73)]
lats, lons = [i for i in np.arange(20,40.25,0.25)], [i for i in np.arange(85,115.25,0.25)]
spec_ds = spec_ds.sel(latitude = lat_range, longitude = lon_range)
def variable_percentitle(dir1,fil_nam,val_nam,time_nam):
    for ind1_, yr_i in enumerate(yrs):
        dir2 = os.path.join(dir1,str(yr_i))
        da1, da2 = np.zeros((81, 121, 1, 6)), np.zeros((81,121,1,5))
        delta1, delta2 = 0, 0
        if (yr_i % 4 == 0 and yr_i % 100 != 0) or (yr_i % 400 == 0):
            for mn in range(1,13):
                for days in range(1,calendar.monthrange(yr_i,mn)[1]+1):
                    ds = xr.open_dataset(os.path.join(dir2,f'{fil_nam}'%(yr_i,mn,days)))
                    #print(ds)
                    if 'lat' in ds.dims:
                        ds = ds.sel(lat = lat_range1,lon = lon_range)
                        val_value, date = ds[val_nam].values, ds[time_nam].values
                    elif 'latitude' in ds.dims:
                        ds = ds.sel(latitude = lat_range,longitude = lon_range)
                        val_value, date = ds[val_nam].values.reshape(81,121)[::-1,:], ds[time_nam].values

                    if (date >= pd.Timestamp(f'{yr_i}-02-25')) and (date <= pd.Timestamp(f'{yr_i}-03-01')):
                        if delta1 < 6:
                            da1[:,:,:,delta1] = val_value.reshape((81,121,1))
                            #print(da1[:,:,:,delta1])
                        #print(da1[:,:,:,delta1 - 1])
                            if delta1 == 5:
                                da1_mean = np.nansum(da1,axis=3)
                                dta[:,:,ind1_,delta2] = da1_mean.reshape((81,121))
                                #print(dta[:,:,ind1_,delta2])
                                delta2 += 1
                                delta1 = 0
                                da1 = np.zeros((81, 121, 1, 6))
                            elif delta1 < 5:
                                delta1 += 1
                    else:
                        if delta1 < 5:
                            da2[:,:,:,delta1] = val_value.reshape((81,121,1))

                            if delta1 == 4:
                                da2_mean = np.nansum(da2,axis=3)
                                dta[:,:,ind1_,delta2] = da2_mean.reshape((81,121))
                                #print(dta[:,:,ind1_,delta2])
                                delta2 += 1
                                delta1 = 0
                                da2 = np.zeros((81, 121, 1, 5))
                            elif delta1 < 4:
                                delta1 += 1
        else:
            print(yr_i)
            for mn in range(1,13):
                for days in range(1,calendar.monthrange(yr_i,mn)[1]+1):
                    ds = xr.open_dataset(os.path.join(dir2,f'{fil_nam}'%(yr_i,mn,days)))
                    if 'lat' in ds.dims:
                        ds = ds.sel(lat = lat_range1,lon = lon_range)
                        val_value, date = ds[val_nam].values - 273.15, ds[time_nam].values
                    elif 'latitude' in ds.dims:
                        ds = ds.sel(latitude=lat_range, longitude=lon_range)
                        val_value, date = ds[val_nam].values.reshape(81, 121)[::-1, :], ds[time_nam].values
                    if delta1 < 5:
                        da2[:, :, :, delta1] = val_value.reshape((81,121,1))
                        if delta1 == 4:
                            da2_mean = np.nansum(da2, axis=3)
                            dta[:, :, ind1_, delta2] = da2_mean.reshape((81,121))
                            #print(dta[:,:,ind1_,delta2])
                            delta2 += 1
                            delta1 = 0
                            da2 = np.zeros((81, 121, 1, 5))
                        elif delta1 < 4:
                            delta1 += 1

    dta1, dta2 = np.zeros((81,121,45,73)), np.zeros((81,121,45,73))
    scler = StandardScaler()
    for i1 in range(81):
        for i2 in range(121):
            for i3 in range(73):
                da_i = dta[i1,i2,:,i3]
                da_i1 = [stats.percentileofscore(da_i, i4) for i4 in da_i]
                da_i2 = scler.fit_transform(da_i.reshape(-1,1)).flatten()
                #print(da_i1,da_i2)
                dta1[i1,i2,:,i3], dta2[i1,i2,:,i3] = da_i1, da_i2
    ssr_1979 = xr.Dataset({f'{val_nam}': (['lat','lon','yr','pentad'], dta)}, coords={'lat': lats, 'lon': lons, 'yr': yrs, 'pentad': pentads})
    ssr_1979_per = xr.Dataset({f'{val_nam}': (['lat','lon','yr','pentad'], dta1)}, coords={'lat': lats, 'lon': lons,  'yr': yrs, 'pentad': pentads})
    ssr_1979_scaler = xr.Dataset({f'{val_nam}': (['lat','lon','yr','pentad'], dta2)}, coords={'lat': lats, 'lon': lons,  'yr': yrs, 'pentad': pentads})
    ssr_1979.to_netcdf(f'{val_nam}'+'_1979.nc'), ssr_1979_per.to_netcdf(f'{val_nam}'+'_1979_per.nc'), ssr_1979_scaler.to_netcdf(f'{val_nam}'+'_1979_scaler.nc')

    ds1 = ssr_1979.stack(time=['yr','pentad']).reset_index('time')
    ds1.to_netcdf(f'{val_nam}'+'_3285.nc')
    ds2 = ssr_1979_per.stack(time=['yr','pentad']).reset_index('time')
    ds2.to_netcdf(f'{val_nam}'+'_per_3285.nc')
    ds3 = ssr_1979_scaler.stack(time=['yr','pentad']).reset_index('time')
    ds3.to_netcdf(f'{val_nam}'+'_scaler_3285.nc')
#spec_ds = xr.open_dataset( '/data1/data/ERA5-daily/single_levels/total_precipitation/1991/total_precipitation1991_03_30.nc')
# dta = np.zeros((81, 121, 45, 366))
# lat_range, lat_range1, lon_range, yrs, day = slice(40, 20), slice(20, 40), slice(85, 115), [i for i in range(1979, 2024)], [i for i in range(0, 366)]
# lats, lons = [i for i in np.arange(20, 40.25, 0.25)], [i for i in np.arange(85, 115.25, 0.25)]
# #spec_ds = spec_ds.sel(latitude=lat_range, longitude=lon_range)
# dir1 = '/data1/data/ERA5-daily/single_levels/total_precipitation/'
# for ind1_, yr_i in enumerate(yrs):
#     n = 0
#     dir2 = os.path.join(dir1, str(yr_i))
#     da1, da2 = np.zeros((81, 121,  366)), np.zeros((81, 121, 1, 5))
#     delta1, delta2 = 0, 0
#     if (yr_i % 4 == 0 and yr_i % 100 != 0) or (yr_i % 400 == 0):
#         for mn in range(1, 13):
#             for days in range(1, calendar.monthrange(yr_i, mn)[1] + 1):
#                 ds = xr.open_dataset(os.path.join(dir2, 'total_precipitation%04d_%02d_%02d.nc' % (yr_i, mn, days)))
#                 ds = ds.sel(latitude=lat_range, longitude=lon_range)
#                 ds = ds.sortby('latitude')
#                 ssr, date = ds['tp'].values, ds['time'].values
#                 da1[:,:,n] = ssr
#                 n += 1
#                 # if (date >= pd.Timestamp(f'{yr_i}-02-25')) and (date <= pd.Timestamp(f'{yr_i}-03-01')):
#                 #     if delta1 < 6:
#                 #         da1[:, :, :, delta1] = ssr.reshape((81, 121, 1))
#                 #         if delta1 == 5:
#                 #             da1_mean = np.nansum(da1, axis=3)
#                 #             dta[:, :, ind1_, delta2] = da1_mean.reshape((81, 121))
#                 #             # print(dta[:,:,ind1_,delta2])
#                 #             delta2 += 1
#                 #             delta1 = 0
#                 #             da1 = np.zeros((81, 121, 1, 6))
#                 #         elif delta1 < 5:
#                 #             delta1 += 1
#                 # else:
#                 #     if delta1 < 5:
#                 #         da2[:, :, :, delta1] = ssr.reshape((81, 121, 1))
#                 #
#                 #         if delta1 == 4:
#                 #             da2_mean = np.nansum(da2, axis=3)
#                 #             dta[:, :, ind1_, delta2] = da2_mean.reshape((81, 121))
#                 #             # print(dta[:,:,ind1_,delta2])
#                 #             delta2 += 1
#                 #             delta1 = 0
#                 #             da2 = np.zeros((81, 121, 1, 5))
#                 #         elif delta1 < 4:
#                 #             delta1 += 1
#     else:
#         print(yr_i)
#         for mn in range(1, 13):
#             for days in range(1, calendar.monthrange(yr_i, mn)[1] + 1):
#                 ds = xr.open_dataset(os.path.join(dir2, 'total_precipitation%04d_%02d_%02d.nc' % (yr_i, mn, days)))
#                 # if 'lat' in ds.dims:
#                 # ds = ds.sel(lat = lat_range1,lon = lon_range)
#                 # ssr, date = ds['t2m'].values - 273.15, ds['time'].values
#                 # elif 'latitude' in ds.dims:
#                 ds = ds.sel(latitude=lat_range, longitude=lon_range)
#                 # print(ds)
#                 ds = ds.sortby('latitude')
#                 # ds = ds.sel(latitude = lat_range,longitude = lon_range)
#                 # print(ds)
#                 # ds = ds.sortby('latitude')
#                 # print(ds)
#                 ssr, date = ds['tp'].values, ds['time'].values
#                 if date <= pd.Timestamp(f'{yr_i}-02-28'):
#                     da1[:, :, n] = ssr
#
#                 elif date >= pd.Timestamp(f'{yr_i}-03-01'):
#                     da1[:, :, n+1] = ssr
#                 n += 1
#         ds1, ds2 = xr.open_dataset(os.path.join(dir2, 'total_precipitation%04d_%02d_%02d.nc' % (yr_i, 2, 28))), xr.open_dataset(os.path.join(dir2, 'total_precipitation%04d_%02d_%02d.nc' % (yr_i, 3, 1)))
#         tp1, tp2 = ds1['tp'].values, ds2['tp'].values
#         tpi = (tp1 + tp2) / 2
#         da1[:,:,59] = tpi.reshape((81,121))
#                 # if delta1 < 5:
#                 #     da2[:, :, :, delta1] = ssr.reshape((81, 121, 1))
#                 #     if delta1 == 4:
#                 #         da2_mean = np.nansum(da2, axis=3)
#                 #         dta[:, :, ind1_, delta2] = da2_mean.reshape((81, 121))
#                 #         # print(dta[:,:,ind1_,delta2])
#                 #         delta2 += 1
#                 #         delta1 = 0
#                 #         da2 = np.zeros((81, 121, 1, 5))
#                 #     elif delta1 < 4:
#                 #         delta1 += 1
#
# dta1, dta2 = np.zeros((81, 121, 45, 366)), np.zeros((81, 121, 45, 366))
# scler = StandardScaler()
# for i1 in range(81):
#     for i2 in range(121):
#         for i3 in range(366):
#             da_i = dta[i1, i2, :, i3]
#             da_i1 = [stats.percentileofscore(da_i, i4) for i4 in da_i]
#             da_i2 = scler.fit_transform(da_i.reshape(-1, 1)).flatten()
#             # print(da_i1,da_i2)
#             dta1[i1, i2, :, i3], dta2[i1, i2, :, i3] = da_i1, da_i2
# ssr_1979 = xr.Dataset({'tp': (['lat', 'lon', 'yr', 'day'], dta)}, coords={'lat': lats, 'lon': lons, 'yr': yrs, 'day': day})
# ssr_1979_per = xr.Dataset({'tp': (['lat', 'lon', 'yr', 'day'], dta1)}, coords={'lat': lats, 'lon': lons, 'yr': yrs, 'day': day})
# ssr_1979_scaler = xr.Dataset({'tp': (['lat', 'lon', 'yr', 'day'], dta2)}, coords={'lat': lats, 'lon': lons, 'yr': yrs, 'day': day})
# ssr_1979.to_netcdf('tp_79day.nc'), ssr_1979_per.to_netcdf('tp_79day_per.nc'), ssr_1979_scaler.to_netcdf('tp_79day_scaler.nc')

# ds1 = ssr_1979.stack(time=['yr', 'pentad']).reset_index('time')
# ds1.to_netcdf('tp_3285.nc')
# ds2 = ssr_1979_per.stack(time=['yr', 'pentad']).reset_index('time')
# ds2.to_netcdf('tp_per_3285.nc')
# ds3 = ssr_1979_scaler.stack(time=['yr', 'pentad']).reset_index('time')
# ds3.to_netcdf('tp_scaler_3285.nc')

dir1 = '/data1/data/ERA5-daily/single_levels/total_precipitation/'
variable_percentitle(dir1,'total_precipitation%04d_%02d_%02d.nc','tp','time')