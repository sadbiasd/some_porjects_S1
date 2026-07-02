import pandas as pd
import numpy as np
import os
import re
import xarray as xr
from scipy.constants import g
import calendar

event_df = pd.read_csv('/data1/data/ERA5-daily/pressure_levels/SESR/NJ_rainstorm/pre_25_meanover50_5-8mnth.csv',index_col=0)
gph_dir = '/data1/data/ERA5-daily/pressure_levels/shum/'#'/data1/data/ERA5-daily/pressure_levels/hgt/'
plevel = [85000, 70000, 50000, 20000, 10000]
np2 = np.zeros((45, 5, 721, 1440))
ds1 = xr.open_dataset('/data1/data/ERA5-daily/pressure_levels/uwnd/2020/era5.uwnd.20200924.nc')
n = 0
for ind1, r_i in event_df.iterrows():
   end_date, sta_ = r_i['end_day'], re.findall(r"array\(\[([^\]]+)\]\)",r_i['sta'])
   sta = [list(map(int,i1.split(','))) for i1 in sta_]
   timerange_ = pd.date_range(end=end_date,periods=len(sta),freq='D')
   np1 = np.zeros((len(timerange_), 5, 721, 1440))
   yri = np.unique(timerange_.year)
   gph_dir1 = os.path.join(gph_dir,str(yri[0]))
   if yri == 1965 or yri == 1989:
        continue
   else:
       for ind2, di in enumerate(timerange_):
            mni , di2 = di.month, di.day
            dsi = xr.open_dataset(os.path.join(gph_dir1,'era5.hgt.%04d%02d%02d.nc')%(yri, mni,di2))
            dsi1 = dsi['z'].sel(plev = plevel)
            print(dsi1.values / g)
            np1[ind2,:,:,:] = dsi1.values / g
       np2[n,:,:,:] = np.mean(np1,axis=0)
       n += 1
       print(ind1, np.mean(np1,axis=0).shape)
np3 = np.mean(np2,axis=0)
ds3 = xr.Dataset({'z':(['plev','lat','lon'],np3)},coords={'plev':plevel,'lat':ds1.lat,'lon':ds1.lon})
ds3.to_netcdf('event_z2.nc')

# time_range1 = []
# for ind1, r_i in event_df.iterrows():
#    end_date, sta_ = r_i['end_day'], re.findall(r"array\(\[([^\]]+)\]\)",r_i['sta'])
#    sta = [list(map(int,i1.split(','))) for i1 in sta_]
#    timerange_ = pd.date_range(end=end_date,periods=len(sta),freq='D')
#    time_range1.append(timerange_)
# into_plum = ['1962-6-11','1969-6-8','1972-5-28','1987-6-21','1991-6-4','1999-6-9','2002-6-10','2007-6-10','2010-6-18','2012-6-12','2013-6-8','2016-5-25','2020-5-31']#'1965-6-10' ,'1989-6-5'
# out_plum = ['1962-7-11','1969-7-30','1972-7-12','1987-8-4','1991-7-19','1999-8-5','2002-7-30','2007-7-30','2010-7-25','2012-7-20','2013-7-10','2016-7-21','2020-8-3']#'1965-7-23','1989-7-19',
# for i2, o2 in zip(into_plum,out_plum):
#     timerange_2 = pd.date_range(start=i2, end=o2,freq='D')
#     # for ei in time_range1:
#     #     if timerange_2.year == ei.year:
#     timerange_3 = [ dt for dt in timerange_2 if not any(dt in ei and dt.year == ei.year for ei in time_range1)]#~(timerange_2.isin(ei)
#     np1 = np.zeros((len(timerange_3), 5, 721, 1440))
#     #yri = np.unique(timerange_3.year)
#     for ind2, di in enumerate(timerange_3):
#         gph_dir1 = os.path.join(gph_dir, str(yri))
#         yri, mni, di2 = di.year, di.month, di.day
#         dsi = xr.open_dataset(os.path.join(gph_dir1, 'era5.hgt.%04d%02d%02d.nc') % (yri, mni, di2))
#         dsi1 = dsi['z'].sel(plev=plevel)
#         #print(dsi1.values / g)
#         np1[ind2, :, :, :] = dsi1.values / g
#     np2[n, :, :, :] = np.mean(np1, axis=0)
#     n += 1
#     #print(ind1, np.mean(np1, axis=0).shape)
# np3 = np.mean(np2, axis=0)
# ds3 = xr.Dataset({'z': (['plev', 'lat', 'lon'], np3)}, coords={'plev': plevel, 'lat': ds1.lat, 'lon': ds1.lon})
# ds3.to_netcdf('event_z5_eventyrwithouteventdays.nc')

#print(ds3['z'][0,:,:].values)

#6-7
# mn = [6,7]
# n = 0
# event_yrs = [2020,2016,2013,2012,2010,2007,2002,1999,1991,1989,1987,1972,1969,1965,1962]
# for yri in range(1961,2021):
#     if yri in event_yrs:
#         continue
#     else:
#         np1 = np.zeros((41, 5, 721, 1440))
#         gph_dir1 = os.path.join(gph_dir,str(yri))
#         m = 0
#         for mni in range(6,8):
#             if mni == 6:
#                 for di in range(8, calendar.monthrange(yri,mni)[1]+1):
#                     dsi = xr.open_dataset(os.path.join(gph_dir1,'era5.shum.%04d%02d%02d.nc')%(yri, mni,di))
#                     dsi1 = dsi['q'].sel(plev = plevel)
#                     #print(dsi1.values / g)
#                     np1[m,:,:,:] = dsi1.values #/ g
#                     m += 1
#                     #print(n)
#             elif mni == 7:
#                 for di in range(1, 19):
#                     dsi = xr.open_dataset(os.path.join(gph_dir1,'era5.shum.%04d%02d%02d.nc')%(yri, mni,di))
#                     dsi1 = dsi['q'].sel(plev = plevel)
#                     #print(dsi1.values / g)
#                     np1[m,:,:,:] = dsi1.values #/ g
#                     m += 1
#                     #print(n)
#         np2[n,:,:,:] = np.mean(np1,axis=0)
#         n += 1
#         #print(ind1, np.mean(np1,axis=0).shape)
# np3 = np.mean(np2,axis=0)
# ds3 = xr.Dataset({'q':(['plev','lat','lon'],np3)},coords={'plev':plevel,'lat':ds1.lat,'lon':ds1.lon})
# ds3.to_netcdf('event_shum4_plumyrwithourevent.nc')