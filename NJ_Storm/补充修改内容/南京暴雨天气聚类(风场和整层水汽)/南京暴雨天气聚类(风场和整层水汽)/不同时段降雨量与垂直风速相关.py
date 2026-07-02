import xarray as xr
import numpy as np
import calendar
from datetime import datetime
import pandas as pd
import os
import metpy.constants as mpconstants
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader
import matplotlib.ticker as mticker
from cartopy.mpl.ticker import (LongitudeFormatter, LatitudeFormatter, )
import cartopy.mpl.ticker as cticker
from 入汛前20天环流 import date_to_decimal
from 入汛前20天环流 import convert_value_to_date
from scipy.stats import pearsonr
from matplotlib.font_manager import FontProperties
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
from scipy import stats
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import cartopy.feature as cfeature
import matplotlib.colors as mcolors 
from scipy.stats import ttest_1samp
import matplotlib as mpl
from scipy.stats import linregress
from metpy.units import units
import metpy.constants as constants
import metpy.calc as mpcalc
from scipy.ndimage import gaussian_filter

def combine_anomalies(anomaly_avg1, anomaly_avg2, lat1, lat2, full_lat):
    combined = np.concatenate((anomaly_avg1, anomaly_avg2), axis=2)
    
    if lat1.values[-1] == lat2.values[0]:
        combined = np.delete(combined, obj=len(lat1), axis=2)
    
    assert combined.shape[2] == len(full_lat), \
        f"纬度长度不匹配: {combined.shape[2]} vs {len(full_lat)}"
    return combined

def extract_nc(year, name, variable, dates_with_years, lev, lon, lat):
    nc_dir = f'/data1/data/ERA5-daily/pressure_levels/{name}/{year}/'
    
    i = year - 1979
    RSOD_yearly = dates_with_years[i]
    end_date = RSOD_yearly + pd.Timedelta(days=46)
    start_date = RSOD_yearly - pd.Timedelta(days=4)
    
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    nc_array = np.zeros((len(date_range), len(lev), len(lat), len(lon)))
    for j in range(len(date_range)):
        date = date_range[j]
        
        nc_name = f"era5.{name}.{date.strftime('%Y%m%d')}.nc"
        nc_path = os.path.join(nc_dir, nc_name)
        ds = xr.open_dataset(nc_path)
        ds = ds.sel(lat=lat, lon=lon, plev=lev)
        ds_values = ds[f'{variable}'].values.squeeze()
        
        nc_array[j, :, :, :] = ds_values
        
    return nc_array 

def omega_cal(omega, tem, lev):
    level = lev / 100
    tem = (tem - 273.15) * units.degC
    omega = omega * units('Pa/s')
    level = level * units.hPa
    
    w = np.zeros((omega.shape[0], omega.shape[1], omega.shape[2], omega.shape[3]))
    for i in range(omega.shape[0]):
        for j in range(len(lev)): 
            w_lev = mpcalc.vertical_velocity(omega[i, j, :, :], level[j], tem[i, j, :, :])
            w[i, j, :, :] = w_lev
    return w

def div_cal(u, v, lat, lon):
    dx, dy=mpcalc.lat_lon_grid_deltas(lon, lat)
    div = np.zeros((u.shape[0], u.shape[1], u.shape[2], u.shape[3]))
    for i in range(u.shape[0]):
        for j in range(u.shape[1]):
            div[i, j, :, :] = mpcalc.divergence(u=u[i, j], v=v[i, j], dx=dx, dy=dy)
    return div
    

div_example = xr.open_dataset('/data1/data/ERA5-daily/pressure_levels/divergence/2009/era5.divergence.20090101.nc')
div_example = div_example.sel(lon=slice(105, 110), lat=slice(17, 41), plev=slice(100000, 10000))

#div_example1 = div_example.sel(lon=slice(101, 104), lat=slice(15, 30), plev=slice(100000, 10000))
#div_example2 = div_example.sel(lon=slice(105, 109), lat=slice(30, 45), plev=slice(100000, 10000))
#lon1 = div_example1.lon
#lat1 = div_example1.lat
#lon2 = div_example2.lon
#lat2 = div_example2.lat

lon = div_example.lon
lat = div_example.lat
plev = div_example.plev
print(plev)

pre_index = np.array([-1.5737685909493309, 0.665986050601813, -2.1914877823294754, 0.3162513446586321, -0.008888110172937651, 0.4447813665967431, -0.12728708574745462, 0.3673643044749499, -0.9104596909330184, -0.3678689216828911, -1.1156744101955531, 0.40218214754982706, 0.71780086001561, 1.9693817835178886, -0.7995064241317431, -1.029041757706879, 0.48640409924716577, 1.1673507848000912, -0.6337783735273108, 0.7936921621428842, -1.061693021589542, -1.0969380774628843, -0.1546897352489789, 2.5726062549501205, -0.20354457027341205, 1.7058830324648044, 0.37432177004994754, -1.3612302237131142, 0.6266519579431652, -0.8574242735236091, -0.8436314031731758, -0.4481544125943751, -1.0125025193663142, -0.27043388843303634, 0.7616206870581383, -0.26137087406560616, 1.1946008583021646, 0.6024839196300165, 0.9059575825394434, -0.31291104668038905, 0.5669642269576627])

years = list(range(1979, 2020)) 

april_5_dates = []
for year in years:
    date = datetime(year, 5, 5)
    april_5_dates.append(date)

uwnd_array = np.zeros((len(years), 51, len(plev), len(lat), len(lon)))
vwnd_array = np.zeros((len(years), 51, len(plev), len(lat), len(lon)))
div_array = np.zeros((len(years), 51, len(plev), len(lat), len(lon)))
w_array = np.zeros((len(years), 51, len(plev), len(lat), len(lon)))

#uwnd_array1 = np.zeros((len(years), 40, len(plev), len(lat1), len(lon1)))
#vwnd_array1 = np.zeros((len(years), 40, len(plev), len(lat1), len(lon1)))
#div_array1 = np.zeros((len(years), 40, len(plev), len(lat1), len(lon1)))
#w_array1 = np.zeros((len(years), 40, len(plev), len(lat1), len(lon1)))
#
#uwnd_array2 = np.zeros((len(years), 40, len(plev), len(lat2), len(lon2)))
#vwnd_array2 = np.zeros((len(years), 40, len(plev), len(lat2), len(lon2)))
#div_array2 = np.zeros((len(years), 40, len(plev), len(lat2), len(lon2)))
#w_array2 = np.zeros((len(years), 40, len(plev), len(lat2), len(lon2)))

for i in range(len(years)):
    year = years[i]
    uwnd_array_yearly = extract_nc(year, 'uwnd', 'u', april_5_dates, plev, lon, lat)
    vwnd_array_yearly = extract_nc(year, 'vwnd', 'v', april_5_dates, plev, lon, lat)
    temp_array_yearly = extract_nc(year, 'temp', 't', april_5_dates, plev, lon, lat)
    omega_array_yearly = extract_nc(year, 'omega', 'w', april_5_dates, plev, lon, lat)
    
#    uwnd_array_yearly1 = extract_nc(year, 'uwnd', 'u', april_5_dates, plev, lon1, lat1)
#    vwnd_array_yearly1 = extract_nc(year, 'vwnd', 'v', april_5_dates, plev, lon1, lat1)
#    temp_array_yearly1 = extract_nc(year, 'temp', 't', april_5_dates, plev, lon1, lat1)
#    omega_array_yearly1 = extract_nc(year, 'omega', 'w', april_5_dates, plev, lon1, lat1)
#    
#    uwnd_array_yearly2 = extract_nc(year, 'uwnd', 'u', april_5_dates, plev, lon2, lat2)
#    vwnd_array_yearly2 = extract_nc(year, 'vwnd', 'v', april_5_dates, plev, lon2, lat2)
#    temp_array_yearly2 = extract_nc(year, 'temp', 't', april_5_dates, plev, lon2, lat2)
#    omega_array_yearly2 = extract_nc(year, 'omega', 'w', april_5_dates, plev, lon2, lat2)
    
    w_array_yearly = omega_cal(omega_array_yearly, temp_array_yearly, plev)
    div_yearly = div_cal(uwnd_array_yearly, vwnd_array_yearly, lat, lon)
    
#    w_array_yearly1 = omega_cal(omega_array_yearly1, temp_array_yearly1, plev)
#    div_yearly1 = div_cal(uwnd_array_yearly1, vwnd_array_yearly1, lat1, lon1)
#    
#    w_array_yearly2 = omega_cal(omega_array_yearly2, temp_array_yearly2, plev)
#    div_yearly2 = div_cal(uwnd_array_yearly2, vwnd_array_yearly2, lat2, lon2)
    
    uwnd_array[i, :, :, :, :] = uwnd_array_yearly
    vwnd_array[i, :, :, :, :] = vwnd_array_yearly
    w_array[i, :, :, :, :] = w_array_yearly
    div_array[i, :, :, :, :] = div_yearly
    
#    uwnd_array1[i, :, :, :, :] = uwnd_array_yearly1
#    vwnd_array1[i, :, :, :, :] = vwnd_array_yearly1
#    w_array1[i, :, :, :, :] = w_array_yearly1
#    div_array1[i, :, :, :, :] = div_yearly1
#    
#    uwnd_array2[i, :, :, :, :] = uwnd_array_yearly2
#    vwnd_array2[i, :, :, :, :] = vwnd_array_yearly2
#    w_array2[i, :, :, :, :] = w_array_yearly2
#    div_array2[i, :, :, :, :] = div_yearly2
    
uwnd_array_average = np.mean(uwnd_array[:, :, :, :, :], axis=(1, 4))
vwnd_array_average = np.mean(vwnd_array[:, :, :, :, :], axis=(1, 4))
div_array_average = np.mean(div_array[:, :, :, :, :], axis=(1, 4))
w_array_average = np.mean(w_array[:, :, :, :, :], axis=(1, 4))

#uwnd_array1_average = np.mean(uwnd_array1[:, :, :, :, :], axis=(1, 4))
#vwnd_array1_average = np.mean(vwnd_array1[:, :, :, :, :], axis=(1, 4))
#div_array1_average = np.mean(div_array1[:, :, :, :, :], axis=(1, 4))
#w_array1_average = np.mean(w_array1[:, :, :, :, :], axis=(1, 4))
#
#uwnd_array2_average = np.mean(uwnd_array2[:, :, :, :, :], axis=(1, 4))
#vwnd_array2_average = np.mean(vwnd_array2[:, :, :, :, :], axis=(1, 4))
#div_array2_average = np.mean(div_array2[:, :, :, :, :], axis=(1, 4))
#w_array2_average = np.mean(w_array2[:, :, :, :, :], axis=(1, 4))

uwnd_clim_avg = np.mean(uwnd_array_average, axis=0)
vwnd_clim_avg = np.mean(vwnd_array_average, axis=0)
div_clim_avg = np.mean(div_array_average, axis=0)
w_clim_avg = np.mean(w_array_average, axis=0)

#uwnd_clim_avg1 = np.mean(uwnd_array1_average, axis=0)
#vwnd_clim_avg1 = np.mean(vwnd_array1_average, axis=0)
#div_clim_avg1 = np.mean(div_array1_average, axis=0)
#w_clim_avg1 = np.mean(w_array1_average, axis=0)
#
#uwnd_clim_avg2 = np.mean(uwnd_array2_average, axis=0)
#vwnd_clim_avg2 = np.mean(vwnd_array2_average, axis=0)
#div_clim_avg2 = np.mean(div_array2_average, axis=0)
#w_clim_avg2 = np.mean(w_array2_average, axis=0)

uwnd_anomaly_avg = uwnd_array_average - uwnd_clim_avg[None, ...]
vwnd_anomaly_avg = vwnd_array_average - vwnd_clim_avg[None, ...]
div_anomaly_avg = div_array_average - div_clim_avg[None, ...]
w_anomaly_avg = w_array_average - w_clim_avg[None, ...]

#uwnd_anomaly_avg1 = uwnd_array1_average - uwnd_clim_avg1[None, ...]
#vwnd_anomaly_avg1 = vwnd_array1_average - vwnd_clim_avg1[None, ...]
#div_anomaly_avg1 = div_array1_average - div_clim_avg1[None, ...]
#w_anomaly_avg1 = w_array1_average - w_clim_avg1[None, ...]
#
#uwnd_anomaly_avg2 = uwnd_array2_average - uwnd_clim_avg2[None, ...]
#vwnd_anomaly_avg2 = vwnd_array2_average - vwnd_clim_avg2[None, ...]
#div_anomaly_avg2 = div_array2_average - div_clim_avg2[None, ...]
#w_anomaly_avg2 = w_array2_average - w_clim_avg2[None, ...]
#
#vwnd_anomaly_avg = combine_anomalies(vwnd_anomaly_avg1, vwnd_anomaly_avg2, lat1, lat2, lat)
#div_anomaly_avg = combine_anomalies(div_anomaly_avg1, div_anomaly_avg2, lat1, lat2, lat)
#w_anomaly_avg = combine_anomalies(w_anomaly_avg1, w_anomaly_avg2, lat1, lat2, lat)
#uwnd_anomaly_avg = combine_anomalies(uwnd_anomaly_avg1, uwnd_anomaly_avg2, lat1, lat2, lat)

slope_array = np.zeros((4, len(plev), len(lat)))
r_array, p_array = np.zeros((4, len(plev), len(lat))), np.zeros((4, len(plev), len(lat)))

variables = [vwnd_anomaly_avg, div_anomaly_avg, w_anomaly_avg, uwnd_anomaly_avg]

for v in range(4):
    for lev in range(len(plev)):
        for i in range(len(lat)):
            y = variables[v][:, lev, i]
            if v == 1:
                y = y * 10000000
            elif v == 2:
                y = y * 150
            
            result = linregress(pre_index, y)
            
            slope_array[v, lev, i] = result.slope
            r_array[v, lev, i] = result.rvalue
            p_array[v, lev, i] = result.pvalue

#slope_array[1] = slope_array[1] * 10000000
#slope_array[2] = slope_array[2] * 100
        
print(np.max(slope_array[0]), np.min(slope_array[0]))
print(np.max(slope_array[1]), np.min(slope_array[1]))
print(np.max(slope_array[2]), np.min(slope_array[2]))

geo = xr.open_dataset('/data1/data/ERA5-daily/single_levels/geo/geo.nc')
geo_sub = geo.sel(longitude=slice(105, 110), latitude=slice(41, 17))
z = geo_sub['z'].isel(time=0).mean(dim='longitude') / 9.8
oro_ver1 = 1013.25 * (1 - 6.5/288000 * z) ** 5.255

#geo_sub1 = geo.sel(longitude=slice(101, 104), latitude=slice(30, 15))
#z1 = geo_sub1['z'].isel(time=0).mean(dim='longitude') / 9.8
#oro_ver1_1 = 1013.25 * (1 - 6.5/288000 * z1) ** 5.255
#
#geo_sub2 = geo.sel(longitude=slice(105, 109), latitude=slice(45, 30))
#z2 = geo_sub2['z'].isel(time=0).mean(dim='longitude') / 9.8
#oro_ver1_2 = 1013.25 * (1 - 6.5/288000 * z2) ** 5.255

step = len(oro_ver1.latitude) // len(lat)
oro_sampled = oro_ver1.isel(latitude=slice(None, None, step))
if len(oro_sampled.latitude) > len(lat):
    oro_sampled = oro_sampled.isel(latitude=slice(0, len(lat)))
elif len(oro_sampled.latitude) < len(lat):
    oro_sampled = np.pad(oro_sampled, (0, len(lat) - len(oro_sampled)), mode='edge')
    
oro_array = np.array(oro_sampled)

#combined_oro = xr.concat([
#    oro_ver1_1, 
#    oro_ver1_2.sel(latitude=slice(45, 30.1))  # 跳过30度点（避免重复）
#], dim='latitude')
#combined_oro = combined_oro.sortby('latitude', ascending=False)
#
#step = len(combined_oro.latitude) // len(lat)
#oro_sampled = combined_oro.isel(latitude=slice(None, None, step))
#print(len(oro_sampled.latitude))
#
#if len(oro_sampled.latitude) > len(lat):
#    oro_sampled = oro_sampled.isel(latitude=slice(0, len(lat)))
#elif len(oro_sampled.latitude) < len(lat):
#    arr = oro_sampled.values
#    pad_width = len(lat) - len(arr)
#    oro_array = np.pad(arr, (0, pad_width), mode='edge')
#
#oro_array = oro_sampled.values


level = np.arange(-5, 5.5, 0.5).round(1)
color_list = ['#2400D6', '#1E0FE8', '#2134FC', '#326FFE', '#3D88FF', '#56AFFF', '#65C2FF', '#88DEFF', '#AAF2FE', '#BCF9FE', '#EAFFFF',
              '#FFFFEA', '#FEF1BC', '#FED699', '#FFC188', '#FE9264', '#FE7855', '#FF3D3D', '#F72735', '#E71E31', '#BE0B28', '#A50023']
fig = plt.figure(figsize=(6, 6), dpi=300)

ax = fig.add_subplot(111)

vwnd_data = slope_array[0]
div_data = slope_array[1]
w_data = slope_array[2]
uwnd_data1 = slope_array[3, 2, :]
#uwnd_data2 = slope_array[3, 2, :]

vwnd_sig = p_array[0] <= 0.05
div_sig = p_array[1] <= 0.05
w_sig = p_array[2] <= 0.05

lat_grid, lev_grid = np.meshgrid(lat, plev/100)
stride_lev = 1
stride_lat = 2

div_data_smoothed = gaussian_filter(div_data, sigma=1.2)

#terrain_mask = np.zeros_like(lev_grid)
#for i in range(len(lat)):
#    for j in range(len(plev)):
#        if plev[j]/100 > oro_array[i]: 
#            terrain_mask[j, i] = 1
#
#div_data_masked = np.ma.masked_where(terrain_mask == 1, div_data_smoothed)

mask = (lev_grid >= oro_array[::-1][np.newaxis, :]) & (lev_grid <= 1000)
div_masked = np.where(mask, np.nan, div_data_smoothed)

div_contour = ax.contourf(lat, plev/100, div_data_smoothed, 
                          levels=level, 
                          colors=color_list,
                          extend='both')

div_contour_lines = ax.contour(lat, plev/100, div_data_smoothed, 
                              levels=level[::1],  # 每隔一条线画
                              colors='k', 
                              linewidths=0.5)

ax.scatter(lat_grid[::stride_lev, ::stride_lat][div_sig[::stride_lev, ::stride_lat]], 
           lev_grid[::stride_lev, ::stride_lat][div_sig[::stride_lev, ::stride_lat]],
           color='white', s=7.4, marker='o',  alpha=1, edgecolors='none')

ax.clabel(div_contour_lines, div_contour_lines.levels[::2], 
          inline=True, 
          fmt='%d', 
          fontsize=7,
          colors='k', zorder=3)

joint_sig = vwnd_sig | w_sig
vwnd_masked = np.where(joint_sig, vwnd_data, np.nan) 
w_masked = np.where(joint_sig, w_data, np.nan)

valid_mask = ~np.isnan(vwnd_masked[::stride_lev, ::stride_lat])
lat_valid = lat_grid[::stride_lev, ::stride_lat][valid_mask]
lev_valid = lev_grid[::stride_lev, ::stride_lat][valid_mask]
vwnd_valid = vwnd_masked[::stride_lev, ::stride_lat][valid_mask]
w_valid = w_masked[::stride_lev, ::stride_lat][valid_mask]
          
#h1 = ax.quiver(lat_grid[::stride_lev, ::stride_lat], 
#                  lev_grid[::stride_lev, ::stride_lat],
#                  vwnd_data[::stride_lev, ::stride_lat],
#                  w_data[::stride_lev, ::stride_lat],
#                  scale=10,  # 调整箭头大小
#                  scale_units='inches',
#                  color='k',
#                  width=0.003)
                  
h1 = ax.quiver(lat_grid[::1, ::4], lev_grid[::1, ::4], 
               vwnd_masked[::1, ::4], w_masked[::1, ::4],
               width=0.003, scale=5, pivot='tail', color='k')

qk = ax.quiverkey(h1,  # 传入quiver句柄
                 X=0.96, Y=1.03,  # 确定 label 所在位置，都限制在[0,1]之间
                 U=0.5,  # 参考箭头长度 表示20。
                 angle=0,  # 参考箭头摆放角度。默认为0，即水平摆放
                 label='0.8',  # 箭头的补充：label的内容  +
                 labelpos='S',  # label在参考箭头的哪个方向; S表示南边
                 color='k', labelcolor='k', fontproperties={'size':8}, labelsep=0.02  # 箭头颜色 + label的颜色
                 ) 

ax.fill_between(
    lat,       
    oro_array[::-1],          
    1000,                    
    where=(oro_array[::-1] < 1000),
    color='grey',     
    alpha=1,
    zorder=5       
    )

for lat_i in [27, 32]:
    ax.axvline(x=lat_i, color='tab:green', linestyle='--', linewidth=2, alpha=0.8)

#for lat_j in [29, 32]:
#    ax.axvline(x=lat_j, color='tab:green', linestyle='--', linewidth=1.5, alpha=0.8)

for i in range(0, len(lat), 5):
    if uwnd_data1[i] > 0:  # 西风（正）
        ax.plot(lat[i], 850, 'x', color='tab:blue', markersize=6.5, markeredgewidth=1, zorder=10)
    elif uwnd_data1[i] < 0:  # 东风（负）
        ax.plot(lat[i], 850, 'x', color='tab:red', markersize=6.5, markeredgewidth=1, zorder=10)

#for i in range(0, len(lat), 5):
#    if uwnd_data2[i] > 0:  # 西风（正）
#        ax.plot(lat[i], 700, 'x', color='tab:blue', markersize=6.5, markeredgewidth=1, zorder=10)
#    elif uwnd_data2[i] < 0:  # 东风（负）
#        ax.plot(lat[i], 700, 'x', color='tab:red', markersize=6.5, markeredgewidth=1, zorder=10)

ax.set_ylim(1000, 100)
ax.set_xlim(17, 41)
ax.set_yticks([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100])
ax.set_xlabel('Latitude', fontsize=12)
ax.set_ylabel('Pressure Level(hPa)', fontsize=12)
ax.tick_params(axis='both', labelsize=10)  

cbar = plt.colorbar(div_contour, ax=ax, 
                    orientation='vertical',  # 水平方向
                    fraction=0.05,            # 高度比例
                    pad=0.06,                 # 与子图的间距
                    aspect=40,  
                    shrink=0.8,              # 宽高比（值越大越长）
                    ticks=level[::2])      # 刻度位置
                        
cbar.ax.tick_params(labelsize=11)
cbar.outline.set_visible(False)

plt.savefig(f"/data1/data/ERA5-daily/pressure_levels/New_index/picture/东中区时段降雨与环流回归/5月1日-6月20日降雨量与垂直风速相关(降雨量算术平均,东中区).jpg", bbox_inches='tight')
plt.show() 