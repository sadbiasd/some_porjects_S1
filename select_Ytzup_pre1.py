# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import os
import calendar
import geopandas as gpd
import xarray as xr
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import scipy.stats as stats
import rioxarray

#stations = pd.read_excel("Ytzup_sta.xlsx")
# stations = ['54438','54530']#pd.read_csv("yunnan_sta.csv",encoding="latin1",index_col = None, header = 0)
# #print(stations)
#
# input_dir = "/data1/data/SURF_CLI_CHN_MUL_DAY_V3.0/datasets/TEM/"
# output_dir = "/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/xaj_data"
# #
# for index, station in enumerate(stations):
#     #station_id = station["sta"]
#     #print(station_id)
#     output_file = os.path.join(output_dir, f"{station}.csv")
#
#     station_data = pd.DataFrame()
#
#     for year in range(1960, 2021):
#         for month in range(1, 13):
#             file_name = f"SURF_CLI_CHN_MUL_DAY-EVP-13240-{year:04d}{month:02d}.TXT"
#             file_path = os.path.join(input_dir, file_name)
#             print(file_path)
#             #if os.path.exists(file_path):
#             data = pd.read_csv(file_path, delim_whitespace=True, header=None)
#             print(data)
#             station_data = pd.concat([station_data, data[data[0] == station]])
#
#     if not station_data.empty:
#         station_data.to_csv(output_file, index=False, header=False)
    #print(station_data)

#sel_era
#plt.rcParams['font.sans-serif'] = ['SimHei']
#plt.rcParams['font.serif'] = ['Times New Roman']
#plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
dir = r'/data1/data/ERA5-daily/pressure_levels/shum/'
shp_ = gpd.read_file(r'/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/xaj_data/basin_shp/merged_shapefile_4326.shp')
da_np2 = np.zeros((45,12))
for yri in range(1979, 2024):
    dir1 = os.path.join(dir, str(yri))
    for mni in range(1, 13):
        da_np1 = np.zeros((calendar.monthrange(yri, mni)[1]))
        #print(calendar.monthrange(yri, mni)[1])
        for di in range(1, calendar.monthrange(yri, mni)[1] + 1):
            fi_name = os.path.join(dir1, 'era5.shum.%04d%02d%02d.nc'%(yri, mni, di))
            dsi = xr.open_dataset(fi_name)
            dsi = dsi.rio.write_crs("EPSG:4326")
            dsi_clip = dsi.rio.clip(shp_.geometry, shp_.crs, drop=True, invert=False)
            print(dsi_clip)
            qi = np.trapezoid(dsi_clip['q'].values[::-1], dsi_clip.plev.values[::-1],axis=0)
            da_np1[di-1] = np.nanmean(qi)#dsi_clip.mean()['t2m'].values - 273.15
        #if mni == 6:
        #print(da_np1)
        da_mni = np.mean(da_np1)
        da_np2[yri-1979, mni-1] = da_mni

figi ,axi = plt.subplots(3,4, figsize=(15,12))
figi_name = ['(a) Jan','(b) Feb','(c) Mar','(d) Apr','(e) May','(f) Jun','(g) Jul','(h) Aug','(i) Sep', '(j) Oct', '(k) Nov', '(l) Dec']
yr_ = [i for i in range(1979,2024)]
for mni in range(12):
    ri, coli = mni // 4, mni % 4
    #print(da_np2[:,mni])
    axi[ri, coli].plot(yr_, da_np2[:,mni], color='k', marker='o', markersize=2)
    mi, si = LinearRegression(), StandardScaler()
    y_, x_ = si.fit_transform(da_np2[:,mni].reshape(-1, 1)).flatten(), np.array(yr_).reshape(-1, 1)
    mi.fit(x_, y_)
    inter_, slope_ = mi.intercept_, mi.coef_[0]
    y_1 = mi.predict(x_)
    y_2 = si.inverse_transform(y_1.reshape(-1, 1)).flatten()
    axi[ri, coli].plot(yr_, y_2, color='red')

    slope1, intercept1, r_value1, p_value1, std_err1 = stats.linregress(x_.flatten(), y_)
    # if p_value1 <= 0.05:
    #     equation_ = f'y = {slope_: .2f}x+{inter_: .2f} **'
    # elif 0.05 <= p_value1 <= 0.1:
    #     equation_ = f'y = {slope_: .2f}x+{inter_: .2f} '
    # elif p_value1 >= 0.1:
    #     equation_ = f'y = {slope_: .2f}x+{inter_: .2f}'
    equation_ = f'y = {slope_: .2f}x+{inter_: .2f}'
    p_val = f'p_value = {p_value1: .2f}'
    axi[ri, coli].text(0.97, 0.98, equation_, ha='right', va='top', transform=axi[ri, coli].transAxes, fontsize=8, color='black', )#bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
    axi[ri, coli].text(0.97, 0.95, p_val, ha='right', va='top', transform=axi[ri, coli].transAxes, fontsize=8, color='black',)# bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
    axi[ri, coli].set_title(figi_name[mni], loc='left',fontsize=8)
    for i in range(4):
        if i == 0:
            de1 = np.mean(da_np2[:11,mni], axis=0)
            axi[ri, coli].hlines(de1, 1979, 1989, colors='blue')
        elif i == 1:
            de1 = np.mean(da_np2[11:21, mni], axis=0)
            axi[ri, coli].hlines(de1, 1990, 1999, colors='blue')
        elif i == 2:
            de1 = np.mean(da_np2[21:31,mni], axis=0)
            axi[ri, coli].hlines(de1, 2000, 2009, colors='blue')
        elif i == 3:
            de1 = np.mean(da_np2[31:, mni], axis=0)
            axi[ri, coli].hlines(de1, 2010, 2023, colors='blue')
    axi[ri, coli].tick_params(axis='both', labelsize=8)
    if ri == 2:
        axi[ri, coli].set_xlabel('年份', fontsize=8)
    if coli == 0:
        axi[ri, coli].set_ylabel('气温/°C', fontsize=8)
plt.savefig('xaj_tem.jpg', dpi=300)
plt.show()