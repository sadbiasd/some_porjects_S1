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
import scipy.constants as cons
import metpy.calc as calc
from cartopy import crs as cc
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
dir = '/data1/data/ERA5-daily/pressure_levels/shum'   #/data1/data/ERA5-daily/pressure_levels/shum'
# #'/data1/data/ERA5-daily/single_levels/2m_dewpoint_temperature/'
# #'/data1/data/ERA5-daily/single_levels/2m_temp'
shp_ = gpd.read_file('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/xaj_data/basin_shp/merged_shapefile_4326.shp')
# da_np2 = np.zeros((45,12))
# for yri in range(1979, 2024):
#     dir1 = os.path.join(dir, str(yri))
#     for mni in range(1, 13):
#         da_np1 = np.zeros((calendar.monthrange(yri, mni)[1]))
#         #print(calendar.monthrange(yri, mni)[1])
#         for di in range(1, calendar.monthrange(yri, mni)[1] + 1):
#             fi_name = os.path.join(dir1, '2m_dew_temp%04d_%02d_%02d.nc'%(yri, mni, di))
#             dsi = xr.open_dataset(fi_name)
#             dsi = dsi.rio.write_crs("EPSG:4326")
#             dsi_clip = dsi.rio.clip(shp_.geometry, shp_.crs, drop=True, invert=False)
#             #print(dsi_clip.mean())
#             da_np1[di-1] = dsi_clip.mean()['d2m'].values - 273.15
#         #if mni == 6:
#         #print(da_np1)
#         da_mni = np.mean(da_np1)
#         da_np2[yri-1979, mni-1] = da_mni
def temp_monthdata(mn1,mn2,days,flag):
    da_np2 = np.zeros((45, 1))
    for yri in range(1980, 2025):
        dir1 = os.path.join(dir, str(yri))
        da_np1 = np.zeros((days))
        cnt = 0
        for mni in range(mn1, mn2+1):
            # print(calendar.monthrange(yri, mni)[1])
            if flag == 1:
                d1, d2 = 1, calendar.monthrange(yri, mni)[1]+1
            elif flag == 0:
                if mni == 6:
                    d1, d2 = 15,calendar.monthrange(yri, mni)[1]+1
                elif mni == 7:
                    d1, d2 = 1, 11
            for di in range(d1, d2):
                fi_name = os.path.join(dir1, 'era5.shum.%04d%02d%02d.nc' % (yri, mni, di))#2m_dew_temp%04d_%02d_%02d  #era5.2m_temp.%04d%02d%02d  era5.shum.%04d%02d%02d
                dsi = xr.open_dataset(fi_name)
                #dsi = dsi.rio.write_crs("EPSG:4326")
                #dsi_clip = dsi.rio.clip(shp_.geometry, shp_.crs, drop=True, invert=False)
                # print(dsi_clip.mean())
                #sh
                if 'lat' in dsi.dims:
                    ds2 = dsi.sel(lat=slice(29.5,31),lon=slice(117.5,119),plev=slice(100000,30000))
                #     #print(ds2)
                    total_sh = np.trapz(ds2['q'].values.reshape(8,7,7)[::-1], ds2.plev.values[::-1]/100, axis=0) / cons.g
                elif 'latitude' in dsi.dims:
                    ds2 = dsi.sel(latitude=slice(31,29.5),longitude=slice(117.5,119),pressure_level=slice(1000,300))
                #     #print(ds2)
                    total_sh = np.trapz(ds2['q'].values.reshape(8,7,7)[::-1], ds2.pressure_level.values[::-1], axis=0) / cons.g
                da_np1[cnt] = np.mean(total_sh)#

                #temp
                #if 'lat' in dsi.dims:
                #    ds2 = dsi.sel(lat=slice(29,31),lon=slice(117,119))
                #elif 'latitude' in dsi.dims:
                #    ds2 = dsi.sel(latitude=slice(31,29),longitude=slice(117,119))
                #da_np1[cnt] = ds2.mean()['d2m'].values - 273.15
                cnt += 1
        da_mni = np.mean(da_np1)
        da_np2[yri - 1980, :] = da_mni
    return da_np2

def water_vapor_divergence_monthdata(mn1,mn2,days,flag):
    da_np2 = np.zeros((44, 1))
    u_dir, v_dir = '/data1/data/ERA5-daily/pressure_levels/uwnd','/data1/data/ERA5-daily/pressure_levels/vwnd'
    for yri in range(1980, 2024):
        dir1 = os.path.join(dir, str(yri))
        u_dir1,v_dir1 = os.path.join(u_dir, str(yri)), os.path.join(v_dir, str(yri))
        da_np1 = np.zeros((days))
        cnt = 0
        for mni in range(mn1, mn2+1):
            # print(calendar.monthrange(yri, mni)[1])
            if flag == 1:
                d1, d2 = 1, calendar.monthrange(yri, mni)[1]+1
            elif flag == 0:
                if mni == 6:
                    d1, d2 = 15,calendar.monthrange(yri, mni)[1]+1
                elif mni == 7:
                    d1, d2 = 1, 11
            for di in range(d1, d2):
                fi_name = os.path.join(dir1, 'era5.shum.%04d%02d%02d.nc' % (yri, mni, di))#2m_dew_temp%04d_%02d_%02d  #era5.2m_temp.%04d%02d%02d
                dsi = xr.open_dataset(fi_name)
                u_ds, v_ds = xr.open_dataset(os.path.join(u_dir1, 'era5.uwnd.%04d%02d%02d.nc'% (yri, mni, di))), xr.open_dataset(os.path.join(v_dir1,'era5.vwnd.%04d%02d%02d.nc'% (yri, mni, di)))
                #dsi = dsi.rio.write_crs("EPSG:4326")
                #dsi_clip = dsi.rio.clip(shp_.geometry, shp_.crs, drop=True, invert=False)
                # print(dsi_clip.mean())
                if 'lat' in dsi.dims:
                    ds2 = dsi.sel(lat=slice(29,31),lon=slice(117,119),plev=slice(100000,30000))
                    #total_sh = np.trapz(ds2['q'].values.reshape(8,7,7)[::-1], ds2.plev.values[::-1]/100, axis=0) / cons.g
                    q_da = ds2['q'].values.reshape(8,9,9)
                elif 'latitude' in dsi.dims:
                    ds2 = dsi.sel(latitude=slice(31,29),longitude=slice(117,119),pressure_level=slice(1000,300))
                    #total_sh = np.trapz(ds2['q'].values.reshape(8,7,7)[::-1], ds2.pressure_level.values[::-1], axis=0) / cons.g
                    q_da = ds2['q'].values.reshape(8, 9, 9)[:,::-1,:]

                if 'lat' in u_ds.dims:
                    uds2 = u_ds.sel(lat=slice(29,31),lon=slice(117,119),plev=slice(100000,30000))
                    u_da = uds2['u'].values.reshape(8,9,9)
                elif 'latitude' in u_ds.dims:
                    uds2 = u_ds.sel(latitude=slice(31,29),longitude=slice(117,119),pressure_level=slice(1000,300))
                    u_da = uds2['u'].values.reshape(8,9,9)[:,::-1,:]

                if 'lat' in v_ds.dims:
                    vds2 = v_ds.sel(lat=slice(29,31),lon=slice(117,119),plev=slice(100000,30000))
                    v_da = vds2['v'].values.reshape(8,9,9)
                elif 'latitude' in v_ds.dims:
                    vds2 = v_ds.sel(latitude=slice(31,29),longitude=slice(117,119),pressure_level=slice(1000,300))
                    v_da = vds2['v'].values.reshape(8,9,9)[:,::-1,:]
                q_np = np.zeros((8,9,9))
                lati, loni = np.arange(29,31.1,0.25), np.arange(117,119.1,0.25)
                lon_mesh, lat_mesh = np.meshgrid(loni, lati)
                dx, dy = calc.lat_lon_grid_deltas(lon_mesh, lat_mesh)
                for pi in range(8):
                    u_dai, v_dai, q_dai = u_da[pi,:,:], v_da[pi,:,:], q_da[pi,:,:]
                    qu, qv = u_dai * q_dai / (cons.g * 10 ** (-2)), v_dai * q_dai / (cons.g * 10 ** (-2))
                    q_np[pi,:,:] = calc.divergence(u=qu, v=qv, dx=dx, dy=dy)
                plev = [300, 400, 500, 600, 700, 850, 925, 1000]
                total_q = np.trapz(q_np[::-1], plev, axis=0) * 10 ** 5
                da_np1[cnt] = np.mean(total_q)#ds2.mean()['d2m'].values - 273.15
                cnt += 1
        da_mni = np.mean(da_np1)
        da_np2[yri - 1980, :] = da_mni
    return da_np2

#specific humidity pic
sh_np2 = water_vapor_divergence_monthdata(6,7,27,0)
# #预测24年的值
yr_pre = [_ for _ in range(1980, 2024)]
mi_pre, si_pre = LinearRegression(), StandardScaler()
# #y_, x_ = si_pre.fit_transform(sh_np[:,0].reshape(-1, 1)).flatten(), np.array(yr_pre).reshape(-1, 1)
mi_pre.fit( np.array(yr_pre).reshape(-1, 1), sh_np2[:,0])
yr_24 = mi_pre.predict(np.array([[2024]]))[0]
sh_np1 = np.zeros((45,1))
sh_np1[:44,:] = sh_np2
sh_np1[44,:] = yr_24
sh_np = sh_np1 * (-1)

#sh_np = temp_monthdata(6,7,26,0)
extra_pre_df_1 = pd.read_csv('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/work_file/梅雨季逐时年极值/1965-2024_梅雨季1时年最大暴雨雨量0619.csv',index_col=0)
extra_pre_df_3 = pd.read_csv('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/work_file/梅雨季逐时年极值/1965-2024_梅雨季3时年最大暴雨雨量0619.csv',index_col=0)
extra_pre_df_6 = pd.read_csv('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/work_file/梅雨季逐时年极值/1965-2024_梅雨季6时年最大暴雨雨量0619.csv',index_col=0)
extra_pre_df_12 = pd.read_csv('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/work_file/梅雨季逐时年极值/1965-2024_梅雨季12时年最大暴雨雨量0619.csv',index_col=0)
extra_pre_df_24 = pd.read_csv('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/work_file/梅雨季逐时年极值/1965-2024_梅雨季24时年最大暴雨雨量0619.csv',index_col=0)
extra_pre_l = [extra_pre_df_1, extra_pre_df_3, extra_pre_df_6, extra_pre_df_12, extra_pre_df_24]
figi,axi = plt.subplots(3,2,figsize=(16,14), subplot_kw={'prejection':cc.PlateCarree})
axi[2,1].axis('off')
for indi, extra_pre_df in enumerate(extra_pre_l):
    col_l, p_l = [], []
    rowi,coli = indi // 3, indi % 3
    sta_lat, sta_lon = [29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75, 30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2, 118.53,118.53, 118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
    sx_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/歙县工程1/歙县工程/研究区1_4326.shp')
    for cl in extra_pre_df.columns[1:]:
        if cl != '临溪':
            corr_,p_val = stats.pearsonr(sh_np[:,0].reshape(-1,1), np.array(extra_pre_df[cl].values[15:]).reshape(-1,1))
            col_l.append(corr_), p_l.append(p_val)
        else:
            corr_, p_val = stats.pearsonr(sh_np[7:, 0].reshape(-1, 1), np.array(extra_pre_df[cl].values[22:]).reshape(-1, 1))
            col_l.append(corr_), p_l.append(p_val)
    size = np.abs(col_l) / np.max(np.abs(col_l)) * 100  # 0.1
    for ind_3, (si, pi) in enumerate(zip(col_l, p_l)):
        if si > 0:
            if pi <= 0.1:
                axi[rowi,coli].scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3], marker='^', color='#fa4224', edgecolor='k')
            else:
                axi[rowi,coli].scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3], marker='^', facecolor='none', edgecolor='k')
        else:
            if pi <= 0.1:
                axi[rowi,coli].scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3], marker='v', color='#069af3', edgecolor='k')
            else:
                axi[rowi,coli].scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3], marker='v', facecolor='none', edgecolor='k')
    # 定义 4 种不同的标记样式
    markers = ['^', 'v', '^', 'v']  # 圆形、方形、三角形、菱形
    labels = ['significant increase', 'significant decrease', 'no significant increase', 'no significant decrease']  # 对应图例名称
    colors = ['#fa4224', '#069af3', 'none', 'none']  # 颜色
    color1 = ['#fa4224', '#069af3', '#fa4224', '#069af3']  # 颜色
    # **手动创建用于图例的 scatter 对象**
    legend_handles = [plt.Line2D([rowi], [coli], marker=markers[i], color='k',linestyle='None', markerfacecolor=colors[i], markersize=8, label=labels[i]) for i in [0,2,1,3]]#取消横线,
    # 添加图例
    figi.legend(handles=legend_handles, ncol=1, loc='lower left', fontsize=8, bbox_to_anchor=(0.15,0.12))
    axi[rowi,coli].set_extent([118, 118.9, 29.5, 30.3])
    axi[rowi,coli].set_xticks(np.arange(118, 118.9, 0.2))
    axi[rowi,coli].set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=12)
    axi[rowi,coli].set_yticks(np.arange(29.5, 30.4, 0.2))
    axi[rowi,coli].set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=12)
    sx_shp.plot(ax=axi[rowi,coli], edgecolor='k', facecolor='none', zorder=2)
    axi[rowi,coli].set_title('(a) 1h extreme precipitation')
figi.savefig('water_vapor_vs_extrapre1980.jpg', dpi=300)
plt.show()


# figi,axi = plt.subplots(1,1,figsize=(6,4))
# figi_name = ['(a) May - Jul', '(b) Jun - Jul', '(c) Meiyu Period']#['(a) Jan','(b) Feb','(c) Mar','(d) Apr','(e) May','(f) Jun','(g) Jul','(h) Aug','(i) Sep', '(j) Oct', '(k) Nov', '(l) Dec']
# yr_ = [i for i in range(1980,2025)]
# yr_00 = [i for i in range(2000,2025)]
# yr_80 = [i for i in range(1980,2000)]
# axi.plot(yr_, sh_np[:,0], color='k', marker='o', markersize=4)
# mi, si = LinearRegression(), StandardScaler()
# y_, x_ = si.fit_transform(sh_np[:,0].reshape(-1, 1)).flatten(), np.array(yr_).reshape(-1, 1)
# mi.fit(x_, y_)
# inter_, slope_ = mi.intercept_, mi.coef_[0]
# y_1 = mi.predict(x_)
# y_2 = si.inverse_transform(y_1.reshape(-1, 1)).flatten()
# axi.plot(yr_, y_2, color='red',linestyle='--')
#
# mi_00, si_00 = LinearRegression(), StandardScaler()
# y_00, x_00 = si_00.fit_transform(sh_np[20:, 0].reshape(-1, 1)).flatten(), np.array(yr_00).reshape(-1, 1)
# mi_00.fit(x_00, y_00)
# inter_00, slope_00 = mi_00.intercept_, mi_00.coef_[0]
# y_1_00 = mi_00.predict(x_00)
# y_2_00 = si_00.inverse_transform(y_1_00.reshape(-1, 1)).flatten()
# axi.plot(yr_00, y_2_00, color='purple',linestyle='--')
#
# mi_80, si_80 = LinearRegression(), StandardScaler()
# y_80, x_80 = si_80.fit_transform(sh_np[:20, 0].reshape(-1, 1)).flatten(), np.array(yr_80).reshape(-1, 1)
# mi_80.fit(x_80, y_80)
# inter_80, slope_80 = mi_80.intercept_, mi_80.coef_[0]
# y_1_80 = mi_80.predict(x_80)
# y_2_80 = si_80.inverse_transform(y_1_80.reshape(-1, 1)).flatten()
# #axi.plot(yr_80, y_2_80, color='green',linestyle='--')
#
# slope1, intercept1, r_value1, p_value1, std_err1 = stats.linregress(x_.flatten(), y_)
# #if p_value1 <= 0.05:
#     #equation_ = f'y = {slope_: .2f}x+{inter_: .2f} **\np_value = {p_value1: .2f}'
# if p_value1 <= 0.1:
#     equation_ = f'y = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} *'
# elif p_value1 >= 0.1:
#     equation_ = f'y = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} '
#
# axi.text(0.05, 0.95, equation_, ha='left', va='top', transform=axi.transAxes, fontsize=12, color='red')#
# #axi[ri, coli].text(0.97, 0.95, p_val, ha='right', va='top', transform=axi[ri, coli].transAxes, fontsize=8, color='black',)# bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
# slope_00, intercept_00, r_value_00, p_value_00, std_err_00 = stats.linregress(x_00.flatten(), y_00)
# # if p_value1 <= 0.05:
# # equation_ = f'y = {slope_: .2f}x+{inter_: .2f} **\np_value = {p_value1: .2f}'
# if p_value_00 <= 0.1:
#     equation_1 = f'y = {slope_00:.2f}x {f"+ {inter_00:.2f}" if inter_00 >= 0 else f"- {-inter_00:.2f}"} *'
# elif p_value_00 >= 0.1:
#     equation_1 = f'y = {slope_00:.2f}x {f"+ {inter_00:.2f}" if inter_00 >= 0 else f"- {-inter_00:.2f}"} '
#
# axi.text(0.05, 0.88, equation_1, ha='left', va='top', transform=axi.transAxes, fontsize=12, color='purple')  #
#
# slope_80, intercept_80, r_value_80, p_value_80, std_err_80 = stats.linregress(x_80.flatten(), y_80)
# if p_value_80 <= 0.1:
#     equation_2 = f'y = {slope_80:.2f}x {f"+ {inter_80:.2f}" if inter_80 >= 0 else f"- {-inter_80:.2f}"} *'
# elif p_value_80 >= 0.1:
#     equation_2 = f'y = {slope_80:.2f}x {f"+ {inter_80:.2f}" if inter_80 >= 0 else f"- {-inter_80:.2f}"} '
#
# #axi.text(0.05, 0.81, equation_2, ha='left', va='top', transform=axi.transAxes, fontsize=12, color='green')  #
#
# axi.set_title('1000-300 hPa specific humidity in Meiyu Period', loc='center',fontsize=12)
# axi.tick_params(axis='both', labelsize=14)
# axi.grid(True, linestyle='--', alpha=0.5)
# for i in range(9):
#     de1 = np.mean(sh_np[i*5:i*5+5,0], axis=0)
#     axi.hlines(de1, yr_[i*5], yr_[i*5+4], colors='blue',linestyle='--',alpha=0.8)
# axi.tick_params(axis='both', labelsize=8)
# # if ri == 2:
# axi.set_xlabel('year', fontsize=10)
# axi.set_ylabel('water vapor convergence intensity/$10^{-5} \, \mathrm{kg \cdot m^{-2} \cdot s^{-1}}$', fontsize=8)#dewpoint temperature/°C speific humidity unit $\mathrm{kg\,m^{-2}}$  water vapor divergence/$10^{-5} \, \mathrm{kg \cdot m^{-2} \cdot s^{-1}}$'
# plt.savefig('sx_2*2region_watervapor0620.jpg', dpi=300)

#temp&dew temp pic
# tem_np = np.zeros((44,3))
# for i in range(3):
#     if i == 0:
#         tem_npi = temp_monthdata(5,7,92, 1)
#     elif i ==1:
#         tem_npi = temp_monthdata(6,7,61,1)
#     elif i == 2:
#         tem_npi = temp_monthdata(6,7,27,0)
#     tem_np[:,i] = tem_npi.reshape(44,)
# figi ,axi = plt.subplots(1,3, figsize=(12,4))
# for mni in range(3):
#     ri, coli = mni // 3, mni % 3
#     #print(da_np2[:,mni])
#     axi[coli].plot(yr_, tem_np[:,mni], color='k', marker='o', markersize=2)
#     mi, si = LinearRegression(), StandardScaler()
#     y_, x_ = si.fit_transform(tem_np[:,mni].reshape(-1, 1)).flatten(), np.array(yr_).reshape(-1, 1)
#     mi.fit(x_, y_)
#     inter_, slope_ = mi.intercept_, mi.coef_[0]
#     y_1 = mi.predict(x_)
#     y_2 = si.inverse_transform(y_1.reshape(-1, 1)).flatten()
#     axi[coli].plot(yr_, y_2, color='red')
#
#     mi_00, si_00 = LinearRegression(), StandardScaler()
#     y_00, x_00 = si_00.fit_transform(tem_np[20:, mni].reshape(-1, 1)).flatten(), np.array(yr_00).reshape(-1, 1)
#     mi_00.fit(x_00, y_00)
#     inter_00, slope_00 = mi_00.intercept_, mi_00.coef_[0]
#     y_1_00 = mi_00.predict(x_00)
#     y_2_00 = si_00.inverse_transform(y_1_00.reshape(-1, 1)).flatten()
#     axi[coli].plot(yr_00, y_2_00, color='orange')
#
#     mi_80, si_80 = LinearRegression(), StandardScaler()
#     y_80, x_80 = si_80.fit_transform(tem_np[:20, mni].reshape(-1, 1)).flatten(), np.array(yr_80).reshape(-1, 1)
#     mi_80.fit(x_80, y_80)
#     inter_80, slope_80 = mi_80.intercept_, mi_80.coef_[0]
#     y_1_80 = mi_80.predict(x_80)
#     y_2_80 = si_80.inverse_transform(y_1_80.reshape(-1, 1)).flatten()
#     axi[coli].plot(yr_80, y_2_80, color='green')
#
#     slope1, intercept1, r_value1, p_value1, std_err1 = stats.linregress(x_.flatten(), y_)
#     #if p_value1 <= 0.05:
#         #equation_ = f'y = {slope_: .2f}x+{inter_: .2f} **\np_value = {p_value1: .2f}'
#     if p_value1 <= 0.1:
#         equation_ = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} *'
#     elif p_value1 >= 0.1:
#         equation_ = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} '
#
#     axi[coli].text(0.53, 0.97, equation_, ha='left', va='top', transform=axi[coli].transAxes, fontsize=8, color='red')#
#     #axi[ri, coli].text(0.97, 0.95, p_val, ha='right', va='top', transform=axi[ri, coli].transAxes, fontsize=8, color='black',)# bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
#     slope_00, intercept_00, r_value_00, p_value_00, std_err_00 = stats.linregress(x_00.flatten(), y_00)
#     # if p_value1 <= 0.05:
#     # equation_ = f'y = {slope_: .2f}x+{inter_: .2f} **\np_value = {p_value1: .2f}'
#     if p_value_00 <= 0.1:
#         equation_1 = f'y1 = {slope_00:.2f}x {f"+ {inter_00:.2f}" if inter_00 >= 0 else f"- {-inter_00:.2f}"} *'
#     elif p_value_00 >= 0.1:
#         equation_1 = f'y1 = {slope_00:.2f}x {f"+ {inter_00:.2f}" if inter_00 >= 0 else f"- {-inter_00:.2f}"} '
#
#     axi[coli].text(0.53, 0.93, equation_1, ha='left', va='top', transform=axi[coli].transAxes, fontsize=8, color='orange')  #
#
#     slope_80, intercept_80, r_value_80, p_value_80, std_err_80 = stats.linregress(x_80.flatten(), y_80)
#     if p_value_80 <= 0.1:
#         equation_2 = f'y1 = {slope_80:.2f}x {f"+ {inter_80:.2f}" if inter_80 >= 0 else f"- {-inter_80:.2f}"} *'
#     elif p_value_80 >= 0.1:
#         equation_2 = f'y1 = {slope_80:.2f}x {f"+ {inter_80:.2f}" if inter_80 >= 0 else f"- {-inter_80:.2f}"} '
#
#     axi[coli].text(0.53, 0.89, equation_2, ha='left', va='top', transform=axi[coli].transAxes, fontsize=8, color='green')  #
#
#     axi[coli].set_title(figi_name[mni], loc='left',fontsize=8)
#     for i in range(9):
#         if i != 8:
#             de1 = np.mean(tem_np[i*5:i*5+5,mni], axis=0)
#             axi[coli].hlines(de1, yr_[i*5], yr_[i*5+4], colors='blue')
#         else:
#             de1 = np.mean(tem_np[i*5:, mni], axis=0)
#             axi[coli].hlines(de1, yr_[i*5], yr_[-1], colors='blue')
#     axi[coli].tick_params(axis='both', labelsize=8)
#     # if ri == 2:
#     axi[coli].set_xlabel('year', fontsize=8)
#     if coli == 0:
#         axi[coli].set_ylabel('speific humidity/$\mathrm{kg\,m^{-2}}$', fontsize=8)#dewpoint temperature/°C
# plt.savefig('sx_2*2region_sh0614.jpg', dpi=300)
#plt.show()