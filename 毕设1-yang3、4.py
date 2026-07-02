# -*- coding：utf-8 -*-
import pandas as pd
import numpy as np
import os
import xarray as xr
import geopandas as gpd
import rioxarray as rio
from eofs.standard import Eof
import matplotlib.pyplot as plt
import calendar
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import linregress, pearsonr
from scipy.linalg import svd
import cartopy.crs as ccrs
import cartopy.feature as cf
from scipy.interpolate import Rbf
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('TkAgg')
#plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

#sequence
dir_sm = '/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/Volumetric_soil_water_top1m'
dir_pre = '/data1/data/ERA5-daily/single_levels/total_precipitation'
ytz_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/shps/Export_Output.shp')
#ytz_shp = ytz_shp.to_crs(epsg=4326)
city_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/China_shp/province_shp/province.shp')
spec_ds = xr.open_dataset(os.path.join(dir_sm, 'era5.ytz_up.vsw_1m.%s.nc'%(str(1979))))
lon_, lat_ = spec_ds.lon, spec_ds.lat
lon, lat = np.meshgrid(lon_, lat_)
spec_ds.rio.write_crs('EPSG:4326', inplace=True)
clip_specds = spec_ds.rio.clip(ytz_shp.geometry, ytz_shp.crs, drop=True, all_touched=True)
sm_l, sm_np, sm_np1 = [], np.zeros((45, 9801)), np.zeros((81, 121, 45))
tp_np1 = np.zeros((81, 121, 45))
mean_70, mean_80, mean_90, mean_00, mean_10, mean_20 = [], [], [], [], [], []
title_l = ['(a) sunmmer', '(b) June', '(c) July', '(d) August']
mn_l = [[6,7,8], [6], [7], [8]]
# fig1,ax1 = plt.subplots(2,2,figsize=((10,7.5)), subplot_kw={'projection': ccrs.PlateCarree()})
# for indm, mni in enumerate(mn_l):
#     for yi in range(1979,2024):
#         ds = xr.open_dataset(os.path.join(dir_sm, 'era5.ytz_up.vsw_1m.%s.nc'%(str(yi))))
#         ds.rio.write_crs('EPSG:4326', inplace=True)
#         clip_ds = ds.rio.clip(ytz_shp.geometry, ytz_shp.crs, drop=True, all_touched=True)
#         stack_ds = ds.stack(space=['lat','lon']).reset_index('space')
#         da = clip_ds['sm_1m'].isel(time=clip_ds['time'].dt.month.isin(mni))
#         stack_da = stack_ds['sm_1m'].isel(time=clip_ds['time'].dt.month.isin(mni))
#         dai = ds['sm_1m'].isel(time=ds['time'].dt.month.isin(mni))
#         da1, da2 = np.nanmean(da.values), np.nanmean(stack_da.values, axis=0)
#         sm_l.append(da1)
#         sm_np[yi-1979, :] = da2
#         da3 = np.nanmean(dai.values, axis=2)
#         sm_np1[:,:,yi-1979] = da3
#     for yi in range(1979,2024):
#         day_sum = 0
#         for mnii in mni:
#             day_sum += calendar.monthrange(2023, mnii)[1]
#         tp_npi = np.zeros((81, 121, day_sum))
#         cnt = 0
#         for mni2 in mni:
#             for di in range(1, calendar.monthrange(yi, mni2)[1]+1):
#                 ds = xr.open_dataset(os.path.join(dir_pre, 'total_precipitation%4d_%2d_%2d.nc'%(yi,mni2,di)))
#                 da = ds['tp'].sel(latitude=slice(40,20), longitude=slice(85,115))
#                 da.sortby('latitude')
#                 tp_npi[:,:, cnt] = da.values * 1000
#                 cnt += 1
#         tp_np1[:,:, yi-1979] = np.nanmean(tp_npi, axis=2)
#     cor_np1, p_np1 = np.zeros((81,121)), np.zeros((81,121))
#     for i in range(81):
#         for j in range(121):
#             sm_dai, tp_dai = sm_np1[i,j,:], tp_np1[i,j,:]
#             if np.isnan(sm_dai).any() or np.isnan(tp_dai).any():
#                 cor_np1, p_np1 =np.nan, np.nan
#             else:
#                 cor1, p_value1 = pearsonr(sm_dai.reshape(45,), tp_dai.reshape(45,))
#                 cor_np1[i,j,:], p_np1[i,j,:] = cor1, p_value1
#     ri, ci = indm // 2, indm % 2
#     loni, lati = np.linspace(85, 115, 200), np.linspace(20, 40, 200)
#     lon1, lat1 = np.meshgrid(loni, lati)
#     rbf = Rbf(lon, lat, cor_np1, function='gaussian')
#     z = rbf(lon1, lat1)
#     z_da = xr.DataArray(z, coords=[lat1, lon1], dims=['lat', 'lon'])
#     z_da = z_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
#     z_da = z_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
#     z_clip = z_da.rio.clip(ytz_shp.geometry.values, ytz_shp.crs, drop=True)
#     #print(np.nanmax(z_clip.values), np.nanmin(z_clip.values))
#     lat_clip, lon_clip = z_clip['lat'].values, z_clip['lon'].values
#     lonclip, latclip = np.meshgrid(lon_clip, lat_clip)
#     ax1[ri,ci].set_extent([88, 114, 22, 38], crs=ccrs.PlateCarree())  # 20 85 40 115
#     ax1[ri,ci].set_xticks(np.arange(90, 115, 5))
#     ax1[ri,ci].set_xticklabels(['90°E', '95°E', '100°E','105°E', '110°E'], fontsize=8)
#     ax1[ri,ci].set_yticks(np.arange(25, 39, 5))
#     ax1[ri,ci].set_yticklabels([ '25°N', '30°N', '35°N'], fontsize=8)
#     ac1 = ax1[ri,ci].contourf(lonclip, latclip, z_clip,levels=[-0.3,-0.2,-0.1,0,0.1,0.2,0.3],cmap='coolwarm', transform=ccrs.PlateCarree())
#     shp1_feature = cf.ShapelyFeature(ytz_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
#     shp2_feature = cf.ShapelyFeature(city_shp.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none', zorder=1)
#     ax1[ri,ci].add_feature(shp1_feature)
#     ax1[ri,ci].add_feature(shp2_feature)
#     ax1[ri,ci].set_title(title_l[indm],loc='left', fontsize=8)
#     cb1 = fig1.add_axes([0.88,0.2,0.01,0.47])
#     cb11 = plt.colorbar(ac1, cax=cb1, orientation='vertical')
#     cb11.ax.tick_params(labelsize=6)
# plt.show()
#     if yi == 1979:
#         mean_70.append(da1)
#     elif 1980 <= yi <= 1989:
#         mean_80.append(da1)
#     elif 1990 <= yi <= 1999:
#         mean_90.append(da1)
#     elif 2000 <= yi <= 2009:
#         mean_00.append(da1)
#     elif 2010 <= yi <= 2019:
#         mean_10.append(da1)
#     elif yi >= 2020:
#         mean_20.append(da1)
# print(sm_l)
# yrl = [_ for _ in range(1979,2024)]
# yr_2d, sm_2d = np.array(yrl).reshape(-1,1), np.array(sm_l)
# s_, l_ = StandardScaler(), LinearRegression()
# sm_scaled = s_.fit_transform(sm_2d.reshape(-1,1)).flatten()
# l_.fit(yr_2d, sm_scaled)
# inter, slope = l_.intercept_, l_.coef_[0]
# sm1 = l_.predict(yr_2d)
# sm2 = s_.inverse_transform(sm1.reshape(-1,1)).flatten()
# fig1, ax1 = plt.subplots(figsize=(10,8))
# ax1.plot(yrl, sm_l, color='k')
# ax1.plot(yrl, sm2, color='red')
# slope1, intercept1, r_value1, p_value1, std_err1 = linregress(yr_2d.flatten(), sm_scaled)
# if p_value1 <= 0.1:
#     equation_ = f'y = {slope: .2f}x+{inter: .2f} *\np_value = {p_value1: .2f}'
# elif p_value1 > 0.1:
#     equation_ = f'y = {slope: .2f}x+{inter: .2f}\np_value = {p_value1: .2f}'
# ax1.text(0.97, 0.97, equation_, ha='right', va='top', transform=ax1.transAxes, fontsize=12, color='black', bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))
# ax1.hlines(np.nanmean(mean_70),1979,1980, colors='blue')
# ax1.hlines(np.nanmean(mean_80),1980,1989, colors='blue')
# ax1.hlines(np.nanmean(mean_90),1990,1999, colors='blue')
# ax1.hlines(np.nanmean(mean_00),2000,2009, colors='blue')
# ax1.hlines(np.nanmean(mean_10),2010,2019, colors='blue')
# ax1.hlines(np.nanmean(mean_20),2020,2023, colors='blue')
# ax1.set_xlabel('Year', fontsize=14)
# ax1.set_ylabel('Soil Moisture/(m³ m⁻³)', fontsize=14)
#plt.show()
# #eof
# #sm_eof = sm_np.reshape((45,9801))
# solver = Eof(sm_np)
# eof_mode, pc_mode, variance_fraction = solver.eofs(), solver.pcs(), solver.varianceFraction()
# labda_erros = solver.northTest()
# print(variance_fraction)
#
# # (2) 对EOF进行Varimax旋转
# def varimax(Phi, gamma=1.0, max_iter=100, tol=1e-6):
#     """Varimax旋转"""
#     p, k = Phi.shape
#     R = np.eye(k)
#     for _ in range(max_iter):
#         Lambda = Phi @ R
#         tmp = Lambda**3 - (gamma / p) * Lambda @ np.diag(np.diag(Lambda.T @ Lambda))
#         u, s, vh = svd(Phi.T @ tmp)
#         R_new = u @ vh
#         if np.linalg.norm(R_new - R) < tol:
#             break
#         R = R_new
#     return Phi @ R, R
#
# rotated_eofs, rot_mat = varimax(eof_mode.T)  # 转置以匹配载荷矩阵
# rotated_pcs = pc_mode @ rot_mat.T  # 旋转后的主成分
#
# total_variance = np.sum(variance_fraction)
# rotated_variance = np.var(rotated_pcs, axis=0) / total_variance
# mode_l = []
# print(rotated_eofs, rotated_variance)
# rotated_error = rotated_variance * np.sqrt(2 / 45)  # 误差估计
# for i in range(4):
#     if rotated_variance[i] - rotated_variance[i+1] > rotated_error[i]:
#         print(i+1)
#         mode_l.append(i)
#
# fig2, ax2 = plt.subplots(2,2, figsize=(10,7.5), subplot_kw={'projection': ccrs.PlateCarree()})
# lon_1, lat_1 = np.linspace(85,115,200), np.linspace(20,40,200)
# lon1, lat1 = np.meshgrid(lon_1, lat_1)
# title_l = ['(a)','(b)', '(c)', '(d)']
# for inde, i in enumerate(mode_l):
#     ri1, ci1 = inde // 2, inde % 2
#     ri2, ci2 = inde+1 // 2, inde+1 % 2
#     rbf = Rbf(lon, lat, rotated_eofs[:, i].reshape(81,121), function='gaussian')
#     z = rbf(lon1, lat1)
#     z_da = xr.DataArray(z, coords=[lat_1, lon_1], dims=['lat', 'lon'])
#     z_da = z_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
#     z_da = z_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
#     z_clip = z_da.rio.clip(ytz_shp.geometry.values, ytz_shp.crs, drop=True)
#     print(np.nanmax(z_clip.values), np.nanmin(z_clip.values))
#     lat_clip, lon_clip = z_clip['lat'].values, z_clip['lon'].values
#     lonclip, latclip = np.meshgrid(lon_clip, lat_clip)
#     ax2[inde, 0].set_extent([88, 114, 22, 38], crs=ccrs.PlateCarree())  # 20 85 40 115
#     ax2[inde, 0].set_xticks(np.arange(90, 115, 5))
#     ax2[inde, 0].set_xticklabels(['90°E', '95°E', '100°E','105°E', '110°E'], fontsize=8)
#     ax2[inde, 0].set_yticks(np.arange(25, 39, 5))
#     ax2[inde, 0].set_yticklabels([ '25°N', '30°N', '35°N'], fontsize=8)
#     ac1 = ax2[inde, 0].contourf(lonclip, latclip, z_clip,levels=[-0.3,-0.2,-0.1,0,0.1,0.2,0.3],cmap='coolwarm', transform=ccrs.PlateCarree())
#     shp1_feature = cf.ShapelyFeature(ytz_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
#     shp2_feature = cf.ShapelyFeature(city_shp.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none', zorder=1)
#     ax2[inde, 0].add_feature(shp1_feature)
#     ax2[inde, 0].add_feature(shp2_feature)
#     ax2[inde, 0].set_title('%s REOF%d'%(title_l[inde*2], i+1)+f'{rotated_variance[i]*100: .2f}%',loc='left', fontsize=8)
#     cb1 = fig2.add_axes([0.48,0.57-0.42*ri2,0.01,0.27])
#     cb11 = plt.colorbar(ac1, cax=cb1, orientation='vertical')
#     cb11.ax.tick_params(labelsize=6)
#
#     yr_ = np.arange(0,45,1)
#     ax2[inde, 1].axis('off')
#     ax21 = fig2.add_axes([0.58,0.57-0.42*ri2,0.3,0.27])
#     color1 = ['#fa4224' if val >= 0 else '#069af3' for val in rotated_pcs[:,i]]
#     ax21.bar(yr_, rotated_pcs[:,i].flatten(), color=color1)
#     z11 = np.polyfit(yr_, rotated_pcs[:,i].flatten(), 1)
#     tend1 = np.polyval(z11, yr_)
#     ax21.plot(yr_, tend1, color='k')
#     smoo1 = gaussian_filter(rotated_pcs[:,i].flatten(), sigma=2)
#     ax21.plot(yr_, smoo1, color='grey')
#     ax21.set_title('%s PC%d'%(title_l[inde*2+1], i+1) ,loc='left', fontsize=8)
#     ax21.set_xticks(np.arange(1, 45, 10))
#     ax21.set_xticklabels(np.arange(1980, 2024, 10))
#     ax21.set_xlabel('Year', fontsize=8)
#     ax21.set_ylabel('Amplitude', fontsize=8)
#     ax21.tick_params(axis='both', labelsize=8)
#
# #plt.show()
# fig1.savefig('八月时间序列.jpg',dpi=300)
# fig2.savefig('八月空间变化.jpg',dpi=300)

#土壤湿度趋势空间分布
fig1,ax1 = plt.subplots(1,1,figsize=((10,7.5)), subplot_kw={'projection': ccrs.PlateCarree()})
#for indm, mni in enumerate(mn_l):
for yi in range(1979,2024):
    ds = xr.open_dataset(os.path.join(dir_sm, 'era5.ytz_up.vsw_1m.%s.nc'%(str(yi))))
    ds.rio.write_crs('EPSG:4326', inplace=True)
    clip_ds = ds.rio.clip(ytz_shp.geometry, ytz_shp.crs, drop=True, all_touched=True)
    stack_ds = ds.stack(space=['lat','lon']).reset_index('space')
    da = clip_ds['sm_1m'].isel(time=clip_ds['time'].dt.month.isin(mn_l[0]))
    stack_da = stack_ds['sm_1m'].isel(time=clip_ds['time'].dt.month.isin(mn_l[0]))
    dai = ds['sm_1m'].isel(time=ds['time'].dt.month.isin(mn_l[0]))
    da1, da2 = np.nanmean(da.values), np.nanmean(stack_da.values, axis=0)
    sm_l.append(da1)
    sm_np[yi-1979, :] = da2
    da3 = np.nanmean(dai.values, axis=2)
    sm_np1[:,:,yi-1979] = da3
# for yi in range(1979,2024):
#     day_sum = 0
#     for mnii in mni:
#         day_sum += calendar.monthrange(2023, mnii)[1]
#     tp_npi = np.zeros((81, 121, day_sum))
#     cnt = 0
#     for mni2 in mni:
#         for di in range(1, calendar.monthrange(yi, mni2)[1]+1):
#             ds = xr.open_dataset(os.path.join(dir_pre, 'total_precipitation%4d_%2d_%2d.nc'%(yi,mni2,di)))
#             da = ds['tp'].sel(latitude=slice(40,20), longitude=slice(85,115))
#             da.sortby('latitude')
#             tp_npi[:,:, cnt] = da.values * 1000
#             cnt += 1
#     tp_np1[:,:, yi-1979] = np.nanmean(tp_npi, axis=2)
yrl = [_ for _ in range(1979,2024)]
cor_np1, p_np1 = np.zeros((81,121)), np.zeros((81,121))
for i in range(81):
    for j in range(121):
        sm_dai = sm_np1[i,j,:]
        if np.isnan(sm_dai).any():
            cor_np1, p_np1 =np.nan, np.nan
        else:
            #cor1, p_value1 = pearsonr(sm_dai.reshape(45,), tp_dai.reshape(45,))
            cor1,_,_,p_value1,_,_ = linregress(yrl, sm_dai)
            cor_np1[i,j,:], p_np1[i,j,:] = cor1, p_value1
#ri, ci = indm // 2, indm % 2
loni, lati = np.linspace(85, 115, 200), np.linspace(20, 40, 200)
lon1, lat1 = np.meshgrid(loni, lati)
rbf = Rbf(lon, lat, cor_np1, function='gaussian')
z = rbf(lon1, lat1)
z_da = xr.DataArray(z, coords=[lat1, lon1], dims=['lat', 'lon'])
z_da = z_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
z_da = z_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
z_clip = z_da.rio.clip(ytz_shp.geometry.values, ytz_shp.crs, drop=True)
#print(np.nanmax(z_clip.values), np.nanmin(z_clip.values))
lat_clip, lon_clip = z_clip['lat'].values, z_clip['lon'].values
lonclip, latclip = np.meshgrid(lon_clip, lat_clip)
ax1.set_extent([88, 114, 22, 38], crs=ccrs.PlateCarree())  # 20 85 40 115
ax1.set_xticks(np.arange(90, 115, 5))
ax1.set_xticklabels(['90°E', '95°E', '100°E','105°E', '110°E'], fontsize=8)
ax1.set_yticks(np.arange(25, 39, 5))
ax1.set_yticklabels([ '25°N', '30°N', '35°N'], fontsize=8)
ac1 = ax1.contourf(lonclip, latclip, z_clip,levels=[-0.3,-0.2,-0.1,0,0.1,0.2,0.3],cmap='coolwarm', transform=ccrs.PlateCarree())
shp1_feature = cf.ShapelyFeature(ytz_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
shp2_feature = cf.ShapelyFeature(city_shp.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none', zorder=1)
ax1.add_feature(shp1_feature)
ax1.add_feature(shp2_feature)
#ax1.set_title(title_l[indm],loc='left', fontsize=8)
cb1 = fig1.add_axes([0.88,0.2,0.01,0.47])
cb11 = plt.colorbar(ac1, cax=cb1, orientation='vertical')
cb11.ax.tick_params(labelsize=6)
plt.savefig(r'/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/pythonProject5/夏季土壤湿度趋势空间分布.jpg',dpi=300)
plt.show()