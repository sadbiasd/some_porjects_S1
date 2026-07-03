import xarray as xr
import numpy as np
import metpy.units as units
import metpy.calc as calc
import pandas as pd
import glob
import matplotlib.pyplot as plt

#分型特征
def get_nc_(val_name, yr1, mn1, d1, loni, lati, plevi, var_):
    dir1_ = f'/data1/data/ERA5-daily/pressure_levels/{val_name}/{yr1}'
    dsi_ = xr.open_dataset(dir1_, 'era5.%s.%04d%02d%02d.nc'%(val_name, yr1, mn1, d1))
    dsi2_ = dsi_[var_].sel(lon=loni, lat=lati, plev=plevi).values

    return dsi2_
def change_omega_units(omega, tem, plev):
    w_arr = np.zeros_like(omega.shape)
    for i in omega.shape[0]:
        for indi_, plevi in enumerate(plev):
            w_arr[i, indi_,:,:] = calc.vertical_velocity(omega[i, indi_,:,:]*units('Pa/s'), plevi*units.Pa, (tem[i, indi_,:,:]-273.15)*units.degC)
    return w_arr

specific_ds = xr.open_dataset('/data1/data/ERA5-daily/pressure_levels/omega/1973/era5.omega.19730115.nc')
specific_dsi = specific_ds.sel(plev=slice(100000,10000), lat=slice(31,33), lon=slice(117,121))

def get_data(files):
    for fi in files:
        dfi = pd.read_csv(fi, index_col=0)
        dfi.index = pd.to_datetime(dfi.index)
        omega_arr, vwnd_arr_, uwnd_arr, tem_arr, div_arr = np.zeros((len(dfi.index), len(specific_dsi.plev), len(specific_dsi.lon), len(specific_dsi.lat)))
        for idi_, datei in enumerate(dfi.index):
            omega_arr[idi_,:,:,:], vwnd_arr_[idi_,:,:,:], uwnd_arr[idi_,:,:,:], tem_arr[idi_,:,:,:], div_arr[idi_,:,:,:] = get_nc_('omega',datei.year, datei.month, datei.day,slice(117,121), slice(31,33), slice(100000,10000),'w'),\
                                                                                                                           get_nc_('vwnd', datei.year, datei.month, datei.day, slice(117, 121), slice(31, 33), slice(100000, 10000),'v'),\
                                                                                                                           get_nc_('uwnd',datei.year, datei.month, datei.day,slice(117,121), slice(31,33), slice(100000,10000),'u'),\
                                                                                                                           get_nc_('temp',datei.year, datei.month, datei.day,slice(117,121), slice(31,33), slice(100000,10000),'t'),\
                                                                                                                           get_nc_('divergence',datei.year, datei.month, datei.day,slice(117,121), slice(31,33), slice(100000,10000),'d')
        w_arr_ = change_omega_units(omega_arr, specific_dsi.plev, tem_arr)
        yield omega_arr, vwnd_arr_, uwnd_arr, div_arr, w_arr_

def draw_vertical_profile(ax,div_mean, vwnd_mean, w_mean, uwnd_mean, title_name):
    level = np.arange(-5, 5.5, 0.5).round(1)
    color_list = ['#2400D6', '#1E0FE8', '#2134FC', '#326FFE', '#3D88FF', '#56AFFF', '#65C2FF', '#88DEFF', '#AAF2FE','#BCF9FE', '#EAFFFF',
                  '#FFFFEA', '#FEF1BC', '#FED699', '#FFC188', '#FE9264', '#FE7855', '#FF3D3D', '#F72735', '#E71E31','#BE0B28', '#A50023']
    lat_grid, lev_grid = np.meshgrid(specific_dsi.lat, specific_dsi.plev / 100)

    div_contour = ax.contourf(specific_dsi.lat, specific_dsi.plev / 100, div_mean,levels=level,colors=color_list,extend='both')
    div_contour_lines = ax.contour(specific_dsi.lat, specific_dsi.plev / 100, div_mean,levels=level[::1],colors='k',linewidths=0.5)  # 每隔一条线画
    ax.clabel(div_contour_lines, div_contour_lines.levels[::2],inline=True,fmt='%d',fontsize=7,colors='k', zorder=3)
    h1 = ax.quiver(lat_grid[::1, ::4], lev_grid[::1, ::4],vwnd_mean[::1, ::4], w_mean[::1, ::4],width=0.003, scale=5, pivot='tail', color='k')
    qk = ax.quiverkey(h1, X=0.96, Y=1.03, U=0.5, angle=0, label='0.8',  labelpos='S',  color='k', labelcolor='k', fontproperties={'size': 8}, labelsep=0.02)
    # ax.fill_between(lat,oro_array[::-1],1000,where=(oro_array[::-1] < 1000),color='grey',alpha=1,zorder=5)
    for i, lat_i in enumerate([31,32,33]):
        ax.axvline(x=lat_i, color='tab:green', linestyle='--', linewidth=2, alpha=0.8)
        # for i in range(0, len(lat), 5):
        if uwnd_mean[i] > 0:  # 西风（正）
            ax.plot(specific_dsi.lat[i], 850, 'x', color='tab:blue', markersize=6.5, markeredgewidth=1, zorder=10)
        elif uwnd_mean[i] < 0:  # 东风（负）
            ax.plot(specific_dsi.lat[i], 850, 'x', color='tab:red', markersize=6.5, markeredgewidth=1, zorder=10)
    ax.set_ylim(1000, 100)
    ax.set_xlim(17, 41)
    ax.set_yticks([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100])
    ax.set_xlabel('Latitude', fontsize=12)
    ax.set_ylabel('Pressure Level(hPa)', fontsize=12)
    ax.tick_params(axis='both', labelsize=10)
    ax.set_title(title_name, fontsize=12)

    cbar = plt.colorbar(div_contour, ax=ax,orientation='vertical',fraction=0.05, pad=0.06,  aspect=40,shrink=0.8, ticks=level[::2])  # 刻度位置
    cbar.ax.tick_params(labelsize=11)
    cbar.outline.set_visible(False)

fig4, ax4 = plt.subplots(1,2, figsize=(12,6))
files = glob.glob('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/补充修改内容/南京暴雨天气聚类(风场和整层水汽)/南京暴雨天气聚类(风场和整层水汽)\1*.csv')
title_nal = ['(a)', '(b)']
for ind1_, (omega_arr, vwnd_arr_, uwnd_arr, div_arr, w_arr_) in enumerate(get_data(files)):
    omega_mean, vwnd_mean, uwnd_mean, div_mean, w_mean = np.mean(omega_arr, axis=(0,2)), np.mean(vwnd_arr_, axis=(0,2)),np.mean(uwnd_arr, axis=(0,2)), np.mean(div_arr, axis=(0,2)), np.mean(w_arr_, axis=(0,2))
    draw_vertical_profile(ax4[ind1_], div_mean, vwnd_mean, w_mean,uwnd_mean, title_nal[ind1_])
fig4.savefig('/data1/data/ERA5-daily/single_levels/Surface_net_solar_radiation/补充修改内容/南京暴雨天气聚类(风场和整层水汽)/1站垂直剖面.jpg', dpi=300)