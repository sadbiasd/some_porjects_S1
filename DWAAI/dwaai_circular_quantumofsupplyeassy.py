# -*- coding：utf-8 -*-
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.colors as mcolors
import cartopy.crs as ccr
import cartopy.feature as cf
import metpy.constants as cons
import xarray as xr
import metpy.calc as calc
import geopandas as gpd
import datetime as dt
import sys
sys.path.insert(0, '/data1/lywang/files_in_volumetric_soil_water/pythonProject4')
from typicalevent_drought_circular_ananlysis_fdessay import (gather_eventdate_atomo_arr_dalyed, draw_wind_hgt_field,draw_watervapor_field)


#挑出覆盖面积比较广的事件进行环流分析，前44天，前30天，前20天，前10天，前5天，后一天，后3天，后5天+差值，位势高度、风场、水汽场/
# 典型年与气候态差值，典型年直接根据值来挑，站次比一半，顺带看有没有对应的年份
def seperate_date(l):
    l1 =set(l)
    return l1

def get_single_atomo_data_update_1217(eventnum,dyanum, *args):#For event anomly
    ind1, lai, event_date_L, st_yr, end_yr, atomo_var_dir, a_tomo_file_name, a_tomo_var_name, a_tomo_var_name1 = args
    lat_range1, lat_range, lon_range = slice(0, 60), slice(60, 0), slice(60, 140)
    single_event_arr_ = np.zeros((17, 241, 321, len(event_date_L)))
    single_event_perdayyr =  np.full((17, 241, 321, eventnum, dyanum, (end_yr-st_yr+1)), np.nan)
    event_day_clim = np.full((17, 241, 321, eventnum, dyanum), np.nan)
    data_yr = {}
    date_records = sorted(set((yri, di.month, di.day) for yri in range(st_yr, end_yr + 1) for datei in event_date_L for di in datei))
    for yri in range(st_yr, end_yr + 1):
        file_l = [os.path.join(atomo_var_dir, str(yri), f'{a_tomo_file_name}' % (yri2, mni2, dayi2)) for (yri2, mni2, dayi2) in date_records if yri2 == yri]
        dsi = xr.open_mfdataset(file_l, combine='by_coords')
        if 'lat' in dsi.dims:
            dsi1 = dsi.sel(lat=lat_range1, lon=lon_range)
        elif 'latitude' in dsi.dims:
            dsi1 = dsi.sel(latitude=lat_range, longitude=lon_range)[:, ::-1, :]
        data_yr[yri] = dsi1
    for ind2, eventi in enumerate(event_date_L):
        event_peryr = []
        for yri in range(st_yr, end_yr + 1):
            ds_peryr = data_yr[yri]
            event_tiem = [pd.Timestamp(yri, di.month, di.day) for di in eventi]
            sub_ds_inyr = ds_peryr.sel(time=event_tiem)
            single_event_perdayyr[:,:,:,ind2,:,yri-st_yr] = sub_ds_inyr[a_tomo_var_name].values.reshape(17,241,321,49)
            event_peryr.append(sub_ds_inyr)
        event_clim = xr.concat(event_peryr, dim='time').mean(dim='time')
        single_event_arr_[:, :, :, ind2] = event_clim[a_tomo_var_name].values  # np.mean(event_clim, axis=3)
    event_day_clim[:,:,:,:,:] = np.nanmean(single_event_perdayyr, axis=5)
    single_event_mean_arr_ = np.mean(single_event_arr_, axis=3)
    return single_event_mean_arr_, single_event_arr_, event_day_clim

def gather_eventdate_atomo_arr_dalyed_update917(date_l,eventnum, atomo_var_dir, a_tomo_file_name, a_tomo_var_name, a_tomo_var_name1):
    arr1, arr2 = gather_eventdate_atomo_arr_dalyed(date_l,atomo_var_dir, a_tomo_file_name, a_tomo_var_name, a_tomo_var_name1)
    arr2_1 = arr2.reshape((arr2.shape[0], arr2.shape[1], arr2.shape[2], eventnum, int(len(date_l)/eventnum)))
    arr2_2 = np.nanmean(arr2_1, axis=4).reshape((arr2.shape[0], arr2.shape[1], arr2.shape[2], eventnum))
    return arr1, arr2_2, arr2_1

def paired_permutation(arr1, arr2, axis=(-1), B=500, rngnum=42, bothside=True):
    rng = np.random.default_rng(rngnum)
    assert arr1.shape == arr2.shape, "shape of arrays must be same!"
    n1, n2 = arr1.shape[axis], arr2.shape[axis]
    delta1 = np.nanmean(arr1- arr2, axis=axis)
    counti = np.zeros_like(delta1, dtype=np.int64)

    for b in range(B):
        signs = rng.choice([-1,1], size=n1)
        shape = [1]*delta1.ndim
        shape[axis] = n1
        signs = signs.reshape(shape)

        delta_b = np.nanmean(delta1*signs, axis=axis)
        if bothside:
            counti += (np.abs(delta_b) >= np.abs(delta1))
        else:
            counti += (delta_b >= delta1)
    p_value = (counti+1) / (B+1)
    return delta1, p_value
def FDR(parr, alpha=0.1):
    p_flat = parr.flatten()
    n = len(p_flat)
    sorti = np.argsort(p_flat)
    p_sort = p_flat[sorti]

    k = np.arange(1, n+1)
    passed = p_sort <= (k/n)*alpha
    if passed.any():
        k_max = np.max(np.where(passed)[0])+1#为了符合k的从1开始取值
        p_thre = p_sort[k_max-1]#为了代码索引
    else:
        p_thre = 0
    significant_ = (parr < p_thre)
    return significant_, p_thre

def draw_significant(significant_arr, lat,lon, ax, style='..'):
    if style=='..':
        ax.contourf(lon, lat, significant_arr.astype(float), levels=[0.5, 1.5], colors='none', hatches=['....'], extend='both', zorder=3)
    elif style=='\\':
        ax.contourf(lon, lat, significant_arr.astype(float), levels=[0.5, 1.5], colors='none', hatches=['\\\\'], extend='both', zorder=3)
    elif style=='//':
        ax.contourf(lon, lat, significant_arr.astype(float), levels=[0.5, 1.5], colors='none', hatches=['////'], extend='both', zorder=3)
    elif style=='line':
        ax.contour(lon, lat, significant_arr.astype(float), levels=[0.5], colors='tab:green', linewidths=0.8, zorder=3)
    return ax

def significant_func(arr1, arr2, lat, lon, ax, stylei):
    _, pval = paired_permutation(arr1, arr2)
    signifi_arr, p_thre = FDR(pval)
    ax = draw_significant(signifi_arr, lat, lon, ax, style=stylei)
    return ax

def draw_omega(omega_arr, ax, fig, omega_level, axtitle):
    lon1, lat1 = [j for j in np.arange(96, 110.25, 0.25)], [i for i in np.arange(25, 35.25, 0.25)]

    ax.set_xticks(np.arange(96, 111, 4))
    ax.set_xticklabels(['96°E', '100°E', '104°E', '108°E'], fontsize=18)
    ax.set_yticks(np.arange(25, 36, 2))
    ax.set_yticklabels(['25°N', '27°N', '29°N', '31°N', '33°N', '35°N'], fontsize=18)
    ax.add_feature(cf.BORDERS, edgecolor='grey', linewidth=1)
    ax.add_feature(cf.COASTLINE, edgecolor='grey', linewidth=1)
    ytz_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/shps/Export_Output.shp')
    ytz_shp.plot(ax=ax, edgecolor='tab:red', facecolor='none', zorder=2, linewidth=1)

    ci = ax.contourf(lon1, lat1, omega_arr, levels=omega_level, zorder=1, cmap='coolwarm', extend='both')
    c2 = ax.contour(lon1, lat1, omega_arr, levels=omega_level, zorder=2,colors='k', linewidths=1.5, linestyles='--', alpha=0.8)
    ax.clable(c2, inline=True, fontsize=12)

    ax.set_title(axtitle, loc='left', fontsize=18)
    cbi = fig.colorbar(ci, ax=ax, orientation='vertical', extend='both', pad=0.05, fraction=0.025, shrink=0.8, aspect=50)
    cbi.set_ticklabels([f'{ticki:.0f}' for ticki in omega_level], fontsize=16)

    return ax

def calc_watervapor(uwind_arri, vwind_arri, q_arri, lon1, lat1):
    lon1_meah, lat1_mesh = np.meshgrid(lon1, lat1)
    plevels = [300, 400, 500, 600, 700, 850, 925, 1000]
    dx, dy = calc.lat_lon_grid_deltas(lon1_meah, lat1_mesh)

    divq, uq, vq = np.zeros((8, len(lat1), len(lon1))), np.zeros((8, len(lat1), len(lon1))), np.zeros((8, len(lat1), len(lon1)))
    for pi in range(0, 8):
        ui, vi, qi = uwind_arri[pi, :, :], vwind_arri[pi, :, :], q_arri[pi, :, :]
        uqi, vqi = ui * qi / (cons.g * 10 ** (-2)), vi * qi / (cons.g * 10 ** (-2))
        uq[pi, :, :], vq[pi, :, :] = uqi, vqi
        divq[pi, :, :] = calc.divergence(u=uqi, v=vqi, dx=dx, dy=dy)
    totalq = np.trapz(divq[::-1], plevels, axis=0) * 10 ** 5
    totaluq = np.trapz(uq[::-1], plevels, axis=0) / 100
    totalvq = np.trapz(vq[::-1], plevels, axis=0) / 100

    return totaluq, totalvq, totalq

def calc_watervapor_changeaxis(uwind_arri, vwind_arri, q_arri, lon1, lat1):
    uarrt, varrt, qarrt = np.moveaxis(uwind_arri, [3, 4, 0, 1, 2], [0, 1, 2, 3, 4]), np.moveaxis(vwind_arri, [3, 4, 0, 1, 2], [0, 1, 2, 3, 4]), \
                          np.moveaxis(q_arri, [3, 4, 0, 1, 2], [0, 1, 2, 3, 4])
    lon1_meah, lat1_mesh = np.meshgrid(lon1, lat1)
    plevels = [300, 400, 500, 600, 700, 850, 925, 1000]
    dx, dy = calc.lat_lon_grid_deltas(lon1_meah, lat1_mesh)
    dx1, dy1 = dx[None, None, None,:,:], dy[None, None, None,:,:]

    uq, vq = uarrt * qarrt / (cons.g * 10 ** (-2)), varrt * qarrt / (cons.g * 10 ** (-2))
    divq = calc.divergence(u=uq, v=vq, dx=dx1, dy=dy1)
    totalq = np.trapz(divq[:,:,7::-1,:,:], plevels, axis=-3) * 10 ** 5
    totaluq = np.trapz(uq[:,:,7::-1,:,:], plevels, axis=-3) / 100
    totalvq = np.trapz(vq[:,:,7::-1,:,:], plevels, axis=-3) / 100

    return totaluq, totalvq, totalq

def calc_omega_allayers(omegarr):
    plevels = [300, 400, 500, 600, 700, 850, 925, 1000]
    totalomega = np.trapz(omegarr[7::-1,:,:,:,:], plevels, axis=0)/cons.g
    return totalomega

def draw_seq(yarr, timeline, yarraxis1,yarraxis2, xtick1, ax, axtitle, ylabel):#yarraxis1,yarraxis2分别是事件维、时间维
    for i in range(yarr.shape[yarraxis1]):
        ax.plot(timeline, yarr[i],  color='grey', linewidth=0.8, alpha=0.3)
    ymax, ymin = np.nanmax(yarr, axis=yarraxis1), np.nanmin(yarr, axis=yarraxis1)
    ax.fill_between(timeline, ymax, ymin, alpha=0.3, color='pink')
    yarr_eventmean = np.nanmean(yarr, axis=yarraxis1)
    ax.plot(timeline, yarr_eventmean, color='k', linewidth=1, alpha=0.3)
    for ti1 in range(10):
        if xtick1 == 5:
            if ti1 != 9:
                meani = np.nanmean(yarr[:,ti1*5:(ti1+1)*5])
                ax.hlines(meani, timeline[ti1*5], timeline[ti1*5+4], color='tab:blue')
            elif ti1 == 9:
                meani = np.nanmean(yarr[:, ti1 * 5:])
                ax.hlines(meani, timeline[ti1 * 5], timeline[-1], color='tab:blue')
        elif xtick1 == 44:
            if ti1 < 8:
                meani = np.nanmean(yarr[:,ti1*5:(ti1+1)*5])
                ax.hlines(meani, timeline[ti1*5], timeline[ti1*5+4], color='tab:blue')
            elif ti1 == 8:
                meani = np.nanmean(yarr[:, ti1 * 5:ti1 * 5+4])
                ax.hlines(meani, timeline[ti1 * 5], timeline[ti1*5+3], color='tab:blue')
            elif ti1 == 9:
                meani = np.nanmean(yarr[:, ti1 * 5-1:])
                ax.hlines(meani, timeline[ti1 * 5-1], timeline[-1], color='tab:blue')
    # mean1 = np.nanmean(yarr[:, :xtick1])
    # ax.hlines(mean1, timeline[0], timeline[xtick1-1], color='tab:blue')
    # mean2 = np.nanmean(yarr[:, xtick1:])
    # ax.hlines(mean2, timeline[xtick1-1], timeline[-1], color='tab:blue')
    ax.set_title(axtitle, loc='left', fontsize=18)
    ax.set_xlabel('event process / d', fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.axvline(xtick1, ymin=0, ymax=1, color='k', alpha=0.8, linestyle='--', linewidth=0.5)
    if xtick1 == 5:
        ax.set_xticks([ti for ti in range(1,50,5)])
    elif xtick1 == 44:
        ax.set_xticks([1,5,10,15,20,25,30,35,40,44])
    ax.tick_params(labelsize=16)

    return ax

if __name__ == '__main__':
    # #eventnum = 12
    # #turn_d, turn_mn, turn_yr = [9,24,15,27,6,23,29,19,29,19,12,5],[10,11,11,6,8,9,10,9,6,8,6,6], [2007,1980,1994,1987,1968,2001,2014,1973,1961,2020,1971,1983]
    # eventnum = 10
    # turn_d, turn_mn, turn_yr = [16,16,19,26,22,1,27,25,28,2],[11,10,11,10,6,8,11,10,9,11], [2016,2002,1980,1977,1987,1968,1994,2014,1975,2011]
    # lon1, lat1 = [j for j in np.arange(60, 140.25, 0.25)], [i for i in np.arange(0, 60.25, 0.25)]
    # lon_omega, lat_omega = [j for j in np.arange(96, 110.25, 0.25)], [i for i in np.arange(25, 35.25, 0.25)]
    # lon_basin1, lat_basin1 = [j for j in np.arange(103, 109.25, 0.25)], [i for i in np.arange(28, 32.25, 0.25)]
    # lon_basinmideast1, lat_basinmideast1 = [j for j in np.arange(105, 110.25, 0.25)], [i for i in np.arange(29, 33.25, 0.25)]
    # pre_L, after_L = [], []#取气候态数据用
    # pre_date_l, after_date_l, date_l = [], [], []#取事件数据
    #
    #
    # for indi, (di,mni, yi) in enumerate(zip(turn_d,turn_mn, turn_yr)):
    #     pre_date_l1 = pd.date_range(end=dt.datetime(year=yi, month=mni, day=di), periods=44, freq='D')
    #     after_date_l1 = pd.date_range(start=dt.datetime(year=yi, month=mni, day=di)+pd.Timedelta(days=1), periods=5, freq='D')
    #     pre_L.append(pre_date_l1), after_L.append(after_date_l1)
    #     # pre_date_l.extend(pre_date_l1), after_date_l.extend(after_date_l1)
    #     date_l.extend(pre_date_l1), date_l.extend(after_date_l1)
    #
    # _,_, pre_uwind_arr1 = gather_eventdate_atomo_arr_dalyed_update917(date_l, eventnum,'/data1/data/ERA5-daily/pressure_levels/uwnd','era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
    # _,_, pre_vwind_arr1= gather_eventdate_atomo_arr_dalyed_update917(date_l,eventnum,'/data1/data/ERA5-daily/pressure_levels/vwnd','era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
    # _,_, pre_q_arr1 = gather_eventdate_atomo_arr_dalyed_update917(date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/shum','era5.shum.%04d%02d%02d.nc', 'q', 'q')
    # _,_, pre_omega_arr1 = gather_eventdate_atomo_arr_dalyed_update917(date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/omega', 'era5.omega.%04d%02d%02d.nc', 'w', 'w')
    # _,_, pre_totalq_mean_arr1 = calc_watervapor_changeaxis(pre_uwind_arr1[:,112:129,172:197,:,:], pre_vwind_arr1[:,112:129,172:197,:,:], pre_q_arr1[:,112:129,172:197,:,:], lon_basin1, lat_basin1)
    # #pre_uwind_arr1[:,116:133,180:201,:,:], pre_vwind_arr1[:,116:133,180:201,:,:], pre_q_arr1[:,116:133,180:201,:,:], lon_basinmideast1, lat_basinmideast1
    # #calc_watervapor_changeaxis(pre_uwind_arr1[:,112:129,172:197,:,:], pre_vwind_arr1[:,112:129,172:197,:,:], pre_q_arr1[:,112:129,172:197,:,:], lon_basin1, lat_basin1)
    # #calc_watervapor_changeaxis(pre_uwind_arr1[:,100:141,144:201,:,:], pre_vwind_arr1[:,100:141,144:201,:,:], pre_q_arr1[:,100:141,144:201,:,:], lon_omega,lat_omega)
    # pre_totalomega = calc_omega_allayers(pre_omega_arr1[:,112:129,172:197,:,:])
    #
    # # _,_, after_uwind_arr1 = gather_eventdate_atomo_arr_dalyed_update917(after_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/uwnd', 'era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
    # # _,_, after_vwind_arr1 = gather_eventdate_atomo_arr_dalyed_update917(after_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/vwnd', 'era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
    # # _,_, after_q_arr1 = gather_eventdate_atomo_arr_dalyed_update917(after_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/shum', 'era5.shum.%04d%02d%02d.nc', 'q', 'q')
    # # _,_, after_omega_arr1 = gather_eventdate_atomo_arr_dalyed_update917(after_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/omega', 'era5.omega.%04d%02d%02d.nc', 'w', 'w')
    # # _,_, after_totalq_mean_arr1 = calc_watervapor(after_uwind_arr1, after_vwind_arr1, after_q_arr1, lat_omega, lon_omega)
    # # after_totalomega = calc_omega_allayers(after_omega_arr1)
    #
    # #量化序列
    # region_mean_totalq = np.nanmean(pre_totalq_mean_arr1, axis=(-1,-2))
    # region_mean_omega = np.nanmean(pre_totalomega, axis=(0,1))
    #
    # fig32, ax32 = plt.subplots(1, 2, figsize=(16,6))
    # plt.subplots_adjust(wspace=0.25)
    # totalq1 = draw_seq(region_mean_totalq, [i for i in range(1, 50)], 0, 1, 44, ax32[0], '(a) water vapor divergence',
    #                    r'Water vapor divergence / kg $\cdot$ m$^{-2}$ $\cdot$ s$^{-1}$')
    # omega1 = draw_seq(region_mean_omega, [i for i in range(1,50)],0,1,44,  ax32[1], '(b) omega',
    #                   r'Omega/Pa $\cdot$ s$^{-1}$ $\cdot$ kg $\cdot$ m$^{-2}$')
    # fig32.savefig('/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/dtw_环流量化0925_盆地.jpg', dpi=300)



#环流距平
    # eventnum = 12
    # turn_d, turn_mn, turn_yr = [9,24,15,27,6,23,29,19,29,19,12,5],[10,11,11,6,8,9,10,9,6,8,6,6], [2007,1980,1994,1987,1968,2001,2014,1973,1961,2020,1971,1983]
    eventnum = 10
    turn_d, turn_mn, turn_yr = [16, 16, 19, 26, 22, 1, 27, 25, 28, 2], [11, 10, 11, 10, 6, 8, 11, 10, 9, 11], [2016,2002,1980,1977,1987,1968,1994,2014,1975,2011]
    # eventnum = 2
    # turn_d, turn_mn, turn_yr = [16,16], [11,10], [2016,2002]
    lon1, lat1 = [j for j in np.arange(60, 140.25, 0.25)], [i for i in np.arange(0, 60.25, 0.25)]
    lon_omega, lat_omega = [j for j in np.arange(96, 110.25, 0.25)], [i for i in np.arange(25, 35.25, 0.25)]
    lon_basin1, lat_basin1 = [j for j in np.arange(103, 109.25, 0.25)], [i for i in np.arange(28, 32.25, 0.25)]
    lon_basinmideast1, lat_basinmideast1 = [j for j in np.arange(105, 110.25, 0.25)], [i for i in np.arange(29, 33.25, 0.25)]
    event_L = []  # 取气候态数据用
    pre_date_l, after_date_l, date_l = [], [], []  # 取事件数据

    for indi, (di, mni, yi) in enumerate(zip(turn_d, turn_mn, turn_yr)):
        pre_date_l1 = pd.date_range(end=dt.datetime(year=yi, month=mni, day=di), periods=44, freq='D')
        after_date_l1 = pd.date_range(start=dt.datetime(year=yi, month=mni, day=di) + pd.Timedelta(days=1), periods=5, freq='D')
        event_datel = pre_date_l1.append(after_date_l1)
        event_L.append(event_datel)
        print(len(event_L))
        # pre_date_l.extend(pre_date_l1), after_date_l.extend(after_date_l1)
        date_l.extend(pre_date_l1), date_l.extend(after_date_l1)

    _, _, pre_uwind_arr1 = gather_eventdate_atomo_arr_dalyed_update917(date_l, eventnum, '/data1/data/ERA5-daily/pressure_levels/u/download_byday', 'era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
    _, _, pre_vwind_arr1 = gather_eventdate_atomo_arr_dalyed_update917(date_l, eventnum, '/data1/data/ERA5-daily/pressure_levels/v/download_byday', 'era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
    _, _, pre_q_arr1 = gather_eventdate_atomo_arr_dalyed_update917(date_l, eventnum, '/data1/data/ERA5-daily/pressure_levels/q/download_byday', 'era5.shum.%04d%02d%02d.nc', 'q', 'q')
    _, _, pre_omega_arr1 = gather_eventdate_atomo_arr_dalyed_update917(date_l, eventnum, '/data1/data/ERA5-daily/pressure_levels/w/download_byday', 'era5.omega.%04d%02d%02d.nc', 'w', 'w')
    _, _, pre_totalq_mean_arr1 = calc_watervapor_changeaxis(pre_uwind_arr1[:, 112:129, 172:197, :, :], pre_vwind_arr1[:, 112:129, 172:197, :, :], pre_q_arr1[:, 112:129, 172:197, :, :], lon_basin1,lat_basin1)
    # pre_uwind_arr1[:,116:133,180:201,:,:], pre_vwind_arr1[:,116:133,180:201,:,:], pre_q_arr1[:,116:133,180:201,:,:], lon_basinmideast1, lat_basinmideast1
    # calc_watervapor_changeaxis(pre_uwind_arr1[:,112:129,172:197,:,:], pre_vwind_arr1[:,112:129,172:197,:,:], pre_q_arr1[:,112:129,172:197,:,:], lon_basin1, lat_basin1)
    # calc_watervapor_changeaxis(pre_uwind_arr1[:,100:141,144:201,:,:], pre_vwind_arr1[:,100:141,144:201,:,:], pre_q_arr1[:,100:141,144:201,:,:], lon_omega,lat_omega)
    pre_totalomega = calc_omega_allayers(pre_omega_arr1[:, 112:129, 172:197, :, :])

    _,_, yr_uwind_arr1 = get_single_atomo_data_update_1217(eventnum, 49, *(0, [], event_L,1960,2020, '/data1/data/ERA5-daily/pressure_levels/u/download_byday', 'era5.uwnd.%04d%02d%02d.nc', 'u','u'))
    _,_, yr_vwind_arr1 = get_single_atomo_data_update_1217(eventnum, 49, *(0, [], event_L,1960,2020,  '/data1/data/ERA5-daily/pressure_levels/v/download_byday', 'era5.vwnd.%04d%02d%02d.nc', 'v', 'v'))
    _,_, yr_q_arr1 = get_single_atomo_data_update_1217(eventnum, 49, *(0, [], event_L,1960,2020, '/data1/data/ERA5-daily/pressure_levels/q/download_byday', 'era5.shum.%04d%02d%02d.nc', 'q', 'q'))
    _,_, yr_omega_arr1 = get_single_atomo_data_update_1217(eventnum, 49, *(0, [], event_L,1960,2020, '/data1/data/ERA5-daily/pressure_levels/w/download_byday', 'era5.omega.%04d%02d%02d.nc', 'w', 'w'))
    _,_, yr_totalq_mean_arr1 = calc_watervapor_changeaxis(yr_uwind_arr1[:, 112:129, 172:197, :, :], yr_vwind_arr1[:, 112:129, 172:197, :, :], yr_q_arr1[:, 112:129, 172:197, :, :], lon_basin1,lat_basin1)
    yr_totalomega = calc_omega_allayers(yr_omega_arr1[:, 112:129, 172:197, :, :])

    # 量化序列
    region_mean_totalq = np.nanmean(pre_totalq_mean_arr1, axis=(-1, -2))
    region_mean_omega = np.nanmean(pre_totalomega, axis=(0, 1))
    region_clim_totalq = np.nanmean(yr_totalq_mean_arr1, axis=(-1, -2))
    region_clim_omega = np.nanmean(yr_totalomega, axis=(0, 1))
    delta_totalq, delta_omega = region_mean_totalq - region_clim_totalq, region_mean_omega - region_clim_omega

    #补一个均值和候均值
    fig32, ax32 = plt.subplots(1, 2, figsize=(16, 6))
    plt.subplots_adjust(wspace=0.25)
    totalq1 = draw_seq(delta_totalq, [i for i in range(1, 50)], 0, 1, 44, ax32[0], '(a) water vapor divergence', r'Water vapor divergence / kg $\cdot$ m$^{-2}$ $\cdot$ s$^{-1}$')
    omega1 = draw_seq(delta_omega, [i for i in range(1, 50)], 0, 1, 44, ax32[1], '(b) omega', r'Omega/Pa $\cdot$ s$^{-1}$ $\cdot$ kg $\cdot$ m$^{-2}$')
    fig32.savefig('/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/dtw_环流距平量化1217_盆地.jpg',dpi=300)