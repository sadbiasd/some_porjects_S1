# -*- coding：utf-8 -*-
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.colors as mcolors
import cartopy.crs as ccr
import cartopy.feature as cf
import metpy.constants as cons
from scipy import stats
import xarray as xr
import metpy.calc as calc
import geopandas as gpd
import datetime as dt
import sys
sys.path.insert(0, '/data1/lywang/files_in_volumetric_soil_water/pythonProject4')
from typicalevent_drought_circular_ananlysis_fdessay import (gather_eventdate_atomo_arr_dalyed, draw_wind_hgt_field,draw_watervapor_field, form_plaeteu_mask)

#挑出覆盖面积比较广的事件进行环流分析，前44天，前30天，前20天，前10天，前5天，后一天，后3天，后5天+差值，位势高度、风场、水汽场/
# 典型年与气候态差值，典型年直接根据值来挑，站次比一半，顺带看有没有对应的年份
def seperate_date(l):
    l1 =set(l)
    return l1

def get_single_atomo_data_update_917(*args):
    ind1, lai, event_date_L, st_yr, end_yr,atomo_var_dir, a_tomo_file_name,a_tomo_var_name,a_tomo_var_name1 = args
    lat_range1, lat_range, lon_range = slice(0, 60), slice(60, 0), slice(60, 140)
    single_event_arr_ = np.zeros((17, 241, 321, len(event_date_L)))
    data_yr = {}
    date_records = sorted(set((yri, di.month, di.day) for yri in range(st_yr, end_yr+1) for datei in event_date_L for di in datei))
    for yri in range(st_yr, end_yr+1):
        file_l = [os.path.join(atomo_var_dir, str(yri), f'{a_tomo_file_name}' % (yri2, mni2, dayi2)) for (yri2, mni2, dayi2) in date_records if yri2 == yri]
        dsi = xr.open_mfdataset(file_l, combine='by_coords')
        if 'lat' in dsi.dims:
            dsi1 = dsi.sel(lat=lat_range1, lon=lon_range)
        elif 'latitude' in dsi.dims:
            dsi1 = dsi.sel(latitude=lat_range, longitude=lon_range)[:, ::-1, :]
        data_yr[yri] = dsi1
    for ind2, eventi in enumerate(event_date_L):
        event_peryr = []
        for yri in range(st_yr, end_yr+1):
            ds_peryr = data_yr[yri]
            event_tiem = [pd.Timestamp(yri, di.month, di.day) for di in eventi]
            sub_ds_inyr = ds_peryr.sel(time=event_tiem)
            event_peryr.append(sub_ds_inyr)
        event_clim = xr.concat(event_peryr, dim='time').mean(dim='time')
        single_event_arr_[:, :, :, ind2] = event_clim[a_tomo_var_name].values#np.mean(event_clim, axis=3)
    single_event_mean_arr_ = np.mean(single_event_arr_, axis=3)
    return single_event_mean_arr_, single_event_arr_

def gather_eventdate_atomo_arr_dalyed_update917(date_l,eventnum, atomo_var_dir, a_tomo_file_name, a_tomo_var_name, a_tomo_var_name1):
    arr1, arr2 = gather_eventdate_atomo_arr_dalyed(date_l,atomo_var_dir, a_tomo_file_name, a_tomo_var_name, a_tomo_var_name1)
    arr2_1 = arr2.reshape((arr2.shape[0], arr2.shape[1], arr2.shape[2], eventnum, int(len(date_l)/eventnum)))
    arr2_2 = np.nanmean(arr2_1, axis=4).reshape((arr2.shape[0], arr2.shape[1], arr2.shape[2], eventnum))
    return arr1, arr2_2

def paired_permutation(arr1, arr2, axis=(-1), B=50, rngnum=42, bothside=True):
    rng = np.random.default_rng(rngnum)
    assert arr1.shape == arr2.shape, "shape of arrays must be same!"
    n1, n2 = arr1.shape[axis], arr2.shape[axis]
    diff1 = arr1 - arr2
    delta1 = np.nanmean(diff1, axis=axis)
    counti = np.zeros_like(delta1, dtype=np.int64)

    for b in range(B):
        signs = rng.choice([-1,1], size=n1)
        shape = [1]*diff1.ndim
        shape[axis] = n1
        signs = signs.reshape(shape)

        delta_b = np.nanmean(diff1*signs, axis=axis)
        if bothside:
            counti += (np.abs(delta_b) >= np.abs(delta1))
        else:
            counti += (delta_b >= delta1)
    p_value = (counti+1) / (B+1)
    return delta1, p_value

def paired_permutation_vectorization(arr1, arr2, axis=(-1), B=50, rngnum=42, bothside=True):
    rng = np.random.default_rng(rngnum)
    assert arr1.shape == arr2.shape
    diff1 = arr1 - arr2

    # 把 axis 移到最后一维，方便处理
    diff_m = np.moveaxis(diff1, axis, -1)
    orig_shape = diff_m.shape
    n = orig_shape[-1]
    flat = diff_m.reshape(-1, n)  # (M, n)
    M = flat.shape[0]

    # 一次性生成所有符号: (B, n)
    signs = rng.integers(0, 2, size=(B, n)) * 2 - 1  # -1 / +1
    signs = signs.astype(flat.dtype, copy=False)

    # 用 nan-aware 计算
    mask = ~np.isnan(flat)  # (M, n)
    flat0 = np.where(mask, flat, 0.0)
    cnt = mask.sum(axis=-1, keepdims=True)  # (M,1)
    delta1 = flat0.sum(-1, keepdims=True) / cnt  # (M,1)

    num = flat0 @ signs.T  # # 批量： (M,n) @ (n,B) -> (M,B)
    delta_b = num / cnt  # (M,B)

    if bothside:
        counti = (np.abs(delta_b) >= np.abs(delta1)).sum(-1)
    else:
        counti = (delta_b >= delta1).sum(-1)
    p = (counti + 1) / (B + 1)

    delta1 = delta1.reshape(orig_shape[:-1])
    p = p.reshape(orig_shape[:-1])
    delta1 = np.moveaxis(delta1, -1, axis)
    p = np.moveaxis(p, -1, axis)
    return delta1, p


def ttest(arr1, arr2,axis=(-1)):
    t, p = stats.ttest_rel(arr1, arr2, axis=axis, nan_policy='omit')
    p = np.where(np.isnan(p), 1, p)
    return t, p

def ttest_vectorization(arr1, arr2, axis=-1, coarse_thresh=None):
    assert arr1.shape == arr2.shape

    # 1) 做差 + 移到最后一维 + 连续化
    diff = arr1 - arr2
    diff = np.moveaxis(diff, axis, -1)
    if not diff.flags['C_CONTIGUOUS']:
        diff = np.ascontiguousarray(diff)
    orig_shape = diff.shape
    n = orig_shape[-1]
    flat = diff.reshape(-1, n).astype(np.float64, copy=False)
    M = flat.shape[0]

    # 2) nan-aware：只创建一份填0数组
    valid = ~np.isnan(flat)
    x = np.where(valid, flat, 0.0)
    cnt = valid.sum(axis=-1, keepdims=True).astype(np.float64)

    # 3) 用 Σx 和 Σx² 算均值和方差（避免 dev 数组）
    s1 = x.sum(axis=-1, keepdims=True)              # Σx
    s2 = np.einsum('ij,ij->i', x, x)[:, None]       # Σx²（比 (x*x).sum 省内存）
    mean = s1 / cnt
    var = (s2 - s1 * s1 / cnt) / (cnt - 1)          # 样本方差
    var = np.maximum(var, 0.0)                       # 防止数值误差出负
    with np.errstate(divide='ignore', invalid='ignore'):
        se = np.sqrt(var / cnt)
        t = mean / se

    # 4) 双尾 p
    df = cnt - 1
    p = np.ones_like(t)

    if coarse_thresh is not None:
        cand = np.abs(t) > coarse_thresh
        cand &= (cnt >= 2)
        p[cand] = 2.0 * stats.t.sf(np.abs(t[cand]), df=df[cand])
    else:
        cand = (cnt >= 2).ravel()
        p_flat = np.ones(M)
        p_flat[cand] = 2.0 * stats.t.sf(np.abs(t[cand, 0]), df=df[cand, 0])
        p = p_flat[:, None]

    # 5) 还原形状
    delta = np.moveaxis(mean.reshape(orig_shape[:-1]), -1, axis)
    p = np.moveaxis(p.reshape(orig_shape[:-1]), -1, axis)
    return delta, p

def ttest_ind(arr1, arr2, axis=(-1)):
    t, p =stats.ttest_ind(arr1, arr2, axis=axis, equal_var=False, nan_policy='omit')
    delta = np.nanmean(arr1, axis=-1) - np.nanmean(arr2, axis=-1)
    return delta, p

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

def draw_significant(significant_arr, lat,lon, ax, style='..', mask_=0):
    if mask_ == 0:
        if style == '..':
            ax.contourf(lon, lat, significant_arr.astype(float), levels=[0.5, 1.5], colors='none', hatches=['....'],
                        zorder=3)
        elif style == '\\':
            ax.contourf(lon, lat, significant_arr.astype(float), levels=[0.5, 1.5], colors='none', hatches=['\\\\'],
                        zorder=3)
        elif style == '//':
            ax.contourf(lon, lat, significant_arr.astype(float), levels=[0.5, 1.5], colors='none', hatches=['////'],
                        zorder=3)
        elif style == 'line':
            ax.contour(lon, lat, significant_arr.astype(float), levels=[0.5], colors='tab:green', linewidths=0.8,
                       zorder=3)
    elif mask_ == 1:
        lon_lat_850_mask = form_plaeteu_mask()
        mask_for_850_ = ~ lon_lat_850_mask
        significant_arr_copied = np.ma.masked_where(mask_for_850_, significant_arr)
        # valid_mask = ~np.isnan(significant_arr_copied)
        if style == '..':
            ax.contourf(lon, lat, significant_arr_copied.astype(float), levels=[0.5, 1.5], colors='none',
                        hatches=['....'], zorder=3)
        elif style == '\\':
            ax.contourf(lon, lat, significant_arr_copied.astype(float), levels=[0.5, 1.5], colors='none',
                        hatches=['\\\\'], zorder=3)
        elif style == '//':
            ax.contourf(lon, lat, significant_arr_copied.astype(float), levels=[0.5, 1.5], colors='none',
                        hatches=['////'], zorder=3)
        elif style == 'line':
            ax.contour(lon, lat, significant_arr_copied.astype(float), levels=[0.5], colors='tab:green', linewidths=0.8, zorder=3)
    return ax

def significant_func(arr1, arr2, lat, lon, ax, stylei, test_method='ttest', mask_=0):
    if test_method == 'ttest':
        _,pval = ttest(arr1, arr2)
    elif test_method == 'ttest_ind':
        _,pval = ttest_ind(arr1, arr2)
    elif test_method == 'permutation':
        _, pval = paired_permutation(arr1, arr2)
    elif test_method == 'permutation_vec':
        _, pval = paired_permutation_vectorization(arr1, arr2)
    elif test_method == 'ttest_vec':
        _, pval = ttest_vectorization(arr1, arr2)
    signifi_arr, p_thre = FDR(pval)
    if mask_ == 0:
        ax = draw_significant(signifi_arr, lat, lon, ax, style=stylei)
    elif mask_ == 1:
        ax = draw_significant(signifi_arr, lat, lon, ax, style=stylei, mask_=mask_)
    return ax

def draw_omega(omega_arr, ax, fig, omega_level, axtitle):
    lon1, lat1 = [j for j in np.arange(96, 110.25, 0.25)], [i for i in np.arange(25, 35.25, 0.25)]

    ax.set_xticks(np.arange(96, 111, 4))
    ax.set_xticklabels(['96°E', '100°E', '104°E', '108°E'], fontsize=18)
    ax.set_yticks(np.arange(25, 36, 2))
    ax.set_yticklabels(['25°N', '27°N', '29°N', '31°N', '33°N', '35°N'], fontsize=18)
    ax.add_feature(cf.BORDERS, edgecolor='grey', linewidth=1)
    ax.add_feature(cf.COASTLINE, edgecolor='grey', linewidth=1)
    ytz_shp = gpd.read_file('/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/sc_shp/Export_Output.shp')
    ytz_shp.plot(ax=ax, edgecolor='tab:red', facecolor='none', zorder=2, linewidth=1)

    ci = ax.contourf(lon1, lat1, omega_arr, levels=omega_level, zorder=1, cmap='coolwarm', extend='both')
    c2 = ax.contour(lon1, lat1, omega_arr, levels=omega_level, zorder=2,colors='k', linewidths=1.5, linestyles='--', alpha=0.8)
    ax.clabel(c2, inline=True, fontsize=12)

    ax.set_title(axtitle, loc='left', fontsize=18)
    cbi = fig.colorbar(ci, ax=ax, orientation='vertical', extend='both', pad=0.02, fraction=0.025, shrink=0.8)
    cbi.set_ticklabels([f'{ticki:.1f}' for ticki in omega_level], fontsize=16)

    return ax

def calc_watervapor(uwind_arri, vwind_arri, q_arri):
    lon1, lat1 = [j for j in np.arange(60, 140.25, 0.25)], [i for i in np.arange(0, 60.25, 0.25)]
    lon1_meah, lat1_mesh = np.meshgrid(lon1, lat1)
    plevels = [300, 400, 500, 600, 700, 850, 925, 1000]
    dx, dy = calc.lat_lon_grid_deltas(lon1_meah, lat1_mesh)

    divq, uq, vq = np.zeros((8, 241, 321)), np.zeros((8, 241, 321)), np.zeros((8, 241, 321))
    for pi in range(0, 8):
        ui, vi, qi = uwind_arri[pi, :, :], vwind_arri[pi, :, :], q_arri[pi, :, :]
        uqi, vqi = ui * qi / (cons.g * 10 ** (-2)), vi * qi / (cons.g * 10 ** (-2))
        uq[pi, :, :], vq[pi, :, :] = uqi, vqi
        divq[pi, :, :] = calc.divergence(u=uqi, v=vqi, dx=dx, dy=dy)
    totalq = np.trapz(divq[::-1], plevels, axis=0) * 10 ** 5
    totaluq = np.trapz(uq[::-1], plevels, axis=0) / 100
    totalvq = np.trapz(vq[::-1], plevels, axis=0) / 100

    return totaluq, totalvq, totalq

def perevent_watervapor(uarr, varr, qarr, eventnum):
    event_uq, event_vq, event_totalq = np.zeros((241,321,eventnum)), np.zeros((241,321,eventnum)), np.zeros((241,321,eventnum))
    for i in range(eventnum):
        event_uq[:,:,i], event_vq[:,:,i], event_totalq[:,:,i] = calc_watervapor(uarr[:,:,:,i],varr[:,:,:,i], qarr[:,:,:,i])
    return event_uq, event_vq, event_totalq

if __name__ == '__main__':
    eventnum = 10
    turn_d, turn_mn, turn_yr = [16,16,19,26,22,1,27,25,28,2],[11,10,11,10,6,8,11,10,9,11], [2016,2002,1980,1977,1987,1968,1994,2014,1975,2011]
    lon1, lat1 = [j for j in np.arange(60, 140.25, 0.25)], [i for i in np.arange(0, 60.25, 0.25)]
    lon_omega, lat_omega = [j for j in np.arange(96, 110.25, 0.25)], [i for i in np.arange(25, 35.25, 0.25)]
    pre_L, after_L = [], []#取气候态数据用
    pre_date_l, after_date_l = [], []#取事件数据
    # pre_date_l = [pd.date_range(end=dt.datetime(year=1988, month=6, day=20),periods=19, freq='D')]
    # after_date_l = [pd.date_range(end=dt.datetime(year=1988, month=6, day=20),periods=5, freq='D')]

    # pre_yr_uwind, pre_yr_vwind, pre_yr_hgt, pre_yr_totalq, pre_yr_totaluq, pre_yr_totalvq, pre_yr_omega, pre_yr_vv = np.zeros((len(turn_yr),241,321)),np.zeros((len(turn_yr),241,321)),\
    # np.zeros((len(turn_yr), 241, 321)),np.zeros((len(turn_yr),241,321)),np.zeros((len(turn_yr),241,321)),np.zeros((len(turn_yr),241,321)), np.zeros((len(turn_yr),241,321)), np.zeros((len(turn_yr),241,321))
    # after_yr_uwind, after_yr_vwind, after_yr_hgt, after_yr_totalq, after_yr_totaluq, after_yr_totalvq, after_yr_omega, after_yr_vv = np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), \
    # np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)),np.zeros((len(turn_yr), 241, 321)),np.zeros((len(turn_yr),241,321))
    # after_pre_uwind, after_pre_vwind, after_pre_hgt, after_pre_q, after_pre_totaluq, after_pre_totalvq, after_pre_omega, after_pre_vv = np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), \
    # np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)),np.zeros((len(turn_yr), 241, 321)),np.zeros((len(turn_yr),241,321))

    for indi, (di,mni,yi) in enumerate(zip(turn_d,turn_mn, turn_yr)):
        pre_date_l1 = pd.date_range(end=dt.datetime(year=yi, month=mni, day=di), periods=44, freq='D')
        after_date_l1 = pd.date_range(start=dt.datetime(year=yi, month=mni, day=di)+pd.Timedelta(days=1), periods=5, freq='D')
        pre_L.append(pre_date_l1), after_L.append(after_date_l1)
        pre_date_l.extend(pre_date_l1), after_date_l.extend(after_date_l1)


    pre_uwind_mean_arr1, pre_uwind_arr1 = gather_eventdate_atomo_arr_dalyed_update917(pre_date_l, eventnum,'/data1/data/ERA5-daily/pressure_levels/uwnd','era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
    pre_vwind_mean_arr1, pre_vwind_arr1= gather_eventdate_atomo_arr_dalyed_update917(pre_date_l,eventnum,'/data1/data/ERA5-daily/pressure_levels/vwnd','era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
    pre_hgt_mean_arr1,pre_hgt_arr1 = gather_eventdate_atomo_arr_dalyed_update917(pre_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/hgt','era5.hgt.%04d%02d%02d.nc', 'z', 'z')
    pre_q_mean_arr1, pre_q_arr1 = gather_eventdate_atomo_arr_dalyed_update917(pre_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/shum','era5.shum.%04d%02d%02d.nc', 'q', 'q')
    pre_omega_mean_arr1, pre_omega_arr1 = gather_eventdate_atomo_arr_dalyed_update917(pre_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/omega', 'era5.omega.%04d%02d%02d.nc', 'w', 'w')
    #pre_tem_mean_arr1 = gather_eventdate_atomo_arr_dalyed(pre_date_l, '/data1/data/ERA5-daily/pressure_levels/temp', 'era5.temp.%04d%02d%02d.nc', 't', 't')
    pre_totaluq_mean_arr1, pre_totalvq_mean_arr1, pre_totalq_mean_arr1  = calc_watervapor(pre_uwind_mean_arr1, pre_vwind_mean_arr1, pre_q_mean_arr1)
    #pre_totaluq_mean_arr1, pre_totalvq_mean_arr1, pre_totalq_mean_arr1 = delayed_wp_pre_[0], delayed_wp_pre_[1], delayed_wp_pre_[2]
    #pre_vertical_velocity_mean_arr1 = change_omega_units_single(pre_omega_mean_arr1, pre_tem_mean_arr1)

    after_uwind_mean_arr1, after_uwind_arr1 = gather_eventdate_atomo_arr_dalyed_update917(after_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/uwnd', 'era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
    after_vwind_mean_arr1, after_vwind_arr1 = gather_eventdate_atomo_arr_dalyed_update917(after_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/vwnd', 'era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
    after_hgt_mean_arr1, after_hgt_arr1 = gather_eventdate_atomo_arr_dalyed_update917(after_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/hgt', 'era5.hgt.%04d%02d%02d.nc', 'z', 'z')
    after_q_mean_arr1, after_q_arr1 = gather_eventdate_atomo_arr_dalyed_update917(after_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/shum', 'era5.shum.%04d%02d%02d.nc', 'q', 'q')
    after_omega_mean_arr1, after_omega_arr1 = gather_eventdate_atomo_arr_dalyed_update917(after_date_l,eventnum, '/data1/data/ERA5-daily/pressure_levels/omega', 'era5.omega.%04d%02d%02d.nc', 'w', 'w')
    #after_tem_mean_arr1 = gather_eventdate_atomo_arr_dalyed(after_date_l, '/data1/data/ERA5-daily/pressure_levels/temp', 'era5.temp.%04d%02d%02d.nc', 't', 't')
    after_totaluq_mean_arr1, after_totalvq_mean_arr1, after_totalq_mean_arr1 = calc_watervapor(after_uwind_mean_arr1, after_vwind_mean_arr1, after_q_mean_arr1)
    #after_totaluq_mean_arr1, after_totalvq_mean_arr1, after_totalq_mean_arr1 = delayed_wp_after_[0], delayed_wp_after_[1], delayed_wp_after_[2]
    #after_vertical_velocity_mean_arr1 = change_omega_units_single(after_omega_mean_arr1, after_tem_mean_arr1)

    pre_uwind_date_yr_mean, pre_uwind_date_yr = get_single_atomo_data_update_917(*(0, [], pre_L,1960,2020, '/data1/data/ERA5-daily/pressure_levels/uwnd', 'era5.uwnd.%04d%02d%02d.nc', 'u','u'))
    pre_vwind_date_yr_mean, pre_vwind_date_yr = get_single_atomo_data_update_917(*(0, [], pre_L, 1960,2020,'/data1/data/ERA5-daily/pressure_levels/vwnd', 'era5.vwnd.%04d%02d%02d.nc', 'v','v'))
    pre_hgt_date_yr_mean, pre_hgt_date_yr = get_single_atomo_data_update_917(*(0, [],pre_L,1960,2020, '/data1/data/ERA5-daily/pressure_levels/hgt', 'era5.hgt.%04d%02d%02d.nc', 'z', 'z'))
    pre_q_date_yr_mean, pre_q_date_yr = get_single_atomo_data_update_917(*(0, [], pre_L, 1960,2020,'/data1/data/ERA5-daily/pressure_levels/shum', 'era5.shum.%04d%02d%02d.nc', 'q', 'q'))
    pre_omega_date_yr_mean, pre_omega_date_yr = get_single_atomo_data_update_917(*(0, [], pre_L, 1960,2020, '/data1/data/ERA5-daily/pressure_levels/omega', 'era5.omega.%04d%02d%02d.nc', 'w', 'w'))
    #_,pre_tem_date_yr_mean = get_single_atomo_data_update(*(0, [], pre_date_l, 1960,2020, '/data1/data/ERA5-daily/pressure_levels/temp', 'era5.temp.%04d%02d%02d.nc', 't', 't'))

    totaluq_mean_yr_pre, totalvq_mean_yr_pre, totalq_mean_yr_pre = calc_watervapor(pre_uwind_date_yr_mean, pre_vwind_date_yr_mean, pre_q_date_yr_mean)
    #totaluq_mean_yr_pre, totalvq_mean_yr_pre, totalq_mean_yr_pre = delayed_wp_yr_pre[0], delayed_wp_yr_pre[1], delayed_wp_yr_pre[2]
    #vertical_velocity_mean_yr_pre = change_omega_units_single(pre_omega_date_yr_mean, pre_tem_date_yr_mean)

    after_uwind_date_yr_mean, after_uwind_date_yr = get_single_atomo_data_update_917(*(0, [], after_L, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/uwnd', 'era5.uwnd.%04d%02d%02d.nc', 'u', 'u'))
    after_vwind_date_yr_mean, after_vwind_date_yr = get_single_atomo_data_update_917(*(0, [], after_L, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/vwnd', 'era5.vwnd.%04d%02d%02d.nc', 'v', 'v'))
    after_hgt_date_yr_mean, after_hgt_date_yr = get_single_atomo_data_update_917(*(0, [], after_L, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/hgt', 'era5.hgt.%04d%02d%02d.nc', 'z', 'z'))
    after_q_date_yr_mean, after_q_date_yr = get_single_atomo_data_update_917(*(0, [], after_L, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/shum', 'era5.shum.%04d%02d%02d.nc', 'q', 'q'))
    after_omega_date_yr_mean, after_omega_date_yr = get_single_atomo_data_update_917(*(0, [], after_L, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/omega', 'era5.omega.%04d%02d%02d.nc','w', 'w'))
    #_, after_tem_date_yr_mean = get_single_atomo_data_update(*(0, [], after_date_l, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/temp', 'era5.temp.%04d%02d%02d.nc', 't','t'))

    totaluq_mean_yr_after, totalvq_mean_yr_after, totalq_mean_yr_after = calc_watervapor(after_uwind_date_yr_mean, after_vwind_date_yr_mean,after_q_date_yr_mean)
    # totaluq_mean_yr_after, totalvq_mean_yr_after, totalq_mean_yr_after = delayed_wp_yr_after[0], delayed_wp_yr_after[1], delayed_wp_yr_after[2]
    #vertical_velocity_mean_yr_after = change_omega_units_single(after_omega_date_yr_mean, after_tem_date_yr_mean)

    pre_uwind_anomly, pre_vwind_anomly, pre_hgt_anomly, pre_totalq_anomly, pre_uq_anomly, pre_vq_anomly, pre_omega_anomly = pre_uwind_mean_arr1 - pre_uwind_date_yr_mean,\
    pre_vwind_mean_arr1 - pre_vwind_date_yr_mean, pre_hgt_mean_arr1 - pre_hgt_date_yr_mean, pre_totalq_mean_arr1 - totalq_mean_yr_pre, pre_totaluq_mean_arr1 - totaluq_mean_yr_pre\
        , pre_totalvq_mean_arr1 - totalvq_mean_yr_pre, pre_omega_mean_arr1 - pre_omega_date_yr_mean

    after_uwind_anomly, after_vwind_anomly, after_hgt_anomly, after_totalq_anomly, after_uq_anomly, after_vq_anomly, after_omega_anomly = (after_uwind_mean_arr1 - after_uwind_date_yr_mean, after_vwind_mean_arr1 - after_vwind_date_yr_mean, after_hgt_mean_arr1 - after_hgt_date_yr_mean, after_totalq_mean_arr1 - totalq_mean_yr_after,
        after_totaluq_mean_arr1 - totaluq_mean_yr_after, after_totalvq_mean_arr1 - totalvq_mean_yr_after, after_omega_mean_arr1 - after_omega_date_yr_mean)

    after_pre_uwind, after_pre_vwind, after_pre_hgt, after_pre_totalq, after_pre_uq, after_pre_vq, after_pre_omega = ( after_uwind_mean_arr1 - pre_vwind_mean_arr1, \
        after_vwind_mean_arr1 - pre_vwind_mean_arr1, after_hgt_mean_arr1 - pre_hgt_mean_arr1, after_totalq_mean_arr1 - pre_totalq_mean_arr1,
        after_totaluq_mean_arr1 - pre_totaluq_mean_arr1, after_totalvq_mean_arr1 - pre_totalvq_mean_arr1,after_omega_mean_arr1 - pre_omega_mean_arr1)


    # pre_yr_uwind[indi,:,:], after_yr_uwind[indi,:,:], after_pre_uwind[indi,:,:] = pre_uwind_anomly, after_uwind_anomly, after_pre_uwind
    # pre_yr_vwind[indi, :, :], after_yr_vwind[indi, :, :], after_pre_vwind[ indi, :, :] = pre_vwind_anomly, after_vwind_anomly, after_pre_vwind
    # pre_yr_hgt[indi, :, :], after_yr_hgt[indi, :, :], after_pre_hgt[ indi, :, :] = pre_hgt_anomly, after_hgt_anomly, after_pre_hgt
    # pre_yr_totalq[indi, :, :], after_yr_totalq[indi, :, :], after_pre_q[ indi, :, :] = pre_totalq_anomly, after_totalq_anomly, after_pre_totalq
    # pre_yr_totaluq[indi, :, :], after_yr_totaluq[indi, :, :], after_pre_totaluq[ indi, :, :] = pre_uq_anomly, after_uq_anomly, after_pre_uq
    # pre_yr_totalvq[indi, :, :], after_yr_totalvq[indi, :, :], after_pre_totalvq[ indi, :, :] = pre_vq_anomly, after_vq_anomly, after_pre_vq
    # pre_yr_omega[indi,:,:], after_yr_omega[indi, :, :], after_pre_omega[ indi, :, :] = pre_omega_anomly, after_omega_anomly, after_pre_omega
    #pre_yr_vv[indi, :, :], after_yr_vv[indi, :, :], after_pre_vv[indi, :, :] = pre_vv_anomly, after_vv_anomly, after_pre_vv

    fig31, ax31 = plt.subplots(3, 3, figsize=(24, 24), subplot_kw={'projection': ccr.PlateCarree()})  # plt.figure(figsize=(24,24))#
    # ax31 = {}
    # for i in range(3):
    #     for j in range(3):
    #         idx = 3*i+j
    #         if j <= 1:
    #             axi = fig31.add_subplot(i,j,idx,projection=ccr.PlateCarree())
    #         elif j == 2:
    #             axi = fig31.add_subplot(i, j, idx)
    #         ax31[idx] = axi

    hgt_color_list = ['#069af3', '#04d9ff', '#6dedfd', '#c6fcff', '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00']  # ,'#ffffff'
    hgt_color_cmap = mcolors.LinearSegmentedColormap.from_list('cmap_hgt850', hgt_color_list)
    hgt_850_preyr = draw_wind_hgt_field(pre_uwind_anomly[2, :, :], pre_vwind_anomly[2, :, :], (pre_hgt_anomly / (10 * cons.g))[2, :, :], fig31, ax31[0,0],
                                          np.arange(-5, 6, 1), hgt_color_cmap, 100, 5, '(a)uv850&hgt850', [0.48, 0.58, 0.02, 0.27],'/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/sc_shp/Export_Output.shp', mask_=1)
    hgt_850_afteryr = draw_wind_hgt_field(after_uwind_anomly[2, :, :], after_vwind_anomly[2, :, :], (after_hgt_anomly/ (10 * cons.g))[2, :, :], fig31, ax31[1,0],
                                        np.arange(-5, 6, 1), hgt_color_cmap, 100, 5, '(d)uv850&hgt850', [0.48, 0.58, 0.02, 0.27],'/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/sc_shp/Export_Output.shp', mask_=1)
    hgt_850_afterpre = draw_wind_hgt_field(after_pre_uwind[2, :, :], after_pre_vwind[2, :, :], (after_pre_hgt / (10 * cons.g))[2, :, :], fig31, ax31[2,0],
                                        np.arange(-5, 6, 1), hgt_color_cmap, 100, 5, '(g)uv850&hgt850', [0.48, 0.58, 0.02, 0.27],'/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/sc_shp/Export_Output.shp', mask_=1)

    wp_preyr = draw_watervapor_field(pre_uq_anomly, pre_vq_anomly, pre_totalq_anomly, fig31, ax31[0,1], np.arange(-8, 9, 2), 50, 5, '(b)water vapor divergence','/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/sc_shp/Export_Output.shp')
    wp_afteryr = draw_watervapor_field(after_uq_anomly, after_vq_anomly, after_totalq_anomly, fig31, ax31[1,1], np.arange(-8, 9, 2), 50, 5, '(e)water vapor divergence','/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/sc_shp/Export_Output.shp')
    wp_afterpre = draw_watervapor_field(after_pre_uq, after_pre_vq, after_pre_totalq, fig31, ax31[2,1], np.arange(-8, 9, 2), 50, 5, '(h)water vapor divergence','/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/sc_shp/Export_Output.shp')
    
    print(np.nanmin(pre_omega_anomly[5,100:141,144:201]), np.nanmax(pre_omega_anomly[5,100:141,144:201]))
    omega_preyr = draw_omega(pre_omega_anomly[5,100:141,144:201].reshape(41,57), ax31[0,2], fig31, np.arange(-1, 1.1, 0.2),'(c)500hPa omega')
    omega_afteryr = draw_omega(after_omega_anomly[5,100:141,144:201].reshape(41,57), ax31[1, 2], fig31, np.arange(-1, 1.1, 0.2),'(f)500hPa omega')
    omega_afterpre = draw_omega(after_pre_omega[5,100:141,144:201].reshape(41,57), ax31[2, 2], fig31, np.arange(-1, 1.1, 0.2),'(i)500hPa omega')

    #显著性
    def windfield_significant(uarr1, uarr2, varr1, varr2, hgtarr1, hgtarr2, ax):
        u_sig = significant_func(uarr1, uarr2, lat1, lon1, ax, '\\', mask_=1)
        u_sig_circle = significant_func(uarr1, uarr2, lat1, lon1, ax, 'line', mask_=1)
        v_sig = significant_func(varr1, varr2, lat1, lon1, ax, '//', mask_=1)
        v_sig_circle = significant_func(varr1, varr2, lat1, lon1, ax, 'line', mask_=1)
        hgt_sig = significant_func(hgtarr1, hgtarr2, lat1, lon1, ax, '..', mask_=1)

    def watervapor_significant(uarr1, uarr2, varr1, varr2, qarr1, qarr2, ax):
        event_uq, event_vq, event_totalq = perevent_watervapor(uarr1, varr1, qarr1, eventnum)
        event_clim_uq, event_clim_vq, event_clim_totalq = perevent_watervapor(uarr2, varr2, qarr2, eventnum)
        uq_sig = significant_func(event_uq, event_clim_uq, lat1, lon1, ax, '\\')
        uq_sig_circle = significant_func(event_uq, event_clim_uq, lat1, lon1, ax, 'line')
        vq_sig = significant_func(event_vq, event_clim_vq, lat1, lon1, ax, '//')
        vq_sig_circle = significant_func(event_vq, event_clim_vq, lat1, lon1, ax, 'line')
        totalq_sig = significant_func(event_totalq, event_clim_totalq, lat1, lon1, ax, '..')

    def omega_significant(omega_arr1, omega_arr2, ax):
        omega_sig = significant_func(omega_arr1, omega_arr2, lat_omega, lon_omega, ax, '..')


    windfield_significant(pre_uwind_arr1[2,:,:], pre_uwind_date_yr[2,:,:], pre_vwind_arr1[2,:,:], pre_vwind_date_yr[2,:,:], pre_hgt_arr1[2,:,:]/ (10 * cons.g), pre_hgt_date_yr[2,:,:]/ (10 * cons.g), ax31[0,0])
    windfield_significant(after_uwind_arr1[2,:,:], after_uwind_date_yr[2,:,:], after_vwind_arr1[2,:,:], after_vwind_date_yr[2,:,:], after_hgt_arr1[2,:,:]/ (10 * cons.g), after_hgt_date_yr[2,:,:]/ (10 * cons.g), ax31[1,0])
    windfield_significant(after_uwind_arr1[2,:,:], pre_uwind_arr1[2,:,:], after_vwind_arr1[2,:,:], pre_vwind_arr1[2,:,:], after_hgt_arr1[2,:,:]/ (10 * cons.g), pre_hgt_arr1[2,:,:]/ (10 * cons.g), ax31[2, 0])

    watervapor_significant(pre_uwind_arr1, pre_uwind_date_yr, pre_vwind_arr1, pre_vwind_date_yr, pre_q_arr1, pre_q_date_yr, ax31[0, 1])
    watervapor_significant(after_uwind_arr1, after_uwind_date_yr, after_vwind_arr1, after_vwind_date_yr, after_q_arr1, after_q_date_yr, ax31[1, 1])
    watervapor_significant(after_uwind_arr1, pre_uwind_arr1, after_vwind_arr1, pre_vwind_arr1, after_q_arr1, pre_q_arr1, ax31[2, 1])

    omega_significant(pre_omega_arr1[5,100:141,144:201], pre_omega_date_yr[5,100:141,144:201], ax31[0, 2])
    omega_significant(after_omega_arr1[5,100:141,144:201], after_omega_date_yr[5,100:141,144:201], ax31[1, 2])
    omega_significant(after_omega_arr1[5,100:141,144:201], pre_omega_arr1[5,100:141,144:201], ax31[2, 2])

    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig31.savefig('/data1/lywang/files_in_volumetric_soil_water/pythonProject5/drought_flood/dtw_环流0925.jpg', dpi=300)
