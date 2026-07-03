# -*- coding：utf-8 -*-
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.colors as mcolors
import cartopy.crs as ccr
import metpy.constants as cons
import datetime as dt
import sys
sys.path.insert(0, 'D://yilw//pythonProject4')
#sys.path.append('D:/yilw/pythonProject4')
from typicalevent_drought_circular_ananlysis_fdessay import (gather_eventdate_atomo_arr_dalyed, calc_watervapor1,draw_wind_hgt_field,
                                                             draw_watervapor_field,get_single_atomo_data_update)

#挑出覆盖面积比较广的事件进行环流分析，前44天，前30天，前20天，前10天，前5天，后一天，后3天，后5天+差值，位势高度、风场、水汽场/
# 典型年与气候态差值，典型年直接根据值来挑，站次比一半，顺带看有没有对应的年份
def seperate_date(l):
    l1 =set(l)
    return l1

if __name__ == '__main__':
    turn_d, turn_yr = [20], [1988]
    # pre_date_l = [pd.date_range(end=dt.datetime(year=1988, month=6, day=20),periods=19, freq='D')]
    # after_date_l = [pd.date_range(end=dt.datetime(year=1988, month=6, day=20),periods=5, freq='D')]

    pre_yr_uwind, pre_yr_vwind, pre_yr_hgt, pre_yr_totalq, pre_yr_totaluq, pre_yr_totalvq = np.zeros((len(turn_yr),241,321)),np.zeros((len(turn_yr),241,321)),\
    np.zeros((len(turn_yr), 241, 321)),np.zeros((len(turn_yr),241,321)),np.zeros((len(turn_yr),241,321)),np.zeros((len(turn_yr),241,321))
    after_yr_uwind, after_yr_vwind, after_yr_hgt, after_yr_totalq, after_yr_totaluq, after_yr_totalvq = np.zeros(
        (len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), \
        np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), np.zeros(
        (len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321))
    after_pre_uwind, after_pre_vwind, after_pre_hgt, after_pre_q, after_pre_totaluq, after_pre_totalvq = np.zeros(
        (len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), \
        np.zeros((len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321)), np.zeros(
        (len(turn_yr), 241, 321)), np.zeros((len(turn_yr), 241, 321))

    for indi, (di,yi) in enumerate((turn_d, turn_yr)):
        pre_date_l = [pd.date_range(end=dt.datetime(year=yi, month=6, day=di), periods=19, freq='D')]
        after_date_l = [pd.date_range(end=dt.datetime(year=yi, month=6, day=di), periods=5, freq='D')]
        pre_uwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(pre_date_l,'/data1/data/ERA5-daily/pressure_levels/uwnd','era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
        pre_vwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(pre_date_l,'/data1/data/ERA5-daily/pressure_levels/vwnd','era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
        pre_hgt_mean_arr1 = gather_eventdate_atomo_arr_dalyed(pre_date_l, '/data1/data/ERA5-daily/pressure_levels/hgt','era5.hgt.%04d%02d%02d.nc', 'z', 'z')
        pre_q_mean_arr1 = gather_eventdate_atomo_arr_dalyed(pre_date_l, '/data1/data/ERA5-daily/pressure_levels/shum','era5.shum.%04d%02d%02d.nc', 'q', 'q')
        delayed_wp_pre_ = calc_watervapor1(pre_uwind_mean_arr1, pre_vwind_mean_arr1, pre_q_mean_arr1).compute()
        pre_totaluq_mean_arr1, pre_totalvq_mean_arr1, pre_totalq_mean_arr1 = delayed_wp_pre_[0], delayed_wp_pre_[1], delayed_wp_pre_[2]

        after_uwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(after_date_l, '/data1/data/ERA5-daily/pressure_levels/uwnd',
                                                                'era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
        after_vwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(after_date_l, '/data1/data/ERA5-daily/pressure_levels/vwnd',
                                                                'era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
        after_hgt_mean_arr1 = gather_eventdate_atomo_arr_dalyed(after_date_l, '/data1/data/ERA5-daily/pressure_levels/hgt',
                                                              'era5.hgt.%04d%02d%02d.nc', 'z', 'z')
        after_q_mean_arr1 = gather_eventdate_atomo_arr_dalyed(after_date_l, '/data1/data/ERA5-daily/pressure_levels/shum',
                                                            'era5.shum.%04d%02d%02d.nc', 'q', 'q')
        delayed_wp_after_ = calc_watervapor1(after_uwind_mean_arr1, after_vwind_mean_arr1, after_q_mean_arr1).compute()
        after_totaluq_mean_arr1, after_totalvq_mean_arr1, after_totalq_mean_arr1 = delayed_wp_after_[0], delayed_wp_after_[1], delayed_wp_after_[2]


        _,pre_uwind_date_yr_mean = get_single_atomo_data_update(*(0, [], pre_date_l,1960,2020, '/data1/data/ERA5-daily/pressure_levels/uwnd', 'era5.uwnd.%04d%02d%02d.nc', 'u','u'))
        _,pre_vwind_date_yr_mean = get_single_atomo_data_update(*(0, [], pre_date_l, 1960,2020,'/data1/data/ERA5-daily/pressure_levels/vwnd', 'era5.vwnd.%04d%02d%02d.nc', 'v','v'))
        _,pre_hgt_date_yr_mean = get_single_atomo_data_update(*(0, [],pre_date_l,1960,2020, '/data1/data/ERA5-daily/pressure_levels/hgt', 'era5.hgt.%04d%02d%02d.nc', 'z', 'z'))
        _,pre_q_date_yr_mean = get_single_atomo_data_update(*(0, [], pre_date_l, 1960,2020,'/data1/data/ERA5-daily/pressure_levels/shum', 'era5.shum.%04d%02d%02d.nc', 'q', 'q'))
        delayed_wp_yr_pre = calc_watervapor1(pre_uwind_date_yr_mean, pre_vwind_date_yr_mean, pre_q_date_yr_mean).compute()
        totaluq_mean_yr_pre, totalvq_mean_yr_pre, totalq_mean_yr_pre = delayed_wp_yr_pre[0], delayed_wp_yr_pre[1], delayed_wp_yr_pre[2]



        _, after_uwind_date_yr_mean = get_single_atomo_data_update(
            *(0, [], after_date_l, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/uwnd', 'era5.uwnd.%04d%02d%02d.nc',
              'u', 'u'))
        _, after_vwind_date_yr_mean = get_single_atomo_data_update(
            *(0, [], after_date_l, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/vwnd', 'era5.vwnd.%04d%02d%02d.nc',
              'v', 'v'))
        _, after_hgt_date_yr_mean = get_single_atomo_data_update(
            *(0, [], after_date_l, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/hgt', 'era5.hgt.%04d%02d%02d.nc',
              'z', 'z'))
        _, after_q_date_yr_mean = get_single_atomo_data_update(
            *(0, [], after_date_l, 1960, 2020, '/data1/data/ERA5-daily/pressure_levels/shum', 'era5.shum.%04d%02d%02d.nc',
              'q', 'q'))
        delayed_wp_yr_after = calc_watervapor1(after_uwind_date_yr_mean, after_vwind_date_yr_mean,after_q_date_yr_mean).compute()
        totaluq_mean_yr_after, totalvq_mean_yr_after, totalq_mean_yr_after = delayed_wp_yr_after[0], delayed_wp_yr_after[1], delayed_wp_yr_after[2]


        pre_uwind_anomly, pre_vwind_anomly, pre_hgt_anomly, pre_totalq_anomly, pre_uq_anomly, pre_vq_anomly = pre_uwind_mean_arr1 - pre_uwind_date_yr_mean,\
        pre_vwind_mean_arr1 - pre_vwind_date_yr_mean, pre_hgt_mean_arr1 - pre_hgt_date_yr_mean, pre_totalq_mean_arr1 - totalq_mean_yr_pre, pre_totaluq_mean_arr1 - totaluq_mean_yr_pre\
            , pre_totalvq_mean_arr1 - totalvq_mean_yr_pre

        after_uwind_anomly, after_vwind_anomly, after_hgt_anomly, after_totalq_anomly, after_uq_anomly, after_vq_anomly = (after_uwind_mean_arr1 - after_uwind_date_yr_mean, \
         after_vwind_mean_arr1 - after_vwind_date_yr_mean, after_hgt_mean_arr1 - after_hgt_date_yr_mean, after_totalq_mean_arr1 - totalq_mean_yr_after,
            after_totaluq_mean_arr1 - totaluq_mean_yr_after, after_totalvq_mean_arr1 - totalvq_mean_yr_after)

        after_pre_uwind, after_pre_vwind, after_pre_hgt, after_pre_totalq, after_pre_uq, after_pre_vq = ( after_uwind_mean_arr1 - pre_vwind_mean_arr1, \
            after_vwind_mean_arr1 - pre_vwind_mean_arr1, after_hgt_mean_arr1 - pre_hgt_mean_arr1,
            after_totalq_mean_arr1 - pre_totalq_mean_arr1,
            after_totaluq_mean_arr1 - pre_totaluq_mean_arr1, after_totalvq_mean_arr1 - pre_totalvq_mean_arr1)

        pre_yr_uwind[indi,:,:], after_yr_uwind[indi,:,:], after_pre_uwind[indi,:,:] = pre_uwind_anomly, after_uwind_anomly, after_pre_uwind
        pre_yr_vwind[indi, :, :], after_yr_vwind[indi, :, :], after_pre_vwind[
            indi, :, :] = pre_vwind_anomly, after_vwind_anomly, after_pre_vwind
        pre_yr_hgt[indi, :, :], after_yr_hgt[indi, :, :], after_pre_hgt[
            indi, :, :] = pre_hgt_anomly, after_hgt_anomly, after_pre_hgt
        pre_yr_totalq[indi, :, :], after_yr_totalq[indi, :, :], after_pre_q[
            indi, :, :] = pre_totalq_anomly, after_totalq_anomly, after_pre_totalq
        pre_yr_totaluq[indi, :, :], after_yr_totaluq[indi, :, :], after_pre_totaluq[
            indi, :, :] = pre_uq_anomly, after_uq_anomly, after_pre_uq
        pre_yr_totalvq[indi, :, :], after_yr_totalvq[indi, :, :], after_pre_totalvq[
            indi, :, :] = pre_vq_anomly, after_vq_anomly, after_pre_vq

    fig31, ax31 = plt.subplots(2, 2, figsize=(20, 16),
                               subplot_kw={'projection': ccr.PlateCarree()})  # , constrained_layout=True
    ax31[1, 1].axis('off'), ax31[1, 0].axis('off')
    ax31_3 = fig31.add_axes([0.27, 0.08, 0.45, 0.42], projection=ccr.PlateCarree())

    hgt_color_list = ['#069af3', '#04d9ff', '#6dedfd', '#c6fcff', '#ffd8b1', '#ffb16d', '#f97306',
                      '#ff5b00']  # ,'#ffffff'
    hgt_color_cmap = mcolors.LinearSegmentedColormap.from_list('cmap_hgt850', hgt_color_list)
    hgt_850_preyr = draw_wind_hgt_field(np.nanmean(pre_yr_uwind,axis=0)[2, :, :], np.nanmean(pre_yr_vwind,axis=0)[2, :, :],
                                          (np.nanmean(pre_yr_hgt,axis=0) / (10 * cons.g))[2, :, :], fig31, ax31[0, 0],
                                          np.arange(-5, 6, 1), hgt_color_cmap, 100, 5, ' ',
                                          [0.48, 0.58, 0.02, 0.27], 1)
    hgt_850_afteryr = draw_wind_hgt_field(np.nanmean(after_yr_uwind, axis=0)[2, :, :],
                                        np.nanmean(after_yr_vwind, axis=0)[2, :, :],
                                        (np.nanmean(after_yr_hgt, axis=0) / (10 * cons.g))[2, :, :], fig31, ax31[0, 1],
                                        np.arange(-5, 6, 1), hgt_color_cmap, 100, 5, ' ',
                                        [0.48, 0.58, 0.02, 0.27], 1)
    hgt_850_afterpre = draw_wind_hgt_field(np.nanmean(after_pre_uwind, axis=0)[2, :, :],
                                        np.nanmean(after_pre_vwind, axis=0)[2, :, :],
                                        (np.nanmean(after_pre_hgt, axis=0) / (10 * cons.g))[2, :, :], fig31, ax31_3,
                                        np.arange(-5, 6, 1), hgt_color_cmap, 100, 5, ' ',
                                        [0.48, 0.58, 0.02, 0.27], 1)

    fig32, ax32 = plt.subplots(2, 2, figsize=(20, 16),
                               subplot_kw={'projection': ccr.PlateCarree()})  # , constrained_layout=True
    ax32[1, 1].axis('off'), ax32[1, 0].axis('off')
    ax32_3 = fig31.add_axes([0.27, 0.08, 0.45, 0.42], projection=ccr.PlateCarree())
    wp_preyr = draw_watervapor_field(np.nanmean(pre_yr_totaluq,axis=0).reshape(241, 321), np.nanmean(pre_yr_totalvq,axis=0).reshape(241, 321),
                                       np.nanmean(pre_yr_totalq,axis=0).reshape(241, 321), fig31, ax32[0, 1], np.arange(-8, 9, 2), 50,
                                       5, '')
    wp_afteryr = draw_watervapor_field(np.nanmean(after_yr_totaluq, axis=0).reshape(241, 321),
                                     np.nanmean(after_yr_totalvq, axis=0).reshape(241, 321),
                                     np.nanmean(after_yr_totalq, axis=0).reshape(241, 321), fig31, ax32[0, 1],
                                     np.arange(-8, 9, 2), 50,
                                     5, '')
    wp_afterpre = draw_watervapor_field(np.nanmean(after_pre_totaluq, axis=0).reshape(241, 321),
                                     np.nanmean(after_pre_totalvq, axis=0).reshape(241, 321),
                                     np.nanmean(after_pre_totalq, axis=0).reshape(241, 321), fig31, ax32[0, 1],
                                     np.arange(-8, 9, 2), 50,
                                     5, '')

    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig31.savefig(
        '/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/DWAAI风场0615.jpg',
        dpi=300)
    #plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig32.savefig(
        '/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/DWAAI水汽0615.jpg',
        dpi=300)
