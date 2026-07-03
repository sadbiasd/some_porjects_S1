# -*- coding:utf-8 -*-
import xarray as xr
import json
import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import datetime as dt
import os
import matplotlib.pyplot as plt
import cartopy.crs as ccr
import cartopy.feature as cf
import geopandas as gpd
import metpy.constants as cons
import metpy.calc as calc
import metpy.units as units
from dask import delayed, compute
import multiprocessing as mp
from concurrent.futures import as_completed, ProcessPoolExecutor
import calendar
import time
from metpy.calc import vertical_velocity
from shapely import contains_xy
from func_of_variable_relation import deter_has_recoverstage, check_onset_point

def cal_pentad_to_date(pentad):
    delta_yr_, remainder_pentad = pentad // 73, pentad % 73
    yr = 1979 + delta_yr_
    first_day = dt.datetime(yr, 1, 1)
    if calendar.isleap(yr):
        if remainder_pentad >= 11:
            days1 = remainder_pentad * 5 + 1
        else:
            days1 = remainder_pentad * 5
    else:
        days1 = remainder_pentad * 5
    date = first_day + dt.timedelta(days=int(days1))
    return date

#按事件分类合成环流数据
def gather_event_date(la_, df, stage_num, **kwargs):
    early_date_dic, onset_date_dic, recover_date_dic = {}, {}, {}
    sm_, drought_type = kwargs.get('sm_ds'), kwargs.get('dought_type')
    for lai in la_:
        rowi = df[df['label'] == lai]
        inten_ = rowi['intensity'].values
        start_end_posi_ = check_onset_point(sm_, rowi, drought_type)#np.argmax(inten_)
        start_ = rowi['start_'].values[0]
        length_ = rowi['length'].values[0]
        if stage_num == 1:    #前期阶段
            early_pentad_l = [start_ + i for i in range(-3,0)]
            early_date_l = []
            for pentadi in early_pentad_l:
                early_date = cal_pentad_to_date(pentadi)
                early_date_l1 = [early_date + dt.timedelta(days=di) for di in range(0,5)]    ##此处仅考虑4-9月份，不需考虑闰年2月29
                early_date_l.extend(early_date_l1)
            early_date_dic[lai] = early_date_l
        elif stage_num == 2:    #爆发阶段
            onset_pentad_l = [start_ + i for i in range(0, start_end_posi_+1)]
            onset_date_l = []
            for pentadi in onset_pentad_l:
                onset_date = cal_pentad_to_date(pentadi)
                onset_date_l1 = [onset_date + dt.timedelta(days=di) for di in range(0, 5)]
                onset_date_l.extend(onset_date_l1)
            onset_date_dic[lai] = onset_date_l
        elif stage_num == 3:    #恢复阶段
            if length_ > start_end_posi_ + 1:    #判断是否有恢复阶段
                recover_pentad_l = [start_ + start_end_posi_  + i for i in range(1, length_ - start_end_posi_)]
                recover_date_l = []
                for pentadi in recover_pentad_l:
                    recover_date = cal_pentad_to_date(pentadi)
                    recover_date_l1 = [recover_date + dt.timedelta(days=di) for di in range(0, 5)]
                    recover_date_l.extend(recover_date_l1)
                recover_date_dic[lai] = recover_date_l
    return early_date_dic, onset_date_dic, recover_date_dic


#按事件分类合成环流数据+再加个月份分类
def gather_event_date_bymn(la_, df, stage_num, mn1, mn2, **kwargs):
    early_date_dic, onset_date_dic, recover_date_dic = {}, {}, {}
    sm_, drought_type = kwargs.get('sm_ds'), kwargs.get('dought_type')
    for lai in la_:
        rowi = df[df['label'] == lai]
        #dai_mn = rowi['月'].values
        if rowi['月'].isin(range(mn1, mn2+1)).any():
            inten_ = rowi['intensity'].values
            start_end_posi_ = check_onset_point(sm_, rowi, drought_type)#np.argmax(inten_)
            start_ = rowi['start_'].values[0]
            length_ = rowi['length'].values[0]
            if stage_num == 1:    #前期阶段
                early_pentad_l = [start_ + i for i in range(-3,0)]
                early_date_l = []
                for pentadi in early_pentad_l:
                    early_date = cal_pentad_to_date(pentadi)
                    early_date_l1 = [early_date + dt.timedelta(days=di) for di in range(0,5)]    ##此处仅考虑4-9月份，不需考虑闰年2月29
                    early_date_l2 = [early_di for early_di in early_date_l1 if mn1 <= early_di.month <= mn2]
                    early_date_l.extend(early_date_l2)
                early_date_dic[lai] = early_date_l
            elif stage_num == 2:    #爆发阶段
                onset_pentad_l = [start_ + i for i in range(0, start_end_posi_+1)]
                onset_date_l = []
                for pentadi in onset_pentad_l:
                    onset_date = cal_pentad_to_date(pentadi)
                    onset_date_l1 = [onset_date + dt.timedelta(days=di) for di in range(0, 5)]
                    onset_date_l2 = [onset_di for onset_di in onset_date_l1 if mn1 <= onset_di.month <= mn2]
                    onset_date_l.extend(onset_date_l2)
                onset_date_dic[lai] = onset_date_l
            elif stage_num == 3:    #恢复阶段
                if length_ > start_end_posi_ + 1:    #判断是否有恢复阶段
                    recover_pentad_l = [start_ + start_end_posi_  + i for i in range(1, length_ - start_end_posi_)]
                    recover_date_l = []
                    for pentadi in recover_pentad_l:
                        recover_date = cal_pentad_to_date(pentadi)
                        recover_date_l1 = [recover_date + dt.timedelta(days=di) for di in range(0, 5)]
                        recover_date_l2 = [recover_di for recover_di in recover_date_l1 if mn1 <= recover_di.month <= mn2]
                        recover_date_l.extend(recover_date_l2)
                    recover_date_dic[lai] = recover_date_l
    return early_date_dic, onset_date_dic, recover_date_dic



def get_single_atomo_data(*args):
    ind1, lai, event_date_, atomo_var_dir, a_tomo_file_name,a_tomo_var_name,a_tomo_var_name1 = args
    lat_range1, lat_range, lon_range = slice(0, 60), slice(60, 0), slice(60, 140)
    single_event_arr_ = np.zeros((17, 241, 321, len(event_date_)))
    for ind2, di in enumerate(event_date_):
        yri, mni, dayi = di.year, di.month, di.day
        atomo_var_dir1 = os.path.join(atomo_var_dir, str(yri))
        dsi = xr.open_dataset(os.path.join(atomo_var_dir1, f'{a_tomo_file_name}' % (yri, mni, dayi)))
        if 'lat' in dsi.dims:
            dsi1 = dsi.sel(lat=lat_range1, lon=lon_range)
            del dsi
            val_value = dsi1[a_tomo_var_name].values.reshape(17, 241, 321)
            single_event_arr_[:, :, :, ind2] = val_value
            del dsi1, val_value
        elif 'latitude' in dsi.dims:
            dsi1 = dsi.sel(latitude=lat_range, longitude=lon_range)
            del dsi
            val_value = dsi1[a_tomo_var_name1].values.reshape(17, 241, 321)[:, ::-1, :]
            single_event_arr_[:, :, :, ind2] = val_value
            del dsi1, val_value
    single_event_mean_arr_ = np.mean(single_event_arr_, axis=3)
    del single_event_arr_
    
    return ind1, single_event_mean_arr_
    
def get_single_atomo_data_update(*args):
    ind1, lai, event_date_, atomo_var_dir, a_tomo_file_name,a_tomo_var_name,a_tomo_var_name1 = args
    lat_range1, lat_range, lon_range = slice(0, 60), slice(60, 0), slice(60, 140)
    single_event_arr_ = np.zeros((17, 241, 321, len(event_date_)))
    single_event_arr_1 = np.zeros((17, 241, 321, 45))
    for ind2, di in enumerate(event_date_):
      for ind3, yri in enumerate([yri2 for yri2 in range(1979, 2024)]):
        mni, dayi = di.month, di.day
        atomo_var_dir1 = os.path.join(atomo_var_dir, str(yri))
        dsi = xr.open_dataset(os.path.join(atomo_var_dir1, f'{a_tomo_file_name}' % (yri, mni, dayi)))
        if 'lat' in dsi.dims:
            dsi1 = dsi.sel(lat=lat_range1, lon=lon_range)
            del dsi
            val_value = dsi1[a_tomo_var_name].values.reshape(17, 241, 321)
            single_event_arr_1[:, :, :, ind3] = val_value
            del dsi1, val_value
        elif 'latitude' in dsi.dims:
            dsi1 = dsi.sel(latitude=lat_range, longitude=lon_range)
            del dsi
            val_value = dsi1[a_tomo_var_name1].values.reshape(17, 241, 321)[:, ::-1, :]
            single_event_arr_1[:, :, :, ind3] = val_value
            del dsi1, val_value
      single_event_arr_[:, :, :, ind2] = np.mean(single_event_arr_1, axis=3)
    single_event_mean_arr_ = np.mean(single_event_arr_, axis=3)
    del single_event_arr_
    
    return ind1, single_event_mean_arr_



@delayed
def get_single_atomo_data_delayed(*args):

    return get_single_atomo_data(*args)

def gather_event_atomo_data_(la_, dic_, atomo_var_dir, a_tomo_file_name,a_tomo_var_name,a_tomo_var_name1):
    allevent_arr_ = np.zeros((17,241,321, len(dic_)))
    tasks = []
    for ind1, lai in enumerate(la_):
        event_date_ = dic_[lai]
        tasks.append((ind1, lai, event_date_, atomo_var_dir, a_tomo_file_name,a_tomo_var_name,a_tomo_var_name1))
        # single_event_arr_ = np.zeros((17, 241,321,len(event_date_)))
        # for ind2, di in enumerate(event_date_):
        #     yri, mni, dayi = di.year, di.month, di.day
        #     atomo_var_dir1 = os.path.join(atomo_var_dir, str(yri))
        #     dsi = xr.open_dataset(os.path.join(atomo_var_dir1, f'{a_tomo_file_name}'%(yri,mni,dayi)))
        #     if 'lat' in dsi.dims:
        #         dsi1 = dsi.sel(lat=lat_range1, lon=lon_range)
        #         val_value = dsi1[a_tomo_var_name].values.reshape(17, 241, 321)
        #         single_event_arr_[:,:,:, ind2] = val_value
        #     elif 'latitude' in dsi.dims:
        #         dsi1 = dsi.sel(latitude=lat_range, longitude=lon_range)
        #         val_value = dsi1[a_tomo_var_name1].values.reshape(17, 241, 321)[:,::-1, :]
        #         single_event_arr_[:, :, :, ind2] = val_value
        # single_event_mean_arr_ = np.mean(single_event_arr_, axis=3)
    with ProcessPoolExecutor(max_workers=min(mp.cpu_count(),8)) as excutors:
        all_taks = {excutors.submit(get_single_atomo_data, *task): task for task in tasks}
        del tasks
        
        for fi in as_completed(all_taks):
            ti = all_taks[fi]
            indi, single_arr_ = fi.result()
            allevent_arr_[:,:,:, indi] = single_arr_

    return allevent_arr_


def get_alltime_data(atomo_var_dir, a_tomo_file_name,a_tomo_var_name,a_tomo_var_name1, mn1, mn2):
    allyr_arr_ = np.zeros((17, 241, 321, 45))
    tasks = []
    ind_ = 0
    for yri in range(1979,2024):
        dateyrl = []
        for mni in range(mn1, mn2):
            for di in range(1, calendar.monthrange(yri,mni)[1] + 1):
                date_peryr = dt.datetime(yri,mni,di)
                dateyrl.append(date_peryr)
        tasks.append((ind_, 0, dateyrl, atomo_var_dir, a_tomo_file_name,a_tomo_var_name,a_tomo_var_name1))
        ind_ += 1

    with ProcessPoolExecutor(max_workers=min(mp.cpu_count(), 8)) as excutoe:
        all_stak = {excutoe.submit(get_single_atomo_data, *taski) for taski in tasks}
        del tasks
        
        for fi in as_completed(all_stak):
            ind_1, single_arr = fi.result()
            allyr_arr_[:,:,:,ind_1] = single_arr

    #同gather_eventdate_atomo_arr_dalyed
    allyr_mean_ = np.mean(allyr_arr_,axis=3).reshape((17,241,321))

    return allyr_mean_

def form_plaeteu_mask():
    pleatau_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/shps/Tibet.shp')
    loni, lati = [j for j in np.arange(60, 140.25, 0.25)], [i for i in np.arange(0, 60.25, 0.25)]
    lon_grid, lat_grid = np.meshgrid(loni, lati)
    point_ = np.column_stack([lon_grid.ravel(), lat_grid.ravel()])
    mask_falt = contains_xy(pleatau_shp.geometry.iloc[0].convex_hull, point_)
    mask_ = mask_falt.reshape(lon_grid.shape)
    lon_lat_arr_ = np.ones((241,321), dtype=bool)
    lon_lat_arr_[mask_] = False
    #print(lon_lat_arr_)

    return lon_lat_arr_

#暂改成700hPavv&850hPauv
def draw_wind_omega_field(uwind_arr, vwind_arr, omega_arr, fig, ax, omega_level, quiverscale, quiverlabel, ax_title):
    lon1, lat1 = [j for j in np.arange(60, 140.25, 0.25)], [i for i in np.arange(0, 60.25, 0.25)]
    lon2, lat2 = lon1[::10], lat1[::10]
    lon2_grid, lat2_grid = np.meshgrid(lon2, lat2)

    ax.set_xticks(np.arange(60, 141, 20))
    ax.set_xticklabels(['60°E', '80°E', '100°E', '120°E', '140°E'], fontsize=18)
    ax.set_yticks(np.arange(0, 61, 10))
    ax.set_yticklabels(['EQ', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N'], fontsize=18)
    ax.add_feature(cf.BORDERS, edgecolor='grey', linewidth=0.8)
    ax.add_feature(cf.COASTLINE, edgecolor='grey', linewidth=0.8)
    ytz_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/shps/Export_Output.shp')
    ytz_shp.plot(ax=ax, edgecolor='k', facecolor='none', zorder=2, linewidth=0.8)

    lon_lat_850_mask = form_plaeteu_mask()
    mask_for_850_ = ~ lon_lat_850_mask
    uwind_arr_copied, vwind_arr_copied = uwind_arr.copy(), vwind_arr.copy()
    uwind_arr_copied[mask_for_850_], vwind_arr_copied[mask_for_850_] = np.nan, np.nan
    valid_mask = ~np.isnan(uwind_arr_copied) & ~np.isnan(vwind_arr_copied)
    qi_ = ax.quiver(lon2_grid[valid_mask[::10, ::10]], lat2_grid[valid_mask[::10, ::10]],
                    uwind_arr_copied[::10, ::10][valid_mask[::10, ::10]],
                    vwind_arr_copied[::10, ::10][valid_mask[::10, ::10]], angles='uv', pivot='tail',
                    scale=quiverscale, zorder=2)
    qi_key_ = ax.quiverkey(qi_, 0.9, 1.1, quiverlabel, label='%d' % (quiverlabel), labelpos='S',
                           coordinates='axes', fontproperties={'size': 16}, zorder=2)

    ci = ax.contourf(lon1, lat1, omega_arr, levels=omega_level, zorder=1, cmap='coolwarm', extend='both')  # 'coolwarm'

    ax.set_title(ax_title, loc='left', fontsize=18)
    cb_posi_ = fig.add_axes([0.9, 0.1, 0.1, 0.67])
    cbi = fig.colorbar(ci, cax=cb_posi_, orientation='vertical', extend='neither', pad=0.05, fraction=0.025, shrink=0.8,aspect=50)
    cbi.set_ticklabels([f'{ticki:.2f}' for ticki in omega_level], fontsize=16)

    return ax

def draw_wind_hgt_field(uwind_arr, vwind_arr, hgt_arr, fig, ax, hgt_level, camp, quiverscale, quiverlabel, ax_title, cb_posi, mask_=0):
    lon1, lat1 = [j for j in np.arange(60,140.25,0.25)], [i for i in np.arange(0,60.25,0.25)]
    lon2, lat2 = lon1[::10], lat1[::10]
    lon2_grid, lat2_grid = np.meshgrid(lon2, lat2)
    lon1_grid, lat1_grid = np.meshgrid(lon1, lat1)
    
    
    #ax.set_extent([60,140,0,60])
    ax.set_xticks(np.arange(60,141,20))
    ax.set_xticklabels(['60°E','80°E','100°E','120°E','140°E'], fontsize=18)
    ax.set_yticks(np.arange(0, 61, 10))
    ax.set_yticklabels(['EQ', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N'], fontsize=18)
    ax.add_feature(cf.BORDERS, edgecolor='grey', linewidth=0.8, zorder=2)
    ax.add_feature(cf.COASTLINE, edgecolor='grey', linewidth=0.8, zorder=2)
    ytz_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/shps/Export_Output.shp')
    ytz_shp.plot(ax=ax, edgecolor='tab:red', facecolor='none', zorder=3, linewidth=1)

    if mask_ == 1:
        lon_lat_850_mask = form_plaeteu_mask()
        mask_for_850_ = ~ lon_lat_850_mask
        uwind_arr_copied, vwind_arr_copied = uwind_arr.copy(), vwind_arr.copy()
        uwind_arr_copied[mask_for_850_], vwind_arr_copied[mask_for_850_] = np.nan, np.nan
        valid_mask = ~np.isnan(uwind_arr_copied)&~np.isnan(vwind_arr_copied)
        qi_ = ax.quiver(lon2_grid[valid_mask[::10,::10]], lat2_grid[valid_mask[::10,::10]], uwind_arr_copied[::10, ::10][valid_mask[::10,::10]], vwind_arr_copied[::10, ::10][valid_mask[::10,::10]], angles='uv', pivot='tail', scale=quiverscale, zorder=2)
        qi_key_ = ax.quiverkey(qi_, 0.9, 1.1, quiverlabel, label='%d'%(quiverlabel), labelpos='S', coordinates='axes', fontproperties={'size':16}, zorder=2)

        hgt_arr_copied = np.ma.masked_where(mask_for_850_, hgt_arr)
        ci = ax.contourf(lon1, lat1, hgt_arr_copied, levels=hgt_level, zorder=1, cmap=camp, extend='both')  # 'coolwarm'
        
        #pleatau_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/shps/Tibet.shp')
        #pleatau_shp.plot(ax=ax, edgecolor='none',facecolor='white',zorder=2)

    elif mask_ == 0:
        qi_ = ax.quiver(lon2_grid, lat2_grid, uwind_arr[::10, ::10], vwind_arr[::10, ::10], angles='uv', pivot='tail',scale=quiverscale, zorder=2)
        qi_key_ = ax.quiverkey(qi_, 0.9, 1.1, quiverlabel, label='%d' % (quiverlabel), labelpos='S',coordinates='axes', fontproperties={'size': 16}, zorder=2)
        ci = ax.contourf(lon1, lat1, hgt_arr, levels=hgt_level, zorder=1, cmap=camp, extend='both')

    ax.set_title(ax_title, loc='left', fontsize=18)
    cb_posi_ = fig.add_axes([0.9, 0.1, 0.1, 0.67])
    cbi = fig.colorbar(ci, cax=cb_posi_, orientation='vertical', extend='neither', pad=0.03, fraction=0.025, shrink=0.8)#,aspect=30
    cbi.set_ticklabels([f'{ticki:.0f}' for ticki in hgt_level], fontsize=16)

    return ax

@delayed
def calc_watervapor1(uwind_arri, vwind_arri, q_arri):
    lon1, lat1 = [j for j in np.arange(60, 140.25, 0.25)], [i for i in np.arange(0, 60.25, 0.25)]
    lon1_meah, lat1_mesh = np.meshgrid(lon1, lat1)
    plevels = [300, 400, 500, 600, 700, 850, 925, 1000]
    #calc
    dx, dy = calc.lat_lon_grid_deltas(lon1_meah, lat1_mesh)

    divq, uq, vq = np.zeros((8,241,321)), np.zeros((8,241,321)), np.zeros((8,241,321))
    #uwind_arr1, vwind_arr1, q_arr1 = uwind_arri[:,:,:], vwind_arri[:,:,:], q_arri[:,:,:]
    for pi in range(0,8):
        ui, vi, qi = uwind_arri[pi,:,:], vwind_arri[pi,:,:], q_arri[pi,:,:]
        uqi, vqi = ui*qi/(cons.g*10**(-2)), vi*qi/(cons.g*10**(-2))
        uq[pi,:,:], vq[pi,:,:] = uqi, vqi
        divq[pi,:,:] = calc.divergence(u=uqi, v=vqi, dx=dx, dy=dy)
    totalq = np.trapz(divq[::-1], plevels, axis=0) *10 ** 5
    totaluq = np.trapz(uq[::-1], plevels, axis=0) / 100
    totalvq = np.trapz(vq[::-1], plevels, axis=0) / 100
    del divq, uq, vq
    #print(totalq.shape)
    
    return totaluq, totalvq, totalq

# def calc_watervapor(uwind_arr, vwind_arr, q_arr):
#     uwind_arr_shiftaxis, vwind_arr_shiftaxis, q_arr_shiftaxis = np.moveaxis(uwind_arr, 3, 0), np.moveaxis(vwind_arr, 3, 0), np.moveaxis(q_arr, 3, 0)
#
#     uwind_arr_dask, vwind_arr_dask, q_arr_dask = da.from_array(uwind_arr_shiftaxis, chunks=(100,-1,-1,-1)), da.from_array(vwind_arr_shiftaxis, chunks=(100,-1,-1,-1)) , da.from_array(q_arr_shiftaxis, chunks=(100,-1,-1,-1))
#
#     def calc_watervapor_chunk(uwind_arr_chunk, vwind_arr_chunk, q_arr_chunk):
#         totaluq_allchunk, totalvq_allchunk, totalq_allchunk = np.zeros((uwind_arr_chunk.shape[0], uwind_arr_chunk.shape[2], uwind_arr_chunk.shape[3])), np.zeros((uwind_arr_chunk.shape[0], uwind_arr_chunk.shape[2], uwind_arr_chunk.shape[3])), np.zeros((uwind_arr_chunk.shape[0],uwind_arr_chunk.shape[2], uwind_arr_chunk.shape[3]))
#
#         for i in range(0, uwind_arr_chunk.shape[0]):
#             totaluq_allchunk[i, :, :], totalvq_allchunk[i, :, :], totalq_allchunk[i, :, :] = calc_watervapor1(uwind_arr_chunk[i, :, :, :], vwind_arr_chunk[i, :, :, :], q_arr_chunk[i, :, :, :])
#
#         #total_combined = np.stack([totaluq_allchunk, totalvq_allchunk, totalq_allchunk])
#         #totaluq_allchunk1, totalvq_allchunk1, totalq_allchunk1 = totaluq_allchunk.reshape((uwind_arr_chunk.shape[0],1, uwind_arr_chunk.shape[2], uwind_arr_chunk.shape[3])), totalvq_allchunk.reshape((uwind_arr_chunk.shape[0],1, uwind_arr_chunk.shape[2], uwind_arr_chunk.shape[3])), totalq_allchunk.reshape((uwind_arr_chunk.shape[0],1, uwind_arr_chunk.shape[2], uwind_arr_chunk.shape[3]))
#
#         return totaluq_allchunk, totalvq_allchunk, totalq_allchunk
#
#     result_chunks_structure = (uwind_arr_dask.chunks[0], uwind_arr_dask.chunks[2], uwind_arr_dask.chunks[3])
#     chunk_result_ = da.map_blocks(calc_watervapor_chunk, uwind_arr_dask, vwind_arr_dask, q_arr_dask).compute()#dtype=(np.float64,np.float64,np.float64) , chunks=[result_chunks_structure, result_chunks_structure, result_chunks_structure] ,drop_axis=[1]
#     print(type(chunk_result_), chunk_result_.shape,chunk_result_[3])
#     #chunk_computed = chunk_result_.compute()
#     #print(chunk_result_[0], chunk_result_[1], chunk_result_[2])
#     # 分别 persist 每个数组
#     #result1 = chunk_result_[0].compute()
#     #result2 = chunk_result_[1].compute()
#     #result3 = chunk_result_[2].compute()
#
#     totaluq_mean, totalvq_mean, totalq_mean = np.mean(chunk_result_[0], axis=[0,1]), np.mean(chunk_result_[1], axis=[0,1]), np.mean(chunk_result_[2], axis=[0,1])
#
#     return totaluq_mean, totalvq_mean, totalq_mean

def calc_watervapor_delayed(uwind_arr, vwind_arr, q_arr,batch_=20):
    uwind_arr_shiftaxis, vwind_arr_shiftaxis, q_arr_shiftaxis = np.moveaxis(uwind_arr, 3, 0), np.moveaxis(vwind_arr, 3,0), np.moveaxis(q_arr, 3, 0)
    time_steps = uwind_arr_shiftaxis.shape[0]
    all_results = []

    for ti in range(0, time_steps, batch_):
        end_ti = min(ti+batch_, time_steps)
        batch_tasks = [calc_watervapor1(uwind_arr_shiftaxis[i,:8,:,:], vwind_arr_shiftaxis[i,:8,:,:], q_arr_shiftaxis[i,:8,:,:]) for i in range(ti, end_ti)]
        batch_results = compute(*batch_tasks)
        all_results.extend(batch_results)

    total_uq_arr, total_vq_arr, total_q_arr = np.stack([ri[0] for ri in all_results], axis=0), np.stack([ri[1] for ri in all_results], axis=0), np.stack([ri[2] for ri in all_results], axis=0)
    totaluq_mean, totalvq_mean, totalq_mean = np.mean(total_uq_arr, axis=0), np.mean(total_vq_arr,axis=0), np.mean(total_q_arr, axis=0)
    
    del total_uq_arr, total_vq_arr, total_q_arr
    
    return totaluq_mean, totalvq_mean, totalq_mean


def draw_watervapor_field(uq_arr, vq_arr, totalq_arr, fig, ax, totalq_level, quiverscale, quiverlabel, ax_ttitle):
    lon1, lat1 = [j for j in np.arange(60, 140.25, 0.25)], [i for i in np.arange(0, 60.25, 0.25)]
    lon2, lat2 = lon1[::10], lat1[::10]

    #then draw
    ax.set_xticks(np.arange(60,141,20))
    ax.set_xticklabels(['60°E','80°E','100°E','120°E','140°E'], fontsize=18)
    ax.set_yticks(np.arange(0, 61, 10))
    ax.set_yticklabels(['EQ', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N'], fontsize=18)
    ax.add_feature(cf.BORDERS, edgecolor='grey', linewidth=1)
    ax.add_feature(cf.COASTLINE, edgecolor='grey', linewidth=1)
    ytz_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/shps/Export_Output.shp')
    ytz_shp.plot(ax=ax, edgecolor='k', facecolor='none', zorder=2, linewidth=1)

    color = ['#4169E1','#6495ed','#1E90FF','#87CEFA','#FFFFE0','#EEE8AA','#F0E68C','#FFD700']
    qi_ = ax.quiver(lon2, lat2, uq_arr[::10, ::10], vq_arr[::10, ::10], angles='uv', pivot='tail', scale=quiverscale, zorder=2)
    qi_key_ = ax.quiverkey(qi_, 0.9, 1.1, quiverlabel, label='%d'%(quiverlabel), labelpos='S', coordinates='axes', fontproperties={'size':16}, zorder=2)

    ci = ax.contourf(lon1, lat1, totalq_arr, levels=totalq_level, zorder=1, colors=color, extend='both')

    ax.set_title(ax_ttitle, loc='left', fontsize=18)
    cb_posi_ = fig.add_axes([0.9, 0.1, 0.1, 0.67])
    cbi = fig.colorbar(ci, cax=cb_posi_, orientation='vertical', extend='neither', pad=0.05, fraction=0.025, shrink=0.8,aspect=50)
    cbi.set_ticklabels([f'{ticki:.0f}' for ticki in totalq_level], fontsize=16)

    return ax


#暂改成500hPahgt&200hPauv
def draw_omega_shum(uwind_arr, vwind_arr,hgt_arr, fig, ax, hgt_level,quiverscale, quiverlabel, ax_title):
    lon1, lat1 = [j for j in np.arange(60, 140.25, 0.25)], [i for i in np.arange(0, 60.25, 0.25)]
    lon2, lat2 = lon1[::10], lat1[::10]

    # ax.set_xticks(np.arange(85,116,5))
    # ax.set_xticklabels(['85°E','90°E','95°E','100°E','105°E','110°E','115°E'], fontsize=18)
    # ax.set_yticks(np.arange(20, 41, 5))
    # ax.set_yticklabels(['20°N', '25°N', '30°N', '35°N', '40°N'], fontsize=18)
    ax.set_xticks(np.arange(60, 141, 20))
    ax.set_xticklabels(['60°E', '80°E', '100°E', '120°E', '140°E'], fontsize=18)
    ax.set_yticks(np.arange(0, 61, 10))
    ax.set_yticklabels(['EQ', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N'], fontsize=18)
    ax.add_feature(cf.BORDERS, edgecolor='grey', linewidth=0.8)
    ax.add_feature(cf.COASTLINE, edgecolor='grey', linewidth=0.8)
    ytz_shp = gpd.read_file('/data1/data/ERA5-daily/pressure_levels/shps/Export_Output.shp')
    ytz_shp.plot(ax=ax, edgecolor='k', facecolor='none', zorder=2, linewidth=0.8)

    qi_ = ax.quiver(lon2, lat2, uwind_arr[::10, ::10], vwind_arr[::10, ::10], angles='uv', pivot='tail', scale=quiverscale,zorder=2)
    qi_key_ = ax.quiverkey(qi_, 0.9, 1.1, quiverlabel, label='%d'%(quiverlabel), labelpos='S', coordinates='axes',fontproperties={'size': 16}, zorder=2)

    color = ['#247afd', '#069af3', '#04d9ff', '#6dedfd', '#c6fcff', '#ffffff', '#ffd8b1', '#ffb16d', '#f97306','#ff5b00', '#fe4b03']
    ci = ax.contourf(lon1, lat1, hgt_arr, levels=hgt_level, zorder=1, colors=color, extend='both')
    ci1 = ax.contour(lon1, lat1, hgt_arr, levels=hgt_level, zorder=2, colors='k', linewidths=0.8)
    ci_588 = ax.contour(lon1, lat1, hgt_arr, levels=[588], zorder=2, colors='#FFFF00', linewidths=0.8)
    plt.clabel(ci1, inline=True, fontsize=10), plt.clabel(ci_588, inline=True, fontsize=10)
    #ci1 = ax.contour(lon1, lat1, omega_arr, levels=omega_level, zorder=2, colors='k', linewidths=0.8)
    #plt.clabel(ci1, inline=True, fontsize=10)

    ax.set_title(ax_title, loc='left', fontsize=18)
    cb_posi_ = fig.add_axes([0.9, 0.1, 0.1, 0.67])
    cbi = fig.colorbar(ci, cax=cb_posi_,orientation='vertical',extend='neither',pad=0.05,fraction=0.025,shrink=0.8, aspect=50)
    cbi.set_ticklabels([f'{ticki:.0f}' for ticki in hgt_level], fontsize=16)

    return ax

# #分类预组及分类
# def arr_for_classify_(aar1, arr2, arr3):
#     size1_ = aar1.shape[1] * aar1.shape[2] * aar1.shape[3]
#     arr1_reshaped, arr2_reshaped, arr3_reshaped = aar1.reshape((aar1.shape[0], size1_)), arr2.reshape((arr2.shape[0], size1_)), arr3.reshape((arr3.shape[0], size1_))
def seperate_eventdate(dic_, la_):
    total_date_set = set()
    #for lai in la_:
    for lai, val in dic_.items():
        event_date_ = dic_[lai]
        total_date_set.update(event_date_)
    total_date_l = list(total_date_set)
    
    return total_date_l

def gather_eventdate_atomo_arr_dalyed(date_l,atomo_var_dir, a_tomo_file_name, a_tomo_var_name, a_tomo_var_name1):
    all_result = []
    for i in range(0, len(date_l), 20):
        end_i = min((i+20), len(date_l))
        batch_task = [get_single_atomo_data_delayed(ind1_, 0, [di], atomo_var_dir, a_tomo_file_name, a_tomo_var_name, a_tomo_var_name1)for ind1_, di in enumerate(date_l[i:end_i])]
        bathc_result = compute(*batch_task, scheduler='processes')
        _, single_arr_ = zip(*bathc_result)
        all_result.extend(single_arr_)
    all_event_date_arr_ = np.array(all_result)#.reshape((17,241,321,len(date_l)))
    del all_result
    all_event_date_arr_1 = np.moveaxis(all_event_date_arr_,0,-1)
    del all_event_date_arr_
    #这一步直接平均就使得内存减小，但是输出的直接事件平均后的，“缓兵之计”，仅适用于平均后在计算水汽
    all_event_date_arr_mean = np.mean(all_event_date_arr_1, axis=3).reshape((17,241,321))
    del all_event_date_arr_1
    # alldate_arr_ = np.zeros((17, 241, 321, len(date_l)))
    # tasks = []
    # ind_ = 0
    # for di in date_l:
    #     tasks.append((ind_, 0, [di], atomo_var_dir, a_tomo_file_name, a_tomo_var_name, a_tomo_var_name1))
    #     ind_ += 1
    #
    # with ProcessPoolExecutor(max_workers=min(mp.cpu_count(), 8)) as excutoe:
    #     all_stak = {excutoe.submit(get_single_atomo_data, taski) for taski in tasks}
    #     for fi in as_completed(all_stak):
    #         ind_1, single_arr = fi.result()
    #         alldate_arr_[:, :, :, ind_1] = single_arr

    
    return all_event_date_arr_mean

def change_omega_units_single(omega_arr, tem_arr):
    vertical_velocity_arr = np.zeros((12,241,321))

    plev = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
    for indi, pi in enumerate(plev):
        vertical_velocity_arr[indi, :, :] = calc.vertical_velocity(omega_arr[indi,:,:]*units.units('Pa/s'), pi*units.units.hPa,
                                                                   (tem_arr[indi,:,:]-273.15)*units.units.degC)
    return vertical_velocity_arr

def draw_wnd_omega_arr2(wnd_arr1, omega_arr, vertical_arr, lorla, omega_level, fig, ax, quiverscale, quiverkey, ax_title):
    plev = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
    
    #ax.invert_yaxis()
    ax.set_ylim(1000,100)
    ax.set_yticks(plev)
    ax.set_yticklabels(['1000', '925', '850', '700', '600', '500', '400', '300', '250', '200', '150', '100'],fontsize=18)

    if all([li <= 50 for li in lorla]):
        wnd_arr1_mean = np.mean(wnd_arr1[:,:,160:192], axis=2).reshape((17,241))#经向风
        vertical_arr1_mean = np.mean(vertical_arr[:,:,160:192], axis=2).reshape((12,241))
        omega_arr1_mean = np.mean(omega_arr[:,:,160:192], axis=2).reshape((17,241))
        print(np.nanmax(wnd_arr1_mean),np.nanmin(wnd_arr1_mean))
        print(np.nanmax(vertical_arr1_mean),np.nanmin(vertical_arr1_mean))
        
        l_grid, p_grid = np.meshgrid(lorla,plev)
        
        ax.set_xlim(10,50)
        ax.set_xticks(np.arange(10, 51, 10))
        ax.set_xticklabels(['10°N', '20°N', '30°N', '40°N', '50°N'], fontsize=18)

        qi = ax.quiver(l_grid[:,::20], p_grid[:,::20], wnd_arr1_mean[:12, 40:201:20], (vertical_arr1_mean[:, 40:201:20]*200), width=0.003, angles='uv', pivot='tail',scale=quiverscale, zorder=2)
        ax.quiverkey(qi, 0.9, 1.1, quiverkey, '%d' % (quiverkey), labelpos='S', coordinates='axes',fontproperties={'size': 16}, zorder=2)

        ax.axvline(x=25, color='tab:green', linestyle='dashed'),ax.axvline(x=34, color='tab:green', linestyle='dashed')

        ci = ax.contourf(l_grid, p_grid, omega_arr1_mean[:12, 40:201]*100, levels=omega_level, cmap='coolwarm', zorder=1,extend='both')
        
        ax.set_title(ax_title, loc='left', fontsize=18)
        cb_posi_ = fig.add_axes([0.9, 0.1, 0.1, 0.67])
        cbi = fig.colorbar(ci, cax=cb_posi_, orientation='vertical', pad=0.05,fraction=0.025,shrink=0.8, aspect=50)
        cbi.set_ticklabels([f'{omega_li:.2f}' for omega_li in omega_level], fontsize=16)
        
    elif all([li >= 80 for li in lorla]):
        wnd_arr1_mean = np.mean(wnd_arr1[:,100:136,:], axis=1).reshape((17,321))#纬向风
        vertical_arr1_mean = np.mean(vertical_arr[:, 100:136, :], axis=1).reshape((12, 321))
        omega_arr1_mean = np.mean(omega_arr[:, 100:136, :], axis=1).reshape((17, 321))
        print(np.nanmax(wnd_arr1_mean),np.nanmin(wnd_arr1_mean))
        print(np.nanmax(vertical_arr1_mean),np.nanmin(vertical_arr1_mean))

        l_grid, p_grid = np.meshgrid(lorla,plev)
        
        ax.set_xlim(80,120)
        ax.set_xticks(np.arange(80, 121, 10))
        ax.set_xticklabels(['80°E', '90°E', '100°E', '110°E', '120°E'], fontsize=18)

        qi = ax.quiver(l_grid[:,::20], p_grid[:,::20], wnd_arr1_mean[:12, 80:241:20], vertical_arr1_mean[:, 80:241:20]*200, width=0.003, angles='uv', pivot='tail',scale=quiverscale, zorder=2)
        ax.quiverkey(qi, 0.9, 1.1, quiverkey, '%d' % (quiverkey), labelpos='S', coordinates='axes',fontproperties={'size': 16}, zorder=2)

        ax.axvline(x=90, color='tab:green', linestyle='dashed'), ax.axvline(x=112, color='tab:green', linestyle='dashed')

        ci = ax.contourf(l_grid, p_grid, omega_arr1_mean[:12, 80:241]*100, levels=omega_level, cmap='coolwarm', zorder=1, extend='both')

        ax.set_title(ax_title, loc='left', fontsize=18)
        cb_posi_ = fig.add_axes([0.9, 0.1, 0.1, 0.67])
        cbi = fig.colorbar(ci, cax=cb_posi_, orientation='vertical', pad=0.05,fraction=0.025,shrink=0.8, aspect=50)
        cbi.set_ticklabels([f'{omega_li:.2f}' for omega_li in omega_level], fontsize=16)

    return ax


if __name__ == '__main__':
    start_ti = time.time()
    fd_df = pd.read_csv('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/fd_3d改仅用长江上游shp内的格点_0115_补充时间.csv')
    sd_df = pd.read_csv('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/sd_3d改仅用长江上游shp内的格点_0115_补充时间.csv')

    # with open('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/水文气象要素pic/result_ET_perpentad.json', 'r') as f:
    #     label_ = json.load(f)
    # fd_label1, fd_label2 = label_['fd_type1'], label_['fd_type2']
    # sd_label1, sd_label2 = label_['sd_type1'], label_['sd_type2']

    # with open('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/水文气象要素pic/fd_type1_classeventbymxaarea_0309面积分两类.json') as f1:
    #     label_ = json.load(f1)
    # fd_label1, fd_label2, fd_label3 = label_['fd_type1_area1'], label_['fd_type1_area2'], label_['fd_type1_area3']
    #
    # with open('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/水文气象要素pic/sd_type1_classeventbymxaarea_0309面积分两类.json') as f2:
    #     label_2 = json.load(f2)
    # sd_label1, sd_label2, sd_label3 = label_2['fd_type1_area1'], label_2['fd_type1_area2'], label_2['fd_type1_area3']
    fd_label1, sd_label1 = [26330], [14432]

    ds = xr.open_dataset(r'/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/Volumetric_soil_water_top1m/1979_per_alltime.nc')
    sm_ = ds['sm'].values

    u_ = xr.open_dataset()
    v_ = xr.open_dataset()
    hgt_ = xr.open_dataset()
    q_ = xr.open_dataset()
    omega_ = xr.open_dataset()
    tem_ = xr.open_dataset()

    fd_hasrecover_label1 = deter_has_recoverstage(fd_label1,fd_df, 1, sm_ds=sm_, dought_type=1)
    _, _, fd_early3 = gather_event_date_bymn(fd_hasrecover_label1, fd_df, 3, 4,9, sm_ds=sm_, dought_type=1)
    _, fd_early2, _ = gather_event_date_bymn(fd_label1, fd_df, 2, 4, 9, sm_ds=sm_, dought_type=1)
    fd_early1, _, _ = gather_event_date_bymn(fd_label1, fd_df, 1, 4, 9, sm_ds=sm_, dought_type=1)
    fd_datel = fd_early1[fd_label1[0]] + fd_early2[fd_label1[0]] + fd_early3[fd_label1[0]]
    print(len(fd_datel)/5)

    fig11, ax11 = plt.subplots(3, 3, figsize=(20, 16),subplot_kw={'projection': ccr.PlateCarree()})  # , constrained_layout=True
    #ax11[1, 1].axis('off'), ax11[1, 0].axis('off'), ax11_3 = fig11.add_axes([0.27, 0.08, 0.45, 0.42], projection=ccr.PlateCarree())
    fig12, ax12 = plt.subplots(3, 3, figsize=(20, 16))
    fig12_1, ax12_1 = plt.subplots(3, 3, figsize=(20, 16))
    fig13, ax13 = plt.subplots(3, 3, figsize=(20, 16),subplot_kw={'projection': ccr.PlateCarree()})
    title_l = ['T-3', 'T-2', 'T-1', 'T', 'T+1', 'T+2', 'T+3', 'T+4', 'T+5']
    for ti in range(int(len(fd_datel)/5)):
        ri, ci = ti % 3, ti // 3
        fd_uwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti*5:(ti+1)*5], '/data1/data/ERA5-daily/pressure_levels/uwnd','era5.uwnd.%04d%02d%02d.nc','u','u')
        fd_vwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti*5:(ti+1)*5], '/data1/data/ERA5-daily/pressure_levels/vwnd','era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
        fd_hgt_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti*5:(ti+1)*5], '/data1/data/ERA5-daily/pressure_levels/hgt','era5.hgt.%04d%02d%02d.nc', 'z', 'z')
        fd_q_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti*5:(ti+1)*5], '/data1/data/ERA5-daily/pressure_levels/shum','era5.shum.%04d%02d%02d.nc', 'q', 'q')
        fd_omega_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti*5:(ti+1)*5], '/data1/data/ERA5-daily/pressure_levels/omega','era5.omega.%04d%02d%02d.nc', 'w', 'w')
        fd_tem_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti*5:(ti+1)*5],'/data1/data/ERA5-daily/pressure_levels/temp','era5.temp.%04d%02d%02d.nc', 't', 't')

        #fd_totaluq_mean_arr1, fd_totalvq_mean_arr1, fd_totalq_mean_arr1 = calc_watervapor_delayed(fd_uwind_arr1, fd_vwind_arr1, fd_q_arr1)
        delayed_wp_fd_ = calc_watervapor1(fd_uwind_mean_arr1, fd_vwind_mean_arr1, fd_q_mean_arr1).compute()
        fd_totaluq_mean_arr1, fd_totalvq_mean_arr1, fd_totalq_mean_arr1 = delayed_wp_fd_[0], delayed_wp_fd_[1], delayed_wp_fd_[2]

        fd_vertical_velocity_mean_arr1 = change_omega_units_single(fd_omega_mean_arr1,fd_tem_mean_arr1)

        print('全事件原值环流')
        print(np.nanmax((fd_hgt_mean_arr1/(10*cons.g))[5,:,:]), np.nanmin((fd_hgt_mean_arr1/(10*cons.g))[5, :,:]))
        print(np.nanmax(fd_totalq_mean_arr1),np.nanmin(fd_totalq_mean_arr1))
        print(np.nanmax(fd_omega_mean_arr1),np.nanmin(fd_omega_mean_arr1))
    #    print(np.nanmax(fd_vertical_velocity_mean_arr1),np.nanmin(fd_vertical_velocity_mean_arr1))
    #    print(fd_vertical_velocity_mean_arr1)
    #    print(fd_vertical_velocity_mean_arr1.shape)

        hgt_color_list = ['#069af3','#04d9ff','#6dedfd','#c6fcff','#ffd8b1','#ffb16d','#f97306','#ff5b00']#,'#ffffff'
        hgt_color_cmap = mcolors.LinearSegmentedColormap.from_list('cmap_hgt850', hgt_color_list)
        hgt_850 = draw_wind_hgt_field(fd_uwind_mean_arr1[2, :, :], fd_vwind_mean_arr1[2, :, :], (fd_hgt_mean_arr1/(10*cons.g))[2, :, :],fig11, ax11[ri,ci], np.arange(139, 156, 2), hgt_color_cmap, 180, 10, title_l[ti],[0.48,0.68,0.02,0.27], 1)
        #hgt_500 = draw_wind_hgt_field(fd_uwind_mean_arr1[5, :, :], fd_vwind_mean_arr1[5, :, :], (fd_hgt_mean_arr1/(10*cons.g))[5, :, :],fig11, ax11[0, 1], np.arange(560, 591, 3), hgt_color_cmap, 200, 10, '(b)uv500&hgt500', [0.9,0.68,0.02,0.27])
        #hgt_200 = draw_wind_hgt_field(fd_uwind_mean_arr1[9, :, :], fd_vwind_mean_arr1[9, :, :], (fd_hgt_mean_arr1/(10*cons.g))[9, :, :],fig11, ax11_3, np.arange(1192, 1257, 5), hgt_color_cmap, 250, 20, '(c)uv200&hgt200', [0.7,0.15,0.02,0.27])


        # plt.tight_layout()
        # # 注意：这里不能用 tight_layout，它会自动调整
        # #plt.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.1)
        # fig11.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/一类骤旱_格点over16_恢复发风场及位势高度原值_生长季0313_更换onset节点.jpg', dpi=300)
        # plt.close()

        fd_omega_vwind = draw_wnd_omega_arr2(fd_vwind_mean_arr1, fd_omega_mean_arr1, fd_vertical_velocity_mean_arr1, [lati for lati in np.arange(10,50.1,0.25)],
                                             np.arange(-20,21,4), fig12, ax12[ri,ci], 50, 2, title_l[ti])

        fd_omega_uwind = draw_wnd_omega_arr2(fd_uwind_mean_arr1, fd_omega_mean_arr1, fd_vertical_velocity_mean_arr1,[loni for loni in np.arange(80, 120.1, 0.25)],
                                             np.arange(-20, 21, 4), fig12, ax12_1[ri,ci], 50, 2, title_l[ti])

        # plt.tight_layout()
        # fig12.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/一类骤旱_格点over16_恢复发经纬向风及垂直速度原值_生长季0313_更换onset节点.jpg',dpi=300)
        # plt.close()

        fd_wp = draw_watervapor_field(fd_totaluq_mean_arr1.reshape(241,321), fd_totalvq_mean_arr1.reshape(241,321), fd_totalq_mean_arr1.reshape(241,321), fig13, ax13[ri,ci], np.arange(-40,41,10),100,5, title_l[ti])
        # plt.tight_layout(rect = [0.05,0.05,0.95,0.95])
        # fig13.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/一类骤旱_格点over16_恢复水汽场原值_生长季0313_更换onset节点.jpg', dpi=300)
        # plt.close()

    fig11.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig11.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/典型事件环流/高能量型/一类骤旱_格点over16_恢复发风场及位势高度原值_生长季0313_更换onset节点.jpg', dpi=300)
    plt.close(fig11)

    fig12.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig12.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/典型事件环流/高能量型/一类骤旱_格点over16_恢复经向风及垂直速度_生长季0313_更换onset节点.jpg',
        dpi=300)
    plt.close(fig12)

    fig12_1.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig12_1.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/典型事件环流/高能量型/一类骤旱_格点over16_恢复纬向风及垂直速度_生长季0313_更换onset节点.jpg',
        dpi=300)
    plt.close(fig12_1)

    fig13.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig13.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/典型事件环流/高能量型/一类骤旱_格点over16_恢复水汽场原值_生长季0313_更换onset节点.jpg', dpi=300)
    plt.close(fig13)

    #与气候态距平
    fig21, ax21 = plt.subplots(3, 3, figsize=(20, 16), subplot_kw={'projection': ccr.PlateCarree()})  # , constrained_layout=True
    # ax11[1, 1].axis('off'), ax11[1, 0].axis('off'), ax11_3 = fig11.add_axes([0.27, 0.08, 0.45, 0.42], projection=ccr.PlateCarree())
    fig22, ax22 = plt.subplots(3, 3, figsize=(20, 16))
    fig22_1, ax22_1 = plt.subplots(3, 3, figsize=(20, 16))
    fig23, ax23 = plt.subplots(3, 3, figsize=(20, 16), subplot_kw={'projection': ccr.PlateCarree()})
    rowi = fd_df[fd_df['label'] == fd_label1[0]]
    start_, length_ = rowi['start_'].values[0], rowi['length'].values[0]
    process_pentad = [ pi % 73 for pi in range(start_ - 3, start_+length_)]
    for ti in range(int(len(fd_datel)/5)):
        ri, ci = ti % 3, ti // 3
        date_l = fd_datel[ti*5:(ti+1)*5]

        fd_uwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti * 5:(ti + 1) * 5],
                                                               '/data1/data/ERA5-daily/pressure_levels/uwnd',
                                                               'era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
        fd_vwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti * 5:(ti + 1) * 5],
                                                               '/data1/data/ERA5-daily/pressure_levels/vwnd',
                                                               'era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
        fd_hgt_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti * 5:(ti + 1) * 5],
                                                             '/data1/data/ERA5-daily/pressure_levels/hgt',
                                                             'era5.hgt.%04d%02d%02d.nc', 'z', 'z')
        fd_q_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti * 5:(ti + 1) * 5],
                                                           '/data1/data/ERA5-daily/pressure_levels/shum',
                                                           'era5.shum.%04d%02d%02d.nc', 'q', 'q')
        fd_omega_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti * 5:(ti + 1) * 5],
                                                               '/data1/data/ERA5-daily/pressure_levels/omega',
                                                               'era5.omega.%04d%02d%02d.nc', 'w', 'w')
        fd_tem_mean_arr1 = gather_eventdate_atomo_arr_dalyed(fd_datel[ti * 5:(ti + 1) * 5],
                                                             '/data1/data/ERA5-daily/pressure_levels/temp',
                                                             'era5.temp.%04d%02d%02d.nc', 't', 't')

        fd_vertical_velocity_mean_arr1 = change_omega_units_single(fd_omega_mean_arr1, fd_tem_mean_arr1)
        delayed_wp_fd_ = calc_watervapor1(fd_uwind_mean_arr1, fd_vwind_mean_arr1, fd_q_mean_arr1).compute()
        fd_totaluq_mean_arr1, fd_totalvq_mean_arr1, fd_totalq_mean_arr1 = delayed_wp_fd_[0], delayed_wp_fd_[1], delayed_wp_fd_[2]

        # _,uwind_date_yr_mean = get_single_atomo_data_update(*(0, fd_label1, date_l, '/data1/data/ERA5-daily/pressure_levels/uwnd', 'era5.uwnd.%04d%02d%02d.nc', 'u','u'))
        # _,vwind_date_yr_mean = get_single_atomo_data_update(*(0, fd_label1, date_l, '/data1/data/ERA5-daily/pressure_levels/vwnd', 'era5.vwnd.%04d%02d%02d.nc', 'v','v'))
        # _,hgt_date_yr_mean = get_single_atomo_data_update(*(0, fd_label1, date_l, '/data1/data/ERA5-daily/pressure_levels/hgt', 'era5.hgt.%04d%02d%02d.nc', 'z', 'z'))
        # _,q_date_yr_mean = get_single_atomo_data_update(*(0, fd_label1, date_l, '/data1/data/ERA5-daily/pressure_levels/shum', 'era5.shum.%04d%02d%02d.nc', 'q', 'q'))
        # _,omega_date_yr_mean = get_single_atomo_data_update(*(0, fd_label1, date_l, '/data1/data/ERA5-daily/pressure_levels/omega', 'era5.omega.%04d%02d%02d.nc', 'w','w'))
        # _,tem_date_yr_mean = get_single_atomo_data_update(*(0, fd_label1, date_l, '/data1/data/ERA5-daily/pressure_levels/temp','era5.temp.%04d%02d%02d.nc', 't', 't'))
        uwind_date_yr_mean = np.mean(u_[:,:,:,:,process_pentad[ti]], axis=3)
        vwind_date_yr_mean = np.mean(v_[:, :, :, :, process_pentad[ti]], axis=3)
        hgt_date_yr_mean = np.mean(hgt_[:, :, :, :, process_pentad[ti]], axis=3)
        q_date_yr_mean = np.mean(q_[:, :, :, :, process_pentad[ti]], axis=3)
        omega_date_yr_mean = np.mean(omega_[:, :, :, :, process_pentad[ti]], axis=3)
        tem_date_yr_mean = np.mean(tem_[:, :, :, :, process_pentad[ti]], axis=3)

        #totaluq_mean_yr_, totalvq_mean_yr_, totalq_mean_yr_ = calc_watervapor_delayed(uwind_allyr_, vwind_allyr_, q_allyr_)
        delayed_wp_yr_ = calc_watervapor1(uwind_date_yr_mean, vwind_date_yr_mean, q_date_yr_mean).compute()
        totaluq_mean_yr_, totalvq_mean_yr_, totalq_mean_yr_ = delayed_wp_yr_[0], delayed_wp_yr_[1], delayed_wp_yr_[2]

        vertical_velocity_mean_yr_ = change_omega_units_single(omega_date_yr_mean, tem_date_yr_mean)

        uwind_yr_delta_, vwind_yr_delta_, hgt_yr_delta_, omega_yr_delta_ = (fd_uwind_mean_arr1 - uwind_date_yr_mean), (fd_vwind_mean_arr1 - vwind_date_yr_mean), (fd_hgt_mean_arr1 - hgt_date_yr_mean), (fd_omega_mean_arr1 - omega_date_yr_mean)
        total_uq_yr_delta_, total_vq_yr_delta_, total_q_yr_delta_ = (fd_totaluq_mean_arr1 - totaluq_mean_yr_), (fd_totalvq_mean_arr1 - totalvq_mean_yr_), (fd_totalq_mean_arr1 - totalq_mean_yr_)
        vertical_velocity_yr_delta_ = fd_vertical_velocity_mean_arr1 - vertical_velocity_mean_yr_


        hgt_850_yrdelta = draw_wind_hgt_field(uwind_yr_delta_[2, :, :], vwind_yr_delta_[2, :, :], (hgt_yr_delta_ / (10 * cons.g))[2, :, :],fig21, ax21[ri,ci], np.arange(-5, 6, 1), hgt_color_cmap, 50, 5, title_l[ti],[0.48,0.58,0.02,0.27], 1)
    #hgt_500_yrdelta = draw_wind_hgt_field(uwind_yr_delta_[5, :, :], vwind_yr_delta_[5, :, :], (hgt_yr_delta_ / (10 * cons.g))[5, :, :],fig21, ax21[0, 1], np.arange(-5, 6, 1), hgt_color_cmap, 50, 5, '(b)uv500&hgt500', [0.92,0.58,0.02,0.27])
    #hgt_200_yrdelta = draw_wind_hgt_field(uwind_yr_delta_[9, :, :], vwind_yr_delta_[9, :, :], (hgt_yr_delta_ / (10 * cons.g))[9, :, :],fig21, ax21_3, np.arange(-5, 6, 1), hgt_color_cmap, 100, 5, '(c)uv200&hgt200', [0.7,0.15,0.02,0.27])


        omega_vwind_yrdelta = draw_wnd_omega_arr2(vwind_yr_delta_, omega_yr_delta_, vertical_velocity_yr_delta_,[lati for lati in np.arange(10, 50.1, 0.25)],
                                         np.arange(-5, 6, 1), fig22, ax22[ri, ci], 10, 1, title_l[ti])

        omega_uwind_yrdelta = draw_wnd_omega_arr2(uwind_yr_delta_, omega_yr_delta_, vertical_velocity_yr_delta_,[lati for lati in np.arange(80, 120.1, 0.25)],
                                         np.arange(-5, 6, 1), fig22, ax22_1[ri,ci], 20, 1, title_l[ti])

        wp_yrdelta = draw_watervapor_field(total_uq_yr_delta_.reshape(241, 321), total_vq_yr_delta_.reshape(241, 321),total_q_yr_delta_.reshape(241, 321), fig23, ax23[ri,ci], np.arange(-8, 9, 2),20,2,title_l[ti])

    fig21.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig21.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/典型事件环流/高能量型/一类骤旱_格点over16_恢复场及位势高度与气候态差值_9月.jpg',dpi=300)
    plt.close(fig21)
    fig22.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig22.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/典型事件环流/高能量型/一类骤旱_格点over16_恢复经向风及垂直速度与气候态差值_9月.jpg',dpi=300)
    plt.close(fig22)
    fig22_1.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig22_1.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/典型事件环流/高能量型/一类骤旱_格点over16_恢复纬向风及垂直速度与气候态差值_9月.jpg',dpi=300)
    plt.close(fig22_1)
    fig23.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    fig23.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/典型事件环流/高能量型/一类骤旱_格点over16_恢复水汽场与气候态差值_9月.jpg',dpi=300)
    plt.close(fig23)

    # #与缓旱差值
    # sd_hasrecover_label1 = deter_has_recoverstage(sd_label3, sd_df, 1)
    # _, _, sd_early1 = gather_event_date_bymn(sd_hasrecover_label1, sd_df, 3, 4,9, sm_ds=sm_, dought_type=0)
    # sd_early_date_l = seperate_eventdate(sd_early1, sd_hasrecover_label1)
    # print('缓旱日期')
    # print(sd_early_date_l)
    # # sd_uwind_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l, '/data1/data/ERA5-daily/pressure_levels/uwnd','era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
    # # sd_vwind_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l, '/data1/data/ERA5-daily/pressure_levels/vwnd','era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
    # # sd_hgt_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l, '/data1/data/ERA5-daily/pressure_levels/hgt','era5.hgt.%04d%02d%02d.nc', 'z', 'z')
    # # sd_q_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l, '/data1/data/ERA5-daily/pressure_levels/shum','era5.shum.%04d%02d%02d.nc', 'q', 'q')
    # # sd_omega_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l, '/data1/data/ERA5-daily/pressure_levels/omega','era5.omega.%04d%02d%02d.nc', 'w', 'w')
    # #
    # # sd_uwind_mean_arr1, sd_vwind_mean_arr1, sd_hgt_mean_arr1, sd_omega_mean_arr1, sd_q_mean_arr1 = np.mean(sd_uwind_arr1,axis=3).reshape((17, 241, 321)), np.mean(sd_vwind_arr1, axis=3).reshape((17, 241, 321)), np.mean(sd_hgt_arr1, axis=3).reshape((17, 241, 321)), np.mean(sd_omega_arr1, axis=3).reshape((17, 241, 321)), np.mean(sd_q_arr1, axis=3).reshape((17, 241, 321))
    #
    # sd_uwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l,'/data1/data/ERA5-daily/pressure_levels/uwnd','era5.uwnd.%04d%02d%02d.nc', 'u', 'u')
    # sd_vwind_mean_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l,'/data1/data/ERA5-daily/pressure_levels/vwnd','era5.vwnd.%04d%02d%02d.nc', 'v', 'v')
    # sd_hgt_mean_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l, '/data1/data/ERA5-daily/pressure_levels/hgt','era5.hgt.%04d%02d%02d.nc', 'z', 'z')
    # sd_q_mean_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l, '/data1/data/ERA5-daily/pressure_levels/shum','era5.shum.%04d%02d%02d.nc', 'q', 'q')
    # sd_omega_mean_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l,'/data1/data/ERA5-daily/pressure_levels/omega','era5.omega.%04d%02d%02d.nc', 'w', 'w')
    # sd_tem_mean_arr1 = gather_eventdate_atomo_arr_dalyed(sd_early_date_l, '/data1/data/ERA5-daily/pressure_levels/temp','era5.temp.%04d%02d%02d.nc', 't', 't')
    #
    # #sd_totaluq_mean_arr1, sd_totalvq_mean_arr1, sd_totalq_mean_arr1 = calc_watervapor_delayed(sd_uwind_arr1,sd_vwind_arr1, sd_q_arr1)
    # delayed_wp_sd_ = calc_watervapor1(sd_uwind_mean_arr1, sd_vwind_mean_arr1, sd_q_mean_arr1).compute()
    # sd_totaluq_mean_arr1, sd_totalvq_mean_arr1, sd_totalq_mean_arr1 = delayed_wp_sd_[0], delayed_wp_sd_[1], delayed_wp_sd_[2]
    #
    # sd_vertical_velocity_mean_arr1 = change_omega_units_single(sd_omega_mean_arr1, sd_tem_mean_arr1)
    #
    # uwind_sd_delta_, vwind_sd_delta_, hgt_sd_delta_, omega_sd_delta_ = (fd_uwind_mean_arr1 - sd_uwind_mean_arr1), (fd_vwind_mean_arr1 - sd_vwind_mean_arr1), (fd_hgt_mean_arr1 - sd_hgt_mean_arr1), (fd_omega_mean_arr1 - sd_omega_mean_arr1)
    # total_uq_sd_delta_, total_vq_sd_delta_, total_q_sd_delta_ = (fd_totaluq_mean_arr1 - sd_totaluq_mean_arr1), (fd_totalvq_mean_arr1 - sd_totalvq_mean_arr1), (fd_totalq_mean_arr1 - sd_totalq_mean_arr1)
    # vertical_velocity_sd_delta_ = fd_vertical_velocity_mean_arr1 - sd_vertical_velocity_mean_arr1
    #
    # print('缓旱差值环流')
    # print(np.nanmax((hgt_sd_delta_ / (10 * cons.g))[5, :, :]), np.nanmin((hgt_sd_delta_ / (10 * cons.g))[5, :, :]))
    # #print(np.nanmax(total_q_sd_delta_), np.nanmin(total_q_sd_delta_))
    # print(np.nanmax(omega_sd_delta_), np.nanmin(omega_sd_delta_))
    #
    # fig31, ax31 = plt.subplots(2, 2, figsize=(20, 16), subplot_kw={'projection': ccr.PlateCarree()})#, constrained_layout=True
    # ax31[1, 1].axis('off'), ax31[1, 0].axis('off')
    # ax31_3 = fig31.add_axes([0.27, 0.08, 0.45, 0.42], projection=ccr.PlateCarree())
    # # hgt_500_sddelta = draw_wind_hgt_field(uwind_sd_delta_[2, :, :], vwind_sd_delta_[2, :, :],omega_sd_delta_[3, :, :], fig3, ax3[0,0],np.arange(-0.2, 0.21, 0.05), 50,5,'(a)')#np.linspace(np.nanmin(omega_sd_delta_[3, :,: ]), np.nanmax(omega_sd_delta_[3, :,: ]), 5
    # # watervapor_sddelta = draw_watervapor_field(total_uq_sd_delta_.reshape(241, 321), total_vq_sd_delta_.reshape(241, 321), total_q_sd_delta_.reshape(241, 321), fig3, ax3[1,0], np.arange(-8, 9, 2),50,5,'(c)')
    # # omega_sddelta = draw_omega_shum(uwind_sd_delta_[9, :, :], vwind_sd_delta_[9, :, :],(hgt_sd_delta_ / (10 * cons.g))[5, :, :],fig3, ax3[0, 1], np.arange(-5, 6, 1),100,5, '(b)')
    #
    # hgt_850_sddelta = draw_wind_hgt_field(uwind_sd_delta_[2, :, :], vwind_sd_delta_[2, :, :], (hgt_sd_delta_ / (10 * cons.g))[2, :, :],fig31, ax31[0, 0], np.arange(-5, 6, 1), hgt_color_cmap, 100, 5,'(a)uv850&hgt850', [0.48,0.58,0.02,0.27], 1)
    # hgt_500_sddelta = draw_wind_hgt_field(uwind_sd_delta_[5, :, :], vwind_sd_delta_[5, :, :], (hgt_sd_delta_ / (10 * cons.g))[5, :, :],fig31, ax31[0, 1], np.arange(-5, 6, 1), hgt_color_cmap, 100, 5,'(b)uv500&hgt500', [0.92,0.58,0.02,0.27])
    # hgt_200_sddelta = draw_wind_hgt_field(uwind_sd_delta_[9, :, :], vwind_sd_delta_[9, :, :], (hgt_sd_delta_ / (10 * cons.g))[9, :, :],fig31, ax31_3, np.arange(-5, 6, 1), hgt_color_cmap, 150, 10, '(c)uv200&hgt200', [0.7,0.15,0.02,0.27])
    #
    # plt.tight_layout()
    # fig31.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/一类骤旱_格点over16_恢复风场及位势高度与缓旱差值_生长季0313_更换onset节点.jpg',dpi=300)
    # plt.close()
    #
    # fig32, ax32 = plt.subplots(1, 2, figsize=(20, 12))#, subplot_kw={'projection': ccr.PlateCarree()}
    # omega_vwind_sddelta = draw_wnd_omega_arr2(vwind_sd_delta_, omega_sd_delta_, vertical_velocity_sd_delta_,[lati for lati in np.arange(10, 50.1, 0.25)],
    #                                           np.arange(-5, 6, 1), fig32, ax32[0], 5, 1, '(a)omega&vwnd')
    #
    # omega_uwind_sddelta = draw_wnd_omega_arr2(uwind_sd_delta_, omega_sd_delta_, vertical_velocity_sd_delta_,[lati for lati in np.arange(80, 120.1, 0.25)],
    #                                           np.arange(-5, 6, 1), fig32, ax32[1], 5, 1, '(b)omega&uwnd')
    #
    # #plt.tight_layout()
    # fig32.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/一类骤旱_格点over16_恢复经纬向风及垂直速度与缓旱差值_生长季0313_更换onset节点.jpg',dpi=300)
    # plt.close()
    #
    # fig33, ax33 = plt.subplots(1, 1, figsize=(12, 8), subplot_kw={'projection': ccr.PlateCarree()})
    # wp_sddelta = draw_watervapor_field(total_uq_sd_delta_.reshape(241, 321), total_vq_sd_delta_.reshape(241, 321),total_q_sd_delta_.reshape(241, 321), fig33, ax33, np.arange(-8, 9, 2), 50, 5,'watervapor')
    # plt.tight_layout(rect = [0.05,0.05,0.95,0.95])
    # fig33.savefig('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/FD/pic/环流系统/一类骤旱_格点over16_恢复水汽场与缓旱差值_生长季0313_更换onset节点.jpg',dpi=300)
    # plt.close()
    

    end_ti = time.time()
    print(f'计算耗时：f{end_ti - start_ti:.2f}')
