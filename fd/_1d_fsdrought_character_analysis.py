# -*- coding:utf-8 -*-
import pandas as pd
import numpy as np
import ast
from scipy.stats import linregress, pearsonr
import xarray as xr
import geopandas as gpd
import cartopy.crs as ccrs
from scipy.interpolate import Rbf
import matplotlib.pyplot as plt
import cartopy.feature as cf
from sklearn.preprocessing import MinMaxScaler
import json
import rioxarray
import matplotlib
matplotlib.use('TkAgg')

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']


def cal_fd_character_peryr(group1):
    # yr_l = [_ for _ in range(1979,2024)]
    if not group1['fd.start'].isna().all():
        start_value,end_value,onset_v_value,length_value,severity_value = ast.literal_eval(group1['fd.start'].values[0]), ast.literal_eval(group1['fd.end'].values[0]), \
                                                                          ast.literal_eval(group1['fd.onset_v'].values[0]), ast.literal_eval(group1['fd.length'].values[0]), ast.literal_eval(group1['fd.severity'].values[0])
        freq_l, onset_v_l, length_l, severity_l = np.zeros(45),np.zeros(45),np.zeros(45),np.zeros(45)#[0]*45, [0]*45, [0]*45, [0]*45
        for indi, (stari, endi) in enumerate(zip(start_value, end_value)):
            start_yri, end_yri = stari // 73 + 1979, endi // 73 + 1979
            #print(start_yri)
            freq_l[(start_yri-1979) : (end_yri-1979)+1] += 1
            onset_v_l[(start_yri-1979) : (end_yri-1979)+1] += onset_v_value[indi]
            length_l[(start_yri - 1979): (end_yri - 1979) + 1] += length_value[indi]
            severity_l[(start_yri - 1979): (end_yri - 1979) + 1] += severity_value[indi]

        onset_v_arr1 = onset_v_l / freq_l
        length_arr1 = length_l / freq_l
        severity_arr1 = severity_l / freq_l
        return pd.DataFrame({'length_peryr': length_arr1, 'onset_v_peryr': onset_v_arr1, 'severity_peryr': severity_arr1,'freq_peryr': freq_l})
    else:
        onset_v_arr1 = np.nan
        length_arr1 = np.nan
        severity_arr1 = np.nan
        freq_l = np.zeros(45)
        return pd.DataFrame({'length_peryr': length_arr1, 'onset_v_peryr': onset_v_arr1, 'severity_peryr': severity_arr1,'freq_peryr': freq_l})


def cal_sd_character_peryr(group1):
    # yr_l = [_ for _ in range(1979,2024)]
    if not group1['sd.start'].isna().all():
        start_value,end_value,length_value,severity_value = ast.literal_eval(group1['sd.start'].values[0]), ast.literal_eval(group1['sd.end'].values[0]), \
                                                                          ast.literal_eval(group1['sd.length'].values[0]), ast.literal_eval(group1['sd.severity'].values[0])
        freq_l, onset_v_l, length_l, severity_l = np.zeros(45),np.zeros(45),np.zeros(45),np.zeros(45)#[0]*45, [0]*45, [0]*45, [0]*45
        for indi, (stari, endi) in enumerate(zip(start_value, end_value)):
            start_yri, end_yri = stari // 73 + 1979, endi // 73 + 1979
            #print(start_yri)
            freq_l[(start_yri-1979) : (end_yri-1979)+1] += 1
            #onset_v_l[(start_yri-1979) : (end_yri-1979)+1] += onset_v_value[indi]
            length_l[(start_yri - 1979): (end_yri - 1979) + 1] += length_value[indi]
            severity_l[(start_yri - 1979): (end_yri - 1979) + 1] += severity_value[indi]

        #onset_v_arr1 = onset_v_l / freq_l
        length_arr1 = length_l / freq_l
        severity_arr1 = severity_l / freq_l
        return pd.DataFrame({'length_peryr': length_arr1,  'severity_peryr': severity_arr1,'freq_peryr': freq_l})
    else:
        #onset_v_arr1 = np.nan
        length_arr1 = np.nan
        severity_arr1 = np.nan
        freq_l = np.zeros(45)
        return pd.DataFrame({'length_peryr': length_arr1,  'severity_peryr': severity_arr1,'freq_peryr': freq_l})



def cal_character_trend(group2):
    trend_l,p_l = [],[]
    for col_na in ['length_peryr','severity_peryr','onset_v_peryr','freq_peryr']:#'onset_v_peryr',
        if col_na == 'freq_peryr':
            if group2[col_na].isna().any():
                trend_l.append(0), p_l.append(0)
            else:
                trend_,_, _, p_, _ = linregress(np.arange(1979, 2024),group2[col_na].values)#np.array([_ for _ in range(1979, 2024)]).reshape(1,-1)
                trend_l.append(trend_), p_l.append(p_)
        else:
            # if group2[col_na].isna().any():
            #     trend_l.append(np.nan), p_l.append(np.nan)
            # else:
            #     trend_,_, _, p_, _ = linregress(np.arange(1979, 2024) ,group2[col_na].values)#np.array([_ for _ in range(1979, 2024)]).reshape(1,-1)
            #     trend_l.append(trend_), p_l.append(p_)
            if not group2[col_na].isna().all():
                mask_ = ~np.isnan(group2[col_na])
                trend_,_, _, p_, _ = linregress(np.arange(1979, 2024)[mask_] ,group2[col_na][mask_])#np.array([_ for _ in range(1979, 2024)]).reshape(1,-1)
                trend_l.append(trend_), p_l.append(p_)
            else:
                trend_l.append(np.nan), p_l.append(np.nan)
    return pd.Series({'length_param':trend_l[0],'length_p':p_l[0], 'severity_param':trend_l[1],'severity_p':p_l[1],'onset_v_param':trend_l[2],'onset_v_p':p_l[2], 'freq_param':trend_l[3],'freq_p':p_l[3]})#'onset_v_param':trend_l[1],'onset_v_p':p_l[1],


def _get_1d_variable_(group3, ds, sm_):
    key_ = list(ds.data_vars.keys())[0]
    lati, loni = group3.name
    if not group3['sd.start'].isna().all():
        time1, time2 = ast.literal_eval(group3['sd.start'].values[0]), ast.literal_eval(group3['sd.end'].values[0])

        all_time_l = []
        all_time = ds['time'].values
        time_mask = np.zeros(3285, dtype=bool)
        for (t1i, t2i) in zip(time1, time2):
            #time_mask = time_mask | ((all_time >= t1i) & (all_time < t2i))
            sm_arr_ = sm_['sm'].sel(lat=lati, lon=loni, time=slice(t1i, t2i)).values
            sm_min_indi = np.argmin(sm_arr_)#爆发阶段
            #t1i_reminder, onsetendi_reminder = t1i % 73, (t1i+sm_min_indi) % 73
            #if 18 <= t1i_reminder <= 54 and  18 <= onsetendi_reminder <= 54 and 0<= onsetendi_reminder - t1i_reminder <= 36:
            all_time_l.extend(range(t1i,t1i+sm_min_indi+1))
        #lati,loni = group3.index.get_level_values('lat').iloc[0], group3.index.get_level_values('lon').iloc[0]
        da_arr_ = ds[key_].sel(lat=lati,lon=loni,time=all_time_l).values
        da_arr_l = [dai for dai in da_arr_]
        return da_arr_l, key_
    else:
        return np.nan, key_

def _1d_variable_assembly(group3, ds_L, sm_):
    dic_ = {}
    for dsi in ds_L:
        dai_l, keyi_ = _get_1d_variable_(group3, dsi, sm_)
        if np.isnan(dai_l).all():
            dic_[keyi_] = None
        else:
            dic_[keyi_] = dai_l
    #print(dic_)
    return pd.DataFrame([dic_])


def cal_variable_pearson(group3):
    corr_l,p_l = [],[]
    for col_na in group3.columns[2:]:#'onset_v_peryr',
        # cleaned_data = ' '.join(ast.literal_eval(clean_sm_.values[col_na]).split())  # 移除多余空格和换行符
        # array_ = np.fromstring(cleaned_data, sep=' ')
        clean_sm_, clean_var_ = group3[group3.columns[2]].dropna(), group3[col_na].dropna()
        #clean_sm_1, clean_var_1 = ast.literal_eval(clean_sm_.values[0]), ast.literal_eval(clean_var_.values[0])
        #array_sm, array_var_ = np.fromstring(clean_sm_1,sep=' '), np.fromstring(clean_var_1,sep=' ')
        if not clean_sm_.empty and len(ast.literal_eval(clean_sm_.values[0])) >= 2:
            corr_, p_ = pearsonr(ast.literal_eval(clean_sm_.values[0]), ast.literal_eval(clean_var_.values[0]))
            corr_l.append(corr_), p_l.append(p_)
        else:
            corr_l.append(np.nan), p_l.append(np.nan)
    return pd.Series({'corr_':corr_l,'p_':p_l})


def sum_distribution_draw(shp_path1,shp_path2,df,val_l,p_l, shp_file, fig, ax, norm, lev, cb_pi,t, color1,f1):
    shp1 = gpd.read_file(shp_path1)
    shp2 = gpd.read_file(shp_path2)
    shp3 = gpd.read_file(shp_file)
    # if shp3.crs != "EPSG:4326":
    #     shp3 = shp3.to_crs(epsg=4326)
    #df = pd.read_csv(file_path,index_col=0,header=0)
    #print(df)
    # df = df.groupby(['lat','lon'],as_index=False)[var_l[0]].sum()
    # print(df)

    # lat_val,lon_val = np.unique(df['lat']),np.unique(df['lon'])
    # lat1,lon1 = np.meshgrid(lat_val,lon_val)
    val_array = pd.to_numeric(val_l, errors='coerce')  # 无法转换的变为np.nan
    mask1 = ~np.isnan(val_array)#df[var_l[0]].values
    filter_lat,filter_lon,filter_val = df['lat'].values[mask1],df['lon'].values[mask1],val_array[mask1]
    print(filter_val)
    #print(filter_lat,filter_lon,filter_val)
    lat_inter,lon_inter = np.linspace(df['lat'].values.min(),df['lat'].values.max(),200),np.linspace(df['lon'].values.min(),df['lon'].values.max(),200)
    lons,lats = np.meshgrid(lon_inter,lat_inter)
    lon2,lat2 = np.meshgrid(np.unique(df['lon'].values),np.unique(df['lat'].values))
    n = np.zeros((len(np.unique(df['lon'].values)),len(np.unique(df['lat'].values))))

    rbf2 = Rbf(filter_lon, filter_lat, filter_val, function='multiquadric', smooth=0.05)
    z2 = rbf2(lons, lats)
    #标准化
    s_ = MinMaxScaler()
    normalized_z2 = s_.fit_transform(z2)
    print(np.max(normalized_z2), np.min(normalized_z2))
    z2_da = xr.DataArray(z2, coords=[lat_inter, lon_inter], dims=['lat', 'lon'])
    z2_da = z2_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
    z2_da = z2_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
    #geometries = shp3.geometry.values
    z2_clip = z2_da.rio.clip(shp3.geometry.values, shp3.crs, drop=True)
    #print(z2_clip.values.max(),z2_clip.values.min())
    lat_clip,lon_clip = z2_clip['lat'].values,z2_clip['lon'].values
    lon1,lat1 = np.meshgrid(lon_clip,lat_clip)

    #fig,ax = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([88, 114, 22, 38],crs=ccrs.PlateCarree())#20 85 40 115
    ax.set_xticks(np.arange(90, 115, 5))
    ax.set_xticklabels(['90°E', '95°E', '100°E', '105°E', '110°E'], fontname='Times New Roman', fontsize=16)
    ax.set_yticks(np.arange(25, 39, 5))
    ax.set_yticklabels(['25°N', '30°N', '35°N'],fontname='Times New Roman',fontsize=16)
    #norm = matplotlib.colors.Normalize(vmin=0, vmax=10)  # 设置colorbar显示的最大最小
    # vmin,vmax = 0,200


    ac = ax.contourf(lon1,lat1,z2_clip,norm=norm,cmap=color1,levels=lev, extend='both', transform=ccrs.PlateCarree(),zorder=3)#np.arange(0,21,4)  20,81,10 levels=np.arange(0,21,4)   RdYlGn_r  np.concatenate((np.arange(0,30,5),np.arange(30,300,20)))  [0,2,4,6,8,10] np.arange(0,20,5)
#lon2,lat2,n  [0,2,4,6,8,10]  'Spectral_r'
    if f1 == 1:
        p_array = pd.to_numeric(p_l, errors='coerce')
        filter_val3 = p_array[mask1]
        rbf3 = Rbf(filter_lon, filter_lat, filter_val3, function='multiquadric', smooth=0.05)
        z3 = rbf3(lons, lats)
        z3_da = xr.DataArray(z3, coords=[lat_inter, lon_inter], dims=['lat', 'lon'])
        z3_da = z3_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
        z3_da = z3_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
        # geometries = shp3.geometry.values
        z3_clip = z3_da.rio.clip(shp3.geometry.values, shp3.crs, drop=True)
        ax.contourf(lon1, lat1, z3_clip, levels=[0,0.1], transform=ccrs.PlateCarree(), colors='none',hatches=['....'], linewidths=0.6,zorder=5)

    shp1_feature = cf.ShapelyFeature(shp1.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=1)
    ax.add_feature(shp1_feature)
    shp2_feature = cf.ShapelyFeature(shp2.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none',zorder=0)
    ax.add_feature(shp2_feature)
    shp3_feature = cf.ShapelyFeature(shp3.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=6)
    ax.add_feature(shp3_feature)

    cb_pos = fig.add_axes(cb_pi)#[0.15, 0.05, 0.7, 0.02]
    cb = plt.colorbar(ac, cax=cb_pos, orientation='vertical', shrink=0.75, aspect=20, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=16)
    ax.set_title(t,loc='left', fontsize=20)




if __name__ == '__main__':
    fd_1d = pd.read_csv(r'D:\yilw\FD\file_re\drought_event_protype\fd_1979_6.csv', index_col=0)
    sd_1d = pd.read_csv(r'D:\yilw\FD\file_re\drought_event_protype\sd_1979_5.csv', index_col=0)

    sm_ = xr.open_dataset(r'D:\yilw\FD\data_\sm_3285.nc')  # 画evolve得用percent   sm_3285  1979_per_alltime  sm_scaler_3285
    w10_ = xr.open_dataset(r'D:\yilw\FD\data_\wind10_speed_3285.nc')
    pev_ = xr.open_dataset(r'D:\yilw\FD\data_\pev_new_3285.nc')
    e_ = xr.open_dataset(r'D:\yilw\FD\data_\minus_e_new_3285.nc')
    ssr_ = xr.open_dataset(r'D:\yilw\FD\data_\ssr_3285.nc')
    q_ = xr.open_dataset(r'D:\yilw\FD\data_\q_3285.nc')
    lats, lons = sm_.coords['lat'].values, sm_.coords['lon'].values
    pre_ = xr.open_dataset(r'D:\yilw\FD\data_\tp_3285_0107.nc')
    tem_ = xr.open_dataset(r'D:\yilw\FD\data_\t2m_3285.nc')
    wp_ = xr.open_dataset(r'D:\yilw\FD\data_\wp_3285.nc')
    ds_L = [sm_, pre_, tem_, e_, w10_, ssr_]


    # fd_1d_peryr = fd_1d.groupby(['lat','lon']).apply(lambda groupi: cal_fd_character_peryr(groupi)).reset_index()
    # print(fd_1d_peryr)
    # fd_1d_trend = fd_1d_peryr.groupby(['lat','lon']).apply(lambda group: cal_character_trend(group)).reset_index()
    # print(fd_1d_trend)
    # fd_1d_trend.to_csv(r'D:\yilw\FD\1d_fd_character_trend0214.csv')

    # fd_1d_var_ = sd_1d.groupby(['lat','lon']).apply(lambda group: _1d_variable_assembly(group,ds_L, sm_)).reset_index()
    # print(fd_1d_var_)
    # fd_1d_var_.to_csv(r'D:\yilw\FD\1d_sd_var_val0107_alloriginalval_onset.csv')#生长季+onset
    # fd_1d_var_ = pd.read_csv(r'D:\yilw\FD\1d_sd_var_val0107_alloriginalval_onset.csv', index_col=0)
    #
    # fd_1d_var_.drop('level_2', axis=1, inplace=True)
    # fd_1d_var_corr_ = fd_1d_var_.groupby(['lat','lon']).apply(lambda group: cal_variable_pearson(group)).reset_index()
    # print(fd_1d_var_corr_)
    # fd_1d_var_corr_.to_csv(r'D:\yilw\FD\1d_sd_var_corr0107_alloriginalval_onset.csv')

    # 一维事件要素趋势
    fd_1d_var_corr_ = pd.read_csv(r'D:\yilw\FD\1维_fsd_水文气象要素\1d_fd_var_corr0107_alloriginalval_growingseason_onset.csv', index_col=0)
    sd_1d_var_corr_ = pd.read_csv(r'D:\yilw\FD\1维_fsd_水文气象要素\1d_sd_var_corr0107_alloriginalval_growingseason_onset.csv', index_col=0)
    fd_corr_l1, fd_p_l1 = [json.loads(x.replace("'", '"').replace('nan', 'null'))[2] if (
                pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_corr_['corr_'].values], \
        [json.loads(x.replace("'", '"').replace('nan', 'null'))[2] if (
                    pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_corr_['p_'].values]

    fd_corr_l2, fd_p_l2 = [json.loads(x.replace("'", '"').replace('nan', 'null'))[4] if (
            pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_corr_['corr_'].values], \
        [json.loads(x.replace("'", '"').replace('nan', 'null'))[4] if (
                pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_corr_['p_'].values]

    fd_corr_l3, fd_p_l3 = [json.loads(x.replace("'", '"').replace('nan', 'null'))[5] if (
            pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_corr_['corr_'].values], \
        [json.loads(x.replace("'", '"').replace('nan', 'null'))[5] if (
                pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_corr_['p_'].values]

    # a = 0
    # fd_p_arr = pd.to_numeric(fd_p_l, errors='coerce')
    # for x in fd_p_arr:
    #     if x <= 0.1:
    #         a += 1
    # print(a)

    sd_corr_l1, sd_p_l1 = [json.loads(x.replace("'", '"').replace('nan', 'null'))[2] if (
                pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_corr_['corr_'].values], \
        [json.loads(x.replace("'", '"').replace('nan', 'null'))[2] if (
                    pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_corr_['p_'].values]

    sd_corr_l2, sd_p_l2 = [json.loads(x.replace("'", '"').replace('nan', 'null'))[4] if (
            pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_corr_['corr_'].values], \
        [json.loads(x.replace("'", '"').replace('nan', 'null'))[4] if (
                pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_corr_['p_'].values]

    sd_corr_l3, sd_p_l3 = [json.loads(x.replace("'", '"').replace('nan', 'null'))[5] if (
            pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_corr_['corr_'].values], \
        [json.loads(x.replace("'", '"').replace('nan', 'null'))[5] if (
                pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_corr_['p_'].values]

    shp1_path = r'D:\yilw\FD\data_\Ytz_upper\Ytz_up.shp'
    shp2_path = r'D:\yilw\FD\data_\China_shp\province_shp\province.shp'
    shp_file = r'D:\yilw\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\polygon_clip.shp'
    shp_file1 = r'D:\yilw\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp'

    # fig1, ax1 = plt.subplots(3, 2, figsize=((15, 12)), subplot_kw={'projection': ccrs.PlateCarree()})
    # normi, li, cb_pi = matplotlib.colors.Normalize(vmin=-1, vmax=1), np.arange(-1, 1.1, 0.2), [0.92, 0.15, 0.015, 0.7]
    # sum_distribution_draw(shp1_path, shp2_path, fd_1d_var_corr_, fd_corr_l1, fd_p_l1, shp_file1, fig1, ax1[0,0], normi, li,
    #                       cb_pi, '(a)骤旱—土壤湿度&温度', 'coolwarm', 1)
    # sum_distribution_draw(shp1_path, shp2_path, sd_1d_var_corr_, sd_corr_l1, sd_p_l1, shp_file1, fig1, ax1[0,1], normi, li,
    #                       cb_pi, '(b)缓旱—土壤湿度&温度', 'coolwarm', 1)
    # sum_distribution_draw(shp1_path, shp2_path, fd_1d_var_corr_, fd_corr_l2, fd_p_l2, shp_file1, fig1, ax1[1,0], normi,li,
    #                       cb_pi, '(c)骤旱—土壤湿度&风速', 'coolwarm', 1)
    # sum_distribution_draw(shp1_path, shp2_path, sd_1d_var_corr_, sd_corr_l2, sd_p_l2, shp_file1, fig1, ax1[1,1], normi,li,
    #                       cb_pi, '(d)缓旱—土壤湿度&风速', 'coolwarm', 1)
    # sum_distribution_draw(shp1_path, shp2_path, fd_1d_var_corr_, fd_corr_l3, fd_p_l3, shp_file1, fig1, ax1[2, 0], normi,li,
    #                       cb_pi, '(e)骤旱—土壤湿度&净太阳辐射量', 'coolwarm', 1)
    # sum_distribution_draw(shp1_path, shp2_path, sd_1d_var_corr_, sd_corr_l3, sd_p_l3, shp_file1, fig1, ax1[2, 1], normi,li,
    #                       cb_pi, '(f)缓旱—土壤湿度&净太阳辐射量', 'coolwarm', 1)
    #
    # plt.tight_layout(rect=[0, 0, 0.95, 1])
    # plt.savefig(r'D:\yilw\FD\pic\干旱特征\1d_fsd_tem&ws&ssr_corr_trend_alloriginalval_growingseason_onset_0215.jpg', dpi=300)
    # plt.show()



    # # 一维事件要素值分布
    # fd_1d_var_val_ = pd.read_csv(r'D:\yilw\FD\1维_fsd_水文气象要素\1d_fd_var_val0107_allpercentile_growingseason_onset.csv', index_col=0)
    # sd_1d_var_val_ = pd.read_csv(r'D:\yilw\FD\1维_fsd_水文气象要素\1d_sd_var_val0107_allpercentile_growingseason_onset.csv', index_col=0)
    #
    #
    # fd_pre_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_val_['tp'].values]
    # fd_tem_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_val_['t2m'].values]
    # fd_e_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_val_['e_new'].values]
    # fd_wsp_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_val_['wind10_speed'].values]
    # fd_ssr_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in fd_1d_var_val_['ssr'].values]
    #
    # # a = 0
    # # fd_p_arr = pd.to_numeric(fd_p_l, errors='coerce')
    # # for x in fd_p_arr:
    # #     if x <= 0.1:
    # #         a += 1
    # # print(a)
    #
    # sd_pre_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_val_['tp'].values]#[json.loads(x.replace("'", '"').replace('nan', 'null')) if (
    #         #pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_val_['tp'].values]
    # sd_tem_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_val_['t2m'].values]
    # sd_e_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_val_['e_new'].values]
    # sd_wsp_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_val_['wind10_speed'].values]
    # sd_ssr_l1 = [np.nanmean(json.loads(x.replace("'", '"').replace('nan', 'null'))) if (
    #         pd.notna(x) and x != '' and x.lower() != 'nan') else np.nan for x in sd_1d_var_val_['ssr'].values]
    #
    #
    # print(np.nanmin(sd_tem_l1), np.nanmax(sd_tem_l1), np.nanmin(fd_tem_l1), np.nanmax(fd_tem_l1))
    # print(np.nanmin(np.array(sd_ssr_l1)/86400), np.nanmax(np.array(sd_ssr_l1)/86400), np.nanmin(np.array(fd_ssr_l1)/86400), np.nanmax(np.array(fd_ssr_l1)/86400))
    # print(np.nanmin(sd_wsp_l1), np.nanmax(sd_wsp_l1), np.nanmin(fd_wsp_l1), np.nanmax(fd_wsp_l1))
    # print(np.nanmin(sd_pre_l1), np.nanmax(sd_pre_l1), np.nanmin(fd_pre_l1), np.nanmax(fd_pre_l1))
    # print(np.nanmin(sd_e_l1), np.nanmax(sd_e_l1), np.nanmin(fd_e_l1), np.nanmax(fd_e_l1))
    #
    #
    # shp1_path = r'D:\yilw\FD\data_\Ytz_upper\Ytz_up.shp'
    # shp2_path = r'D:\yilw\FD\data_\China_shp\province_shp\province.shp'
    # shp_file = r'D:\yilw\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\polygon_clip.shp'
    # shp_file1 = r'D:\yilw\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp'
    #
    # fig1, ax1 = plt.subplots(3, 2, figsize=((15, 15)), subplot_kw={'projection': ccrs.PlateCarree()})
    # normi, li, cb_pi = matplotlib.colors.Normalize(vmin=0, vmax=30), np.arange(0, 30.1, 3), [0.92, 0.72, 0.015, 0.22]
    # normi2, li2, cb_pi2 = matplotlib.colors.Normalize(vmin=0, vmax=3), np.arange(0, 3.1, 0.5), [0.92, 0.39, 0.015, 0.22]
    # normi3, li3, cb_pi3 = matplotlib.colors.Normalize(vmin=100, vmax=250), np.arange(100, 251, 25), [0.92, 0.06, 0.015, 0.22]
    # normi4, li4, cb_pi4 = matplotlib.colors.Normalize(vmin=0, vmax=100), np.arange(0, 101, 10), [0.92, 0.1, 0.015,0.67]
    # sum_distribution_draw(shp1_path, shp2_path, fd_1d_var_val_, np.array(fd_tem_l1), fd_pre_l1, shp_file1, fig1, ax1[0,0], normi4, li4,
    #                       cb_pi4, '(a)骤旱—温度', 'coolwarm',0)#真值：RdYlGn_r
    # sum_distribution_draw(shp1_path, shp2_path, sd_1d_var_val_, np.array(sd_tem_l1), sd_pre_l1, shp_file1, fig1, ax1[0,1], normi4, li4,
    #                       cb_pi4, '(b)缓旱—温度', 'coolwarm',0)
    # sum_distribution_draw(shp1_path, shp2_path, fd_1d_var_val_, np.array(fd_wsp_l1), fd_e_l1, shp_file1, fig1, ax1[1,0], normi4, li4,
    #                       cb_pi4, '(c)骤旱—风速', 'coolwarm', 0)
    # sum_distribution_draw(shp1_path, shp2_path, sd_1d_var_val_, np.array(sd_wsp_l1), sd_e_l1, shp_file1, fig1, ax1[1,1], normi4, li4,
    #                       cb_pi4, '(d)缓旱—风速', 'coolwarm', 0)
    # sum_distribution_draw(shp1_path, shp2_path, fd_1d_var_val_, np.array(fd_ssr_l1), fd_ssr_l1, shp_file1, fig1, ax1[2, 0], normi4, li4,
    #                       cb_pi4, '(e)骤旱—净太阳辐射量', 'coolwarm', 0)
    # sum_distribution_draw(shp1_path, shp2_path, sd_1d_var_val_, np.array(sd_ssr_l1), sd_ssr_l1, shp_file1, fig1, ax1[2, 1], normi4, li4,
    #                       cb_pi4, '(f)缓旱—净太阳辐射量', 'coolwarm', 0)
    #
    # plt.tight_layout(rect=[0, 0, 0.9, 1])
    # plt.savefig(r'D:\yilw\FD\pic\干旱特征\1d_fsd_tem&wsp&ssr_val_allpercentile_growingseason_onset_0215.jpg', dpi=300)
    # plt.show()


    #特征趋势绘图
    fd_cha_trend_df, sd_cha_trend_df = (pd.read_csv(r'D:\yilw\FD\1d_fd_character_trend0214.csv', index_col=0),
                                        pd.read_csv(r'D:\yilw\FD\1d_sd_character_trend0214.csv',index_col=0))
    fig_1d, ax1d = plt.subplots(1, 2, figsize=(5, 12), subplot_kw={'projection': ccrs.PlateCarree()})#3:18
    #ax1d[2,1].axis('off')

    shp1_path = r'D:\yilw\FD\data_\Ytz_upper\Ytz_up.shp'
    shp2_path = r'D:\yilw\FD\data_\China_shp\province_shp\province.shp'
    shp_file = r'D:\yilw\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\polygon_clip.shp'
    shp_file1 = r'D:\yilw\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp'

    normi, li, cb_pi = matplotlib.colors.Normalize(vmin=-1, vmax=1), np.arange(-1, 1.1, 0.2), [0.92, 0.2, 0.02, 0.6]
    fd_len_corr_, fd_len_p_ = fd_cha_trend_df['freq_param'].values, fd_cha_trend_df['freq_p'].values
    sd_len_corr_, sd_len_p_ = sd_cha_trend_df['freq_param'].values, sd_cha_trend_df['freq_p'].values

    fd_se_corr_, fd_se_p_ = fd_cha_trend_df['severity_param'].values, fd_cha_trend_df['severity_p'].values
    sd_se_corr_, sd_se_p_ = sd_cha_trend_df['severity_param'].values, sd_cha_trend_df['severity_p'].values

    fd_os_corr_, fd_os_p_ = fd_cha_trend_df['onset_v_param'].values, fd_cha_trend_df['onset_v_p'].values

    sum_distribution_draw(shp1_path, shp2_path, fd_cha_trend_df, fd_len_corr_, fd_len_p_, shp_file1, fig_1d, ax1d[0,0], normi, li,
                          cb_pi, '(a)骤旱', 'coolwarm', 1)
    sum_distribution_draw(shp1_path, shp2_path, sd_cha_trend_df, sd_len_corr_, sd_len_p_, shp_file1, fig_1d, ax1d[0,1], normi, li,
                          cb_pi, '(b)缓旱', 'coolwarm', 1)
    # sum_distribution_draw(shp1_path, shp2_path, fd_cha_trend_df, fd_se_corr_, fd_se_p_, shp_file1, fig_1d, ax1d[1, 0], normi, li,
    #                       cb_pi, '(c)骤旱—干旱烈度', 'coolwarm', 1)
    # sum_distribution_draw(shp1_path, shp2_path, sd_cha_trend_df, sd_se_corr_, sd_se_p_, shp_file1, fig_1d, ax1d[1, 1], normi, li,
    #                       cb_pi, '(d)缓旱—干旱烈度', 'coolwarm', 1)
    #
    # sum_distribution_draw(shp1_path, shp2_path, fd_cha_trend_df, fd_os_corr_, fd_os_p_, shp_file1, fig_1d, ax1d[2, 0], normi, li,
    #                       cb_pi, '(e)骤旱—爆发速度', 'coolwarm', 1)

    plt.tight_layout(rect=[0, 0, 0.95, 1])
    plt.savefig(r'D:\yilw\FD\pic\干旱特征\1dfsd_freq_trend0405.jpg', dpi=300)
    plt.show()