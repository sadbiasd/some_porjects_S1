# -*- coding：utf-8 -*-
import math
import numpy as np
import pandas as pd
import os
import re
import xarray as xr
import geopandas as gpd
from scipy.interpolate import Rbf
from cartopy.geodesic import Geodesic
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from shapely.vectorized import contains

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']


def dwaai_level_threshold(fi_path, keyword, b_a=0):
    ds = xr.open_dataset(fi_path)
    da_ = ds[keyword].values
    if b_a == 0:
        da_ = np.where(da_ > 0, da_, np.nan)
        per1, per2, per3 = np.nanpercentile(da_, 99), np.nanpercentile(da_, 99.5), np.nanpercentile(da_, 99.9)
    elif b_a == 1:
        da_ = np.where(da_ < 0, da_, np.nan)
        per1, per2, per3 = np.nanpercentile(da_, 1), np.nanpercentile(da_, 0.5), np.nanpercentile(da_, 0.1)
    return per1, per2, per3

def classify_dwaai(fi_path, keyword, thre1, thre2, thre3, b_a=0):
    ds = xr.open_dataset(fi_path)
    da_ = ds[keyword].values
    if b_a == 0:
        per1, per2, per3 = math.floor(thre1), math.floor(thre2), math.floor(thre3)
        con_ = [da_ <= 0, (0 < da_) & (da_ < per1),(per1 <= da_) & ( da_ < per2),(per2 <= da_) & (da_ < per3),da_ >= per3]
        choice_ = [np.nan,0,1,2,3]
        da1 = np.select(con_,choice_, default=np.nan)
        # da_ = np.where(da_ > 0, da_, np.nan)
        # da_ = np.where((0 < da_) & (da_ < per1), da_, 0)
        # da_ = np.where((per1 <= da_) & ( da_ < per2), da_, 1)
        # da_ = np.where((per2 <= da_) & (da_ < per3), da_, 2)
        # da_ = np.where(da_ >= per3, da_, 3)
    elif b_a == 1:
        per1, per2, per3 = math.ceil(thre1), math.ceil(thre2), math.ceil(thre3)
        con_ = [da_ >= 0, (per1 < da_) & (da_ < 0), (per2 < da_) & ( da_ <= per1), (per3 < da_) & (da_ <= per2), da_ <= per3]
        choice_ = [np.nan, 0, 1, 2, 3]
        da1 = np.select(con_,choice_,default=np.nan)
        # da_ = np.where(da_ < 0, da_, np.nan)
        # da_ = np.where((per1 < da_) & (da_ < 0), da_, 0)
        # da_ = np.where((per2 < da_) & ( da_ <= per1), da_, 1)
        # da_ = np.where((per3 < da_) & (da_ <= per2), da_, 2)
        # da_ = np.where(da_ <= per3, da_, 3)
    return da1

def match_sta_lonlat_num():
    lat_l, lon_l = [], []
    dir = r'D:\yilw\pythonProject5\drought_flood\sichuan_pre'
    fi_list = os.listdir(dir)
    df_pre = pd.read_table('D:\\yilw\\pythonProject5\\SURF_CLI_CHN_MUL_DAY-PRE-13011-202012.TXT',sep='\s+',header=0,names = ['区站号','纬度','经度','col1','col2','col3','col4','col5','col6','col7','col8','col9','col10'] )
    for fi in fi_list:
        if re.match(r'^\d{5}\.csv$', fi):
            sta_num = int(os.path.splitext(fi)[0])
            row_i = df_pre[df_pre['区站号'] == sta_num]
            if not row_i.empty:
                lat, lon = np.unique(row_i['纬度'].values), np.unique(row_i['经度'].values)
                lat_int, lon_int = int(lat[0] * 0.01), int(lon[0] * 0.01)
                lat_T, lon_T = lat_int + (lat[0]*0.01 - lat_int) / 0.6, lon_int + (lon[0]*0.01 - lon_int) / 0.6
                lat_l.append(lat_T), lon_l.append(lon_T)
    return lat_l, lon_l

def calc_scalebar(inilat, inilon, ax, figdpi):
    geo_ = Geodesic()
    # forward 方法：从给定点出发，沿方位角移动指定距离（米）
    end_ = geo_.direct(points=[[inilon, inilat]], azimuths=[90],  distances=[100000])  ## 90度=正东方向,选择向东是因为一般图片都是横板排版 100000米 = 100千米
    endlon, endlat, _ = end_[0]
    #将这两个点从经纬度转换到地图投影坐标，计算图上距离
    proj = ccrs.PlateCarree().transform_point
    x_start, y_start = proj(inilon, inilat, ax.projection)
    x_end, y_end = proj(endlon, endlat, ax.projection)
    #用 ax.transData.transform 将投影坐标转换为显示坐标)
    ini_point = ax.transData.transform((x_start, y_start))
    end_point = ax.transData.transform((x_end, y_end))
    dis1 = np.sqrt((end_point[0] - ini_point[0])**2 +  (end_point[1] - ini_point[1])**2)
    #distance相当于坐标轴的距离，但是绘图时需要的axes中的，即要转换为0-1
    dis2 = dis1 / figdpi / 72 #这俩参数是因为matplotlib画图渲染像素的
    return endlon, endlat, dis2

def draw_spatial(character_l, shp_fi, ax, sta_lon, sta_lat,ti_name, pic=0, **kwargs):#点图，填色图
    _shp = gpd.read_file(shp_fi)
    ax.set_extent([97, 109, 26, 34.5])
    ax.set_xticks(np.arange(98, 108.1, 2))
    ax.set_xticklabels(['98°E', '100°E', '102°E', '104°E','106°E', '108°E'], fontsize=16)
    ax.set_yticks(np.arange(26, 34.5, 2))
    ax.set_yticklabels(['26°N', '28°N', '30°N', '32°N', '34°N'], fontsize=16)
    _shp.plot(ax=ax, edgecolor='k', facecolor='none', zorder=2)

    #比例尺
    # map1 = maplt.MapFrame(Axes=ax, BaseMapproj=ccrs.PlateCarree(), Extent=[97, 109, 26, 34.5])
    # scale_bar = map1.AddScaleBar(LOC=(0.1,0.1), Width=0.2, Color='black')
    endlon, endlat, axes_dis = calc_scalebar(26.5, 97.5, ax, 300)
    print(endlon, endlat, axes_dis)
    #ax.plot([0.05, 0.05 + axes_dis], [0.05, 0.05], transform=ax.transAxes, color='black', linewidth=3)
    ax.plot([97.5, endlon], [26.5, endlat], transform=ccrs.PlateCarree(), color='black', linewidth=1)
    ax.plot([97.5, 97.5], [26.5, 26.6], transform=ccrs.PlateCarree(), color='black', linewidth=1)
    ax.plot([endlon, endlon], [endlat, endlat+0.1], transform=ccrs.PlateCarree(), color='black', linewidth=1)
    ax.text(endlon-0.3, 26.5 + 0.2, '100 km', transform=ccrs.PlateCarree(), fontsize=12)
    ax.text(97.5-0.1, 26.5 + 0.2, '0', transform=ccrs.PlateCarree(), fontsize=12)

    mask_1 = ~np.isnan(character_l)
    chara_1 = character_l[mask_1]
    lon_1, lat_1 = np.array(sta_lon)[mask_1], np.array(sta_lat)[mask_1]
    if pic == 0: #点图,站点太多不好画
        ax.scatter(sta_lon, sta_lat, color='tab:red', s=5,zorder=2)
        #legend
    elif pic == 1:#dwaai填色图
        levels = kwargs['levels']
        lon1i, lat1i = np.linspace(97, 108.6, 200), np.linspace(26, 34.5, 200)
        lon1, lat1 = np.meshgrid(lon1i, lat1i)
        mask = contains(_shp.unary_union, lon1, lat1)
        rbf1 = Rbf(lon_1, lat_1,chara_1, method='gaussian')
        z1 = rbf1(lon1, lat1)
        clipz1 = np.where(mask, z1, np.nan)
        clipped_zi1 = np.clip(clipz1, None, 0)#这里需要根据涝转旱或旱转涝修改
        c1 = ax.contourf(lon1, lat1, clipped_zi1, cmap='Blues_r', zorder=1, levels=levels, extend='both',alpha=0.7)#gist_yarg  Blues
        #c2 = ax.contour(lon1, lat1, clipped_zi1, zorder=2, colors='k',levels=levels, extend='both', width=0.7)
        cbi = plt.colorbar(c1, ax=ax, orientation='vertical', pad=0.05, fraction=0.025, shrink=0.8,aspect=30)
        cbi.ax.tick_params(labelsize=16)
    elif pic == 2:  # dwaai填色图，带显著
        level1,p_val = kwargs['level'], kwargs['p_']
        lon1i, lat1i = np.linspace(97, 108.6, 200), np.linspace(26, 34.5, 200)
        lon1, lat1 = np.meshgrid(lon1i, lat1i)
        mask = contains(_shp.unary_union, lon1, lat1)
        rbf1 = Rbf(lon_1, lat_1,chara_1, method='gaussian')
        z1 = rbf1(lon1, lat1)
        clipz1 = np.where(mask, z1, np.nan)
        clipped_zi1 = np.clip(clipz1, 0, None)
        c1 = ax.contourf(lon1, lat1, clipped_zi1, cmap='BuGn', zorder=1, levels=level1, extend='both')
        ax.contourf(sta_lon, sta_lat, p_val, zorder=2, levels=[0,0.05], hatches='....')
        cbi = plt.colorbar(c1, ax=ax, orientation='vertical', pad=0.05, fraction=0.025, shrink=0.8,aspect=30)
        cbi.ax.tick_params(labelsize=14)
    ax.set_title(ti_name, fontsize=16,loc='left')

def sel_event(arr1,arr2):
    con2 = np.nanmean(np.where(arr2 >= 1, arr1, np.nan), axis=0)
    con21 = con2.flatten()
    sorted2 = np.argsort(con21)[::-1]
    sort_yr2, sort_d2 = np.unravel_index(sorted2, con2.shape)

    con1 = np.nanmean(arr2 >= 1, axis=0) >= 0.1
    con11 = con1.flatten()
    sorted1 = con11[sorted2]

    filter2 = sorted2[sorted1]
    sort_yr, sort_d = np.unravel_index(filter2, con2.shape)
    return sort_yr, sort_d

def sel_event_update1(arr1,arr2, b_a=0):
    if b_a == 0:
        con2 = np.nanmax(np.where(arr2 == 3, arr1, np.nan), axis=(0,2))
        con21 = con2.flatten()
        sorted2 = np.argsort(con21)[::-1]
    elif b_a == 1:
        con2 = np.nanmin(np.where(arr2 >= 3, arr1, np.nan), axis=(0, 2))
        con21 = con2.flatten()
        sorted2 = np.argsort(con21)
    sort_yr, sort_d, val_l = [], [], []
    for si in sorted2:
        da3 = np.where(arr1[:, si, :] == con2[si])
        con1 = np.nanmean(arr2[:,si,da3[1]] >= 1, axis=0)#da3[1]
        if con1 >= 0.1:
            sort_yr.append(si), sort_d.append(da3[1]), val_l.append(arr1[da3[0], si, da3[1]])

    return sort_yr, sort_d,val_l



if '__main__' == __name__:
    # #找出四川省比较合适的年份
    # dir = '/data1/data/SURF_CLI_CHN_MUL_DAY_V3.0/datasets/sichuan_pre'
    # fi_list = os.listdir(dir)
    # yr_l = []
    # for fi in fi_list:
    #     if re.match(r'^\d{5}\.csv$', fi):
    #         da = pd.read_csv(os.path.join(dir, fi), header=None, names=['sta', 'lat', 'lon', 'altitude', 'yr', 'mn', 'day', 'pre1', 'pre2', 'pre3', '1', '2', '3'])
    #         yr1 = da['yr'].values[0]
    #         mn1 = da['mn'].values[0]
    #         if mn1 < 6:
    #             yr_l.append(yr1)
    #         else:
    #             yr_l.append(yr1+1)
    # print(max(yr_l))


    # thre1, thre2, thre3 = dwaai_level_threshold(r'D:\yilw\pythonProject5\drought_flood\wtd_dwaai0615.nc', 'dwaai', b_a=1)
    # print(thre1, thre2, thre3)
    # da = classify_dwaai(r'D:\yilw\pythonProject5\drought_flood\wtd_dwaai0615.nc', 'dwaai', thre1, thre2, thre3, b_a=1)#事件需要考虑时间间隔
    # da1 = np.sum(da >= 1, axis=(1, 2))
    # da2 = np.sum(da == 1, axis=(1, 2))
    # da3 = np.sum(da == 2, axis=(1, 2))
    # da4 = np.sum(da == 3, axis=(1, 2))
    # print(np.nanmax(da1),np.nanmin(da1))
    # print(np.nanmax(da2),np.nanmin(da2))
    # print(np.nanmax(da3),np.nanmin(da3))
    # print(np.nanmax(da4), np.nanmin(da4))
    # lat_l, lon_l = match_sta_lonlat_num()

    #存经纬度
    # lat_l, lon_l = match_sta_lonlat_num()
    # lat_arr, lon_arr = np.array(lat_l), np.array(lon_l)
    # ll_df = pd.DataFrame({'lat':lat_arr, 'lon':lon_arr})
    # ll_df.to_csv(r'D:\yilw\pythonProject5\drought_flood\sc_shp\sc_latlon.csv', index=False)

    # ds = xr.open_dataset(r'D:\yilw\pythonProject5\drought_flood\wtd_dwaai0615.nc')
    # dwaai1 = np.sum(np.where(da >=1, ds['dwaai'].values, 0), axis=(1,2)) / da1#np.nan
    # print(dwaai1)
    # #mask = (da >= 1) & (ds['dwaai'].values > 0)
    # # positive_in_levels = np.sum(mask)
    # #
    # # print(f"级别1-3中原始值为正值的站点数: {positive_in_levels}")
    # #
    # # if positive_in_levels > 0:
    # #     # 查看这些站点的分级值和原始值
    # #     print("分级值:", da[mask])
    # #     print("原始值:", ds['dwaai'].values[mask])
    # print(np.nanmin(dwaai1), np.nanmax(dwaai1))
    # dwaai2 = np.sum(np.where(da == 1, ds['dwaai'].values, 0), axis=(1, 2)) / da2  # np.nan
    # print(np.nanmin(dwaai2), np.nanmax(dwaai2))
    # dwaai3 = np.sum(np.where(da == 2, ds['dwaai'].values, 0), axis=(1, 2))/ da3 # np.nan
    # print(np.nanmin(dwaai3), np.nanmax(dwaai3))
    # dwaai4 = np.sum(np.where(da == 3, ds['dwaai'].values, 0), axis=(1, 2))/ da4  # np.nan
    #print(np.nanmin(dwaai4), np.nanmax(dwaai4))

    # fig1, ax1 = plt.subplots(2, 2, figsize=(15, 12), subplot_kw={'projection': ccrs.PlateCarree()})
    # title_name=['(a) DWAAI','(b)轻度DWAAI','(c)中度DWAAI','(d)重度DWAAI']
    # draw_spatial(da1, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax1[0, 0], lon_l, lat_l,
    #              title_name[0], pic=0, )
    # draw_spatial(da1, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax1[0, 1], lon_l, lat_l,
    #              title_name[0], pic=0, )
    # draw_spatial(da1, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax1[1, 0], lon_l, lat_l,
    #              title_name[0], pic=0, )
    # draw_spatial(da1, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax1[1, 1], lon_l, lat_l,title_name[0], pic=0, )
    # draw_spatial(dwaai1,r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax1[0,0], lon_l, lat_l,title_name[0],pic=1, **{'levels':np.arange(-40,-29,2)})#np.arange(25,41,3)
    # draw_spatial(dwaai2, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax1[0, 1], lon_l, lat_l,title_name[1],pic=1, **{'levels': np.arange(-35, -24, 2)})#np.arange(25, 31, 1)
    # draw_spatial(dwaai3, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax1[1, 0], lon_l, lat_l,title_name[2],pic=1, **{'levels': np.arange(-45, -34, 2)})#np.arange(30, 46, 3)
    # draw_spatial(dwaai4, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax1[1, 1], lon_l, lat_l,title_name[3],pic=1, **{'levels': np.arange(-70, -49, 4)})#np.arange(45, 71, 3)
    # plt.tight_layout()
    # plt.savefig(r'D:\yilw\pythonProject5\drought_flood\wtd_dwaai.jpg',dpi=300)
    # plt.show()

    # fig2, ax2 = plt.subplots(2, 2, figsize=(15, 12), subplot_kw={'projection': ccrs.PlateCarree()})
    # title_name1 = ['(a) 全部事件', '(b)轻度事件', '(c)中度事件', '(d)重度事件']
    # draw_spatial(da1, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax2[0, 0], lon_l, lat_l, title_name1[0], pic=0, )
    # draw_spatial(da2, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax2[0, 1], lon_l, lat_l, title_name1[1], pic=0, )
    # draw_spatial(da3, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax2[1, 0], lon_l, lat_l, title_name1[2], pic=0, )
    # draw_spatial(da4, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax2[1, 1], lon_l, lat_l, title_name1[3], pic=0, )
    # draw_spatial(da1, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax2[0, 0], lon_l, lat_l, title_name1[0], pic=1, **{'levels': np.arange(0, 101, 20)})
    # draw_spatial(da2, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax2[0, 1], lon_l, lat_l, title_name1[1], pic=1, **{'levels': np.arange(0, 51, 10)})
    # draw_spatial(da3, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax2[1, 0], lon_l, lat_l, title_name1[2], pic=1, **{'levels': np.arange(0, 51, 10)})
    # draw_spatial(da4, r'D:\yilw\pythonProject5\drought_flood\sc_shp\Export_Output.shp', ax2[1, 1], lon_l, lat_l, title_name1[3], pic=1, **{'levels': np.arange(0, 21, 4)})
    # plt.tight_layout()
    # plt.savefig(r'D:\yilw\pythonProject5\drought_flood\wtd_freq.jpg', dpi=300)
    # plt.show()



    #挑选典型年
    ds = xr.open_dataset(r'D:\yilw\pythonProject5\drought_flood\wtd_dwaai0615.nc')
    thre1, thre2, thre3 = dwaai_level_threshold(r'D:\yilw\pythonProject5\drought_flood\wtd_dwaai0615.nc', 'dwaai', b_a=1)
    print(thre1, thre2, thre3)
    da = classify_dwaai(r'D:\yilw\pythonProject5\drought_flood\wtd_dwaai0615.nc', 'dwaai', thre1, thre2, thre3, b_a=1)#事件需要考虑时间间隔
    sorted_yr, sorted_d, dwaai_l = sel_event_update1(ds['dwaai'].values, da, b_a=1)
    print(sorted_yr)
    print(sorted_d)
    print(dwaai_l)

    # ds1 = ds['dwaai'].values
    # da2 = np.nanmax(ds1, axis=(0,2))
    # sot1 = np.argsort(da2)[::-1]
    # print(sot1)
    # da3 = np.where(ds1[:,sot1[5],:] == da2[sot1[5]])
    # print(da3)


    #挑些年份来判断DWAAI是否判断无误
    # ds15 = xr.open_dataset(r'D:\yilw\pythonProject5\drought_flood\dtw_dwaai0615.nc')
    # print(ds)
    # sel_event = ds['dwaai'].values[:,50,:]
    # print(sel_event)
    # print(np.all(np.isnan(sel_event)))
    # print(np.nanmax(sel_event))
