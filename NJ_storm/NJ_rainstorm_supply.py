# -*- coding：utf-8 -*-
import datetime
import glob
import pandas as pd
import numpy as np
import os
import re
import xarray as xr
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import linregress
import metpy.calc as calc
from metpy.units import units
import metpy.constants as cons
import geopandas as gpd
import cartopy.feature as cf
import cartopy.crs as cc
from matplotlib.patches import Rectangle
from shapely.geometry import Point
from matplotlib.ticker import FuncFormatter
from scipy.stats import pearsonr as pea
import statsmodels.api as sm
import matplotlib
from geopy.distance import geodesic
from scipy.interpolate import Rbf
matplotlib.use('TkAgg')
plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']

rain_dir = r'D:\pythonProject5\NJ_Storm\NJ_rainstorm'
rain_file = os.listdir(rain_dir)
#rain_file = glob.glob(r'D:\pythonProject5\NJ_Storm\NJ_rainstorm')
area_dic = dict({'58235':2386.14090814, '58237':1883.61201847, '58238':2025.55296529, '58340':1560.24744651, '58339': 1283.44209526})

rain_chya, rain_area_arr = np.zeros((60,2)), np.zeros((60,2))
rain_inten_l, rain_area_l = [], []
dfs = []
for ind_, fi in enumerate(rain_file):
    #if ind_ != 2 and ind_ != 3:
        rain_df = pd.read_csv(os.path.join(rain_dir,fi), index_col=0)
        rain_df['mean'] = rain_df.mean(axis=1)
        rain_df.index = pd.to_datetime(rain_df.index)
        dfs.append(rain_df)
        for ti in rain_df.index:
            yr = ti.year
            if ti.month == 8 or ti.month == 9:
                rain_da = rain_df.loc[ti]
                rain_chya[yr-1961,0] += rain_da['mean']
                rain_chya[yr - 1961, 1] += 1

                result_sta = rain_da[rain_da >= 50].index.tolist()
                rain_area_arr[yr-1961,0] += sum([area_dic[col_na] for col_na in result_sta if col_na in area_dic])
                rain_area_arr[yr - 1961, 1] += 1

                rain_inten_l.append(rain_da['mean']), rain_area_l.append(sum([area_dic[col_na] for col_na in result_sta if col_na in area_dic]))

merge_dfs = pd.concat(dfs)
#merge_dfs.index = pd.
merge_dfs.sort_index(inplace=True)
# merge_dfs['days_diff'] = merge_dfs.index.diff().days
# merge_dfs.to_csv(r'D:\pythonProject5\NJ_Storm\补充修改内容\暴雨.csv')
#print(merge_dfs)
def time_continious(time, df, add_d,add_l):
    time_1 = time + datetime.timedelta(days=1)
    if time_1 in df.index:
        add_d += 1
        add_l.append(time_1)
        add_l, add_d = time_continious(time_1, df,add_d,add_l)
    return add_l, add_d
rain_intensity_l2, rain_duration_l = [], []
continous_day_l = []
for ti in merge_dfs.index:
    if ti not in continous_day_l:
        add_l, add_t = time_continious(ti, merge_dfs,1,[])
        if add_l:
            add_l.append(ti)
            rain_df1 = merge_dfs.loc[add_l]
            for add_li in add_l:
                continous_day_l.append(add_li)
            rain_intensity_l2.append(rain_df1['mean'].mean()), rain_duration_l.append(add_t)
        else:
            rain_da = merge_dfs.loc[ti]
            rain_intensity_l2.append(rain_da['mean']), rain_duration_l.append(1)
print(continous_day_l)

def rain_scatter(l1, l2, ax,ylabel,xlabel, xticks,savefig_name,ax_title):
    liner_ = LinearRegression()
    liner_.fit(np.array(l1).reshape(-1,1), np.array(l2))#应该是土壤湿度作为因变量，降水等其他要素作为自变量
    sm_predict = liner_.predict(np.array(l1).reshape(-1,1))
    slope_, intercept_ = liner_.coef_[0], liner_.intercept_
    X_var_ = sm.add_constant(np.array(l1).reshape(-1,1))
    ols_ = sm.OLS(np.array(l2),X_var_).fit()#普通最小二乘，用于线性回归的系数检验是否通过置信检验,(y,X因变量，自变量）
    print(ols_.pvalues)
    if ols_.pvalues[1] <= 0.1:
        equation_1 = f'y = {slope_:.2f}x {f"+ {intercept_:.2f}" if intercept_ >= 0 else f"- {-intercept_:.2f}"} *'  # f'y1 = {slope_: .2f}x+{inter_: .2f} * \np_value = {p_value1: .2f}'
    else:
        equation_1 = f'y = {slope_:.2f}x {f"+ {intercept_:.2f}" if intercept_ >= 0 else f"- {-intercept_:.2f}"} '
    ax.text(0.05, 0.98, equation_1, ha='left', va='top', transform=ax.transAxes, fontsize=10, color='k')
    for i in range(len(l2)):
        ax.scatter(l1[i], l2[i], marker='o',s=3,color='k')
    ax.plot(l1, sm_predict,linewidth=1, color='tab:red')#linestyle='--',
    ax.set_ylabel('%s'%(ylabel), fontsize=10)
    ax.set_xlabel('%s' % (xlabel), fontsize=10)
    ax.set_xticks(xticks)
    ax.set_title('%s'%(ax_title), fontsize=10,loc='left')
    #plt.savefig(r'D:\pythonProject5\NJ_Storm\补充修改内容\%s'%(savefig_name), dpi=300)
    #plt.show()
def rain_sequence(l,y_s,ax1, ti, start_yr,ax_title, color_l):
    for indi, start_yri in enumerate(start_yr):
        yr_l = [_ for _ in range(start_yri, 2021)]
        mi, si= LinearRegression(), StandardScaler()
        y_, x_ = si.fit_transform(np.array(l)[start_yri-start_yr[0]:].reshape(-1, 1)).flatten(), np.array(yr_l).reshape(-1, 1)
        mi.fit(x_, y_)
        inter_, slope_ = mi.intercept_, mi.coef_[0]
        y_1 = mi.predict(x_)
        y_2 = si.inverse_transform(y_1.reshape(-1, 1)).flatten()
        slope1, intercept1, r_value1, p_value1, std_err1 = linregress(x_.flatten(), y_)
        ax1.plot(yr_l, y_2, color=color_l[indi])#tab:red
        if p_value1 <= 0.1:
            equation_1 = f'y = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} *'  # f'y1 = {slope_: .2f}x+{inter_: .2f} * \np_value = {p_value1: .2f}'
        elif p_value1 >= 0.1:
            equation_1 = f'y = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} '  # f'y1 = {slope_: .2f}x+{inter_: .2f} \np_value = {p_value1: .2f}'
        ax1.text(0.05, 0.98-0.07*indi, equation_1, ha='left', va='top', transform=ax1.transAxes, fontsize=8,color=color_l[indi])  # color_l[indi], bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)

    yr_l1 = [_ for _ in range(start_yr[0], 2021)]
    ax1.plot(yr_l1, l, color='k', marker='o', markersize=3)
    for i in range(ti):
        # dai2 = l[ i * 10: i * 10 + 10]
        # mean = np.mean(dai2)
        # ax1.hlines(mean, yr_l1[i * 10], yr_l1[i * 10 + 9], color='tab:blue')
        if i!= 7:
            dai2 = l[ i * 5: i * 5 + 5]
            mean = np.mean(dai2)
            ax1.hlines(mean, yr_l1[i * 5], yr_l1[i * 5 + 4], color='tab:blue')
        else:
            dai2 = l[i * 5: i * 5 + 6]
            mean = np.mean(dai2)
            ax1.hlines(mean, yr_l1[i * 5], yr_l1[i * 5 + 5], color='tab:blue')

    ax1.set_xlabel('年份', fontsize=10)
    ax1.set_ylabel('%s' % y_s, fontsize=10)
    ax1.set_xticks([_ for _ in range(start_yr[0],2021,10)] )
    ax1.set_xticklabels([_ for _ in range(start_yr[0],2021,10)])#+ [2020]
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.set_title('%s'%(ax_title), fontsize=10,loc='left')
    ax1.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    #fig1.savefig('%s' % savefig, dpi=300)
    # plt.show()

# fig2, ax2 = plt.subplots(1,2, figsize=(8,4))
# rain_area_l2 = np.where(rain_area_arr[:,1] != 0, rain_area_arr[:,0] / rain_area_arr[:,1], 0)
# rain_sequence(rain_area_l2,'暴雨面积/km$^2$',ax2[0],6,[1961],'(a)',['tab:red'])
# rain_scatter(rain_area_l, rain_inten_l,ax2[1],'暴雨强度/mm', '暴雨面积/km$^2$',np.arange(1000,7000,1000),'暴雨面积vs暴雨强度','(b)')
# #rain_scatter(rain_duration_l, rain_intensity_l2,ax2[1],'暴雨强度/mm', '暴雨持续时间/天',np.arange(1,6,1),'暴雨持续时间vs暴雨强度','(b)') #'暴雨面积/km$^2$'  暴雨持续时间/天 ,np.arange(1000,10000,1000)
# fig2.savefig(r'D:\pythonProject5\NJ_Storm\补充修改内容\小范围暴雨面积特征.jpg', dpi=300)
# plt.show()


#台风
typhoon_df = pd.read_csv(r'D:\pythonProject5\歙县\work_file\8-9月\ibtracs.since1980.list.v04r01.csv',index_col=0, usecols=['SID','SEASON','BASIN','NAME','ISO_TIME','LAT','LON','WMO_WIND','DIST2LAND'])
typhoon_df1 = typhoon_df[(typhoon_df['BASIN'] == 'WP') & (typhoon_df['SEASON'].isin([_ for _ in range(1980,2021)]))]
typhoon_df1['ISO_TIME'] = pd.to_datetime(typhoon_df1['ISO_TIME']) + datetime.timedelta(hours=8)
pre_hourly_df = pd.read_excel(r'D:\pythonProject5\NJ_Storm\4_sta_1980-2020_hourly_areal_mean.xlsx', index_col=0)
pre_hourly_df.index = pd.to_datetime(pre_hourly_df.index)
pre_files = glob.glob(r'D:\pythonProject5\NJ_Storm\5_station\*[0-9]*.csv')
merge_pre_df = pd.DataFrame()
for pre_fi in pre_files:
    pre_df = pd.read_csv(pre_fi)
    merge_pre_df[pre_df['sta'].values[0]] = pre_df['pre']
merge_pre_df.index = pd.date_range(start='1961-1-1', end='2020-12-31',freq='d')
def get_typhoon(ty_df, dis_threshold, yr):
    nj_x, nj_y = 118.848073, 31.925364
    nj_coord = (nj_y,nj_x)
    ty_df['distance_to_NJ'] = [geodesic(coordi,nj_coord).kilometers for coordi in zip(ty_df['LAT'].values, ty_df['LON'].values)]
    date_range = pd.date_range(start=f'{yr}-{6}-{1} 00:00:00', end=f'{yr}-{8}-{31} 23:00:00', freq='h')
    date_range1 = pd.date_range(start=f'{yr}-{8}-{1} 00:00:00', end=f'{yr}-{9}-{30} 23:00:00', freq='h')
    time_range = pd.date_range(start=ty_df['ISO_TIME'].values[0], end=ty_df['ISO_TIME'].values[-1], freq='h')
    time_range1 = pd.date_range(start=f"{ty_df['ISO_TIME'].dt.year.iloc[0]}-{ty_df['ISO_TIME'].dt.month.iloc[0]}-{ty_df['ISO_TIME'].dt.day.iloc[0]}",end=f"{ty_df['ISO_TIME'].dt.year.iloc[-1]}-{ty_df['ISO_TIME'].dt.month.iloc[-1]}-{ty_df['ISO_TIME'].dt.day.iloc[-1]}",freq='d')
    if np.nanmin(ty_df['distance_to_NJ'].values) <= dis_threshold and (time_range.isin(date_range1)).any():
        if (merge_pre_df.loc[time_range1] != 0).any().any():
            if (time_range.isin(date_range)).any():
                typhoon_pre = pre_hourly_df[pre_hourly_df.index.isin(date_range)]
                typhoon_pre_rolling = typhoon_pre.rolling(3).sum().loc[ty_df['ISO_TIME'][ty_df['ISO_TIME'].isin(pre_hourly_df.index)]]
                print(typhoon_pre_rolling)
                print(ty_df)
                ty_df = ty_df.set_index('ISO_TIME').join(typhoon_pre_rolling, how='left')
            else:
                ty_df = ty_df.set_index('ISO_TIME')
            return ty_df
        else:
            return None
    else:
        return None

def draw_typhoon_trajcet(ty_df, texti):
    fig, ax = plt.subplots(1,1,figsize=(9,6), subplot_kw={'projection':cc.PlateCarree()})
    shp1_ = gpd.read_file(r'D:\FD\data_\China_shp\province_shp\province.shp')
    ax.set_extent([90,180,0,60], crs=cc.PlateCarree())
    ax.set_xticks(np.arange(90, 181, 10))
    ax.set_xticklabels(['90°E', '100°E', '110°E', '120°E', '130°E', '140°E', '150°E','160°E', '170°E', '180°E'])
    ax.set_yticks(np.arange(0, 61, 10))
    ax.set_yticklabels(['EQ', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N'])
    ax.add_feature(cf.COASTLINE, edgecolor='grey', alpha=0.5)
    ax.add_feature(cf.BORDERS, edgecolor='grey', alpha=0.5)
    shp1_.plot(ax=ax, edgecolor='k', facecolor='none', alpha=0.5, zorder=2)
    ax.scatter(ty_df['LON'], ty_df['LAT'], marker='o',s=3, color='orange')
    ax.plot(ty_df['LON'], ty_df['LAT'],color='orange', linewidth=1)
    ax.text(x=0.95, y=0.05, s=texti, ha='right', va='bottom', transform=ax.transAxes, fontsize=10, color='k')
    return fig

# for yi in range(2000,2021):
#     typhoon_df2 = typhoon_df1[typhoon_df1['SEASON'] == yi]
#     for nai in np.unique(typhoon_df2['NAME'].values):
#         if nai != 'UNNAMED':
#             single_ty = typhoon_df2[typhoon_df2['NAME'] == nai]
#             single_ty_df = get_typhoon(single_ty, 200, yi)
#             if single_ty_df is not None:
#                 safe_nai = re.sub(r'[\\/*?:"<>|]', '-',nai)
#                 single_ty_df.to_csv(r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\8-9月%d公里台风\%4d_%s.csv'%(200,yi,safe_nai))
#                 ty_fig = draw_typhoon_trajcet(single_ty_df,'%4d_%s'%(yi,safe_nai))
#                 ty_fig.savefig(r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\8-9月%d公里台风\%4d_%s.jpg'%(200,yi,safe_nai), dpi=300)


#台风强度
# 定义辅助函数检查数值有效性
def is_valid_wind(value):
    """检查风速值是否有效（可转为float且非空）"""
    if pd.isna(value) or value == '':
        return False
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False

def get_typhoon_date(singletyphoon_df):
    singletyphoon_dic = {}
    singletyphoon_df.index = pd.to_datetime(singletyphoon_df.index)

    eastsea_lon, eastsea_lat = (115,123), (20,35)
    singletyphoon_df_toland = singletyphoon_df[(singletyphoon_df['DIST2LAND'] == 0) & (singletyphoon_df['LAT'].between(*eastsea_lat)) & (singletyphoon_df['LON'].between(*eastsea_lon))]
    singletyphoon_df_fromland = singletyphoon_df[singletyphoon_df['distance_to_NJ'] <= 2000]
    singletyphoon_df_nearest = singletyphoon_df.loc[singletyphoon_df['distance_to_NJ'].idxmin(), ]

    singletyphoon_dic['年'], singletyphoon_dic['月'], singletyphoon_dic['台风'] = singletyphoon_df_fromland.index[0].year, singletyphoon_df_fromland.index[0].month, singletyphoon_df_fromland['NAME'].values[0]
    singletyphoon_dic['开始时间'], singletyphoon_dic['结束时间'] = singletyphoon_df.index[0], singletyphoon_df.index[-1]
    if singletyphoon_df_toland.empty:
        singletyphoon_dic['登陆时间'] = None
        #singletyphoon_dic['最近陆时间'], singletyphoon_dic['最近陆强度'] = singletyphoon_df_nearest.name, singletyphoon_df_nearest['WMO_WIND']
        if is_valid_wind(singletyphoon_df_nearest['WMO_WIND']):
            singletyphoon_dic['强度'] = float(singletyphoon_df_nearest['WMO_WIND'])
        else:
            # 4. 最后尝试从陆地数据获取最小值
            try:
                land_wind = pd.to_numeric(singletyphoon_df_fromland['WMO_WIND'], errors='coerce')
                print(land_wind)
                if not land_wind.isna().all():
                    singletyphoon_dic['强度'] = np.nanmin(land_wind)
                else:
                    singletyphoon_dic['强度'] = None  # 所有尝试都失败
            except:
                singletyphoon_dic['强度'] = None
    else:
        singletyphoon_dic['登陆时间'] = singletyphoon_df_toland.index[0]
        # 主逻辑
        # 1. 首先尝试从登陆点数据获取第一个有效值
        if len(singletyphoon_df_toland['WMO_WIND']) > 0 and is_valid_wind(singletyphoon_df_toland['WMO_WIND'].values[0]):
            singletyphoon_dic['强度'] = float(singletyphoon_df_toland['WMO_WIND'].values[0])

        # 2. 如果第一个值无效，尝试从登陆点整列获取最大值
        elif not singletyphoon_df_toland['WMO_WIND'].empty:
            try:
                numeric_series = pd.to_numeric(singletyphoon_df_toland['WMO_WIND'], errors='coerce')
                if not numeric_series.isna().all():
                    singletyphoon_dic['强度'] = np.nanmax(numeric_series)
                else:
                    # 3. 如果整列无效，尝试从最近陆点获取
                    if is_valid_wind(singletyphoon_df_nearest['WMO_WIND']):
                        singletyphoon_dic['强度'] = float(singletyphoon_df_nearest['WMO_WIND'])
                    else:
                        # 4. 最后尝试从陆地数据获取最小值
                        try:
                            land_wind = pd.to_numeric(singletyphoon_df_fromland['WMO_WIND'], errors='coerce')
                            print(land_wind)
                            if not land_wind.isna().all():
                                singletyphoon_dic['强度'] = np.nanmin(land_wind)
                            else:
                                singletyphoon_dic['强度'] = None  # 所有尝试都失败
                        except:
                            singletyphoon_dic['强度'] = None
            except:
                singletyphoon_dic['强度'] = None
        else:
            singletyphoon_dic['强度'] = None
    typhoon_cha = pd.DataFrame([singletyphoon_dic])
    return typhoon_cha

# file_l = glob.glob(r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\8-9月200公里台风\*.csv')
# result_df = pd.DataFrame()
# for f_ in file_l:
#     typhoon_cha_df = get_typhoon_date(pd.read_csv(f_, index_col=0))
#     result_df = pd.concat([result_df, typhoon_cha_df])
# result_df.to_csv(r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\8-9月200公里内台风特征.csv')

# csv_file = glob.glob(r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\*8-9*.csv')
# for f_ in csv_file:
#     print(f_)
#     fig2, ax2 = plt.subplots(1, 3, figsize=(9,3))
#     plt.subplots_adjust(wspace=0.25)
#     typhoon_cha_df = pd.read_csv(f_, index_col=0)
#     ty_per_yr = typhoon_cha_df['年'].value_counts()
#     typhoon_cha_df1 = typhoon_cha_df.groupby('年')['强度'].agg(['mean','max'])
#     ty_per_yr_filled, typhoon_cha_df1_filled = ty_per_yr.reindex(range(1980,2021), fill_value=0), typhoon_cha_df1.reindex(range(1980,2021), fill_value=0)
#     # rain_sequence(ty_per_yr_filled,'频次/次',ax2[0],8,[1980,2000],'(a)',['tab:red','tab:purple'])
#     # rain_sequence(typhoon_cha_df1_filled['mean'].values, '平均台风强度/(m/s)', ax2[1], 8, [1980, 2000], '(b)', ['tab:red', 'tab:purple'])
#     # rain_sequence(typhoon_cha_df1_filled['max'].values, '最大台风强度/(m/s)', ax2[2], 8, [1980, 2000], '(c)', ['tab:red', 'tab:purple'])
#     # plt.tight_layout()
#     fig_na = os.path.splitext(os.path.basename(f_))[0]
#     # fig2.savefig(r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\%s.jpg'%(fig_na), dpi=300)
#     # plt.show()
#     with open(r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\%s.txt'%(fig_na),'w', encoding='utf-8') as f1:
#         for xi in [ty_per_yr_filled, typhoon_cha_df1_filled['mean'].values, typhoon_cha_df1_filled['max'].values]:
#             for yi in [rain_chya[19:,0], rain_chya[19:,1], np.where(rain_area_arr[19:,1] != 0, rain_area_arr[19:,0] / rain_area_arr[19:,1], 0)]:
#                 corri, pi = pea(xi,yi)
#                 f1.write(f'{corri},{pi} \n' )


# single_ty_df = typhoon_df1[(typhoon_df1['SEASON'] == 2018) & (typhoon_df1['NAME'] == 'SOULIK')]
# fig3, ax3 = plt.subplots(1,1,figsize=(4,4),subplot_kw={'projection':cc.PlateCarree()})
# shp_ = gpd.read_file(r'D:\pythonProject5\NJ_Storm\NJ_shp\NJ.shp')
# lon, lat = [118.58,118.9,118.9,119.03], [32.07,31.93,31.33,31.65]
# loni, lati = np.meshgrid(lon,lat)
# lon1, lat1 = np.linspace(118,120,200), np.linspace(31,33,200)
# lon2, lat2 = np.meshgrid(lon1, lat1)
# points = [Point(x,y) for (x,y) in zip(lon2.ravel(), lat2.ravel())]
# mask = np.array([shp_.contains(pi).any() for pi in points])
# mask = mask.reshape(lon2.shape)
# ax3.set_extent([118,119.6,31,32.8])
# ax3.set_xticks([118,118.5,119,119.5])
# ax3.set_xticklabels(['118°E','118.5°E','119°E','119.5°E'],fontsize=8)
# ax3.set_yticks([31,31.5,32,32.5])
# ax3.set_yticklabels(['31°N','31.5°N','32°N','32.5°N',],fontsize=8)
# shp_.plot(ax=ax3, edgecolor='black',facecolor='none',alpha=0.5,zorder=2)
# pre1 = pre_hourly_df.loc[single_ty_df['ISO_TIME'][0]: single_ty_df['ISO_TIME'][-1]+datetime.timedelta(hours=1)].rolling(24).sum()
# rbf = Rbf(lon, lat, pre1.max()[:4], function='linear')
# z1 = rbf(lon2, lat2)  # 插值结果
# print(lon2.shape,lat2.shape,z1.shape)
# masked_z1 = np.where(mask, z1, np.nan)
# z11 = masked_z1.reshape(z1.shape)
# c1 = ax3.contourf(lon2, lat2, z11, cmap='Blues',levels=np.arange(0,101,20), extend='max')
# ax3.contour(lon2, lat2, z11, levels=[50], colors='red')
# cb_pos1 = fig3.add_axes([0.88,0.15,0.015,0.7])
# cb1 = plt.colorbar(c1,cax=cb_pos1,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
# cb1.ax.tick_params(labelsize=8)
# ax3.set_title('2018 SOULIK',loc='center',fontsize=8)
# plt.tight_layout()
# fig3.savefig(r'D:\pythonProject5\NJ_Storm\补充修改内容\影响南京台风\2018SOULIK最大24h0809.jpg',dpi=300)
# plt.show()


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
files = glob.glob(r'D:\pythonProject5\NJ_Storm\补充修改内容\南京暴雨天气聚类(风场和整层水汽)\南京暴雨天气聚类(风场和整层水汽)\1*.csv')
title_nal = ['(a)', '(b)']
for ind1_, (omega_arr, vwnd_arr_, uwnd_arr, div_arr, w_arr_) in enumerate(get_data(files)):
    omega_mean, vwnd_mean, uwnd_mean, div_mean, w_mean = np.mean(omega_arr, axis=(0,2)), np.mean(vwnd_arr_, axis=(0,2)),np.mean(uwnd_arr, axis=(0,2)), np.mean(div_arr, axis=(0,2)), np.mean(w_arr_, axis=(0,2))
    draw_vertical_profile(ax4[ind1_], div_mean, vwnd_mean, w_mean,uwnd_mean, title_nal[ind1_])