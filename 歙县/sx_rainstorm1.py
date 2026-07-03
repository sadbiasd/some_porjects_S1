# -*- coding：utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as cc
import cartopy.feature as cf
import xarray as xr
import os
import metpy.calc as calc
import scipy.constants as cons
from matplotlib.patches import Rectangle
import matplotlib.colors as mcolors
import itertools

# hgt_np1, u_np1, v_np1 = np.zeros((25,33,92,44)), np.zeros((25,33,92,44)), np.zeros((25,33,92,44))
# shum_np2, u_np2, v_np2 = np.zeros((25,33,44)), np.zeros((25,33,44)), np.zeros((25,33,44))
# for yr in range(1980,2024):
#     hgt_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/hgt', 'hgt.%4d.nc'%(yr)))
#     u_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/uwnd', 'uwnd.%4d.nc'%(yr)))
#     v_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/vwnd', 'vwnd.%4d.nc'%(yr)))
#     shum_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/shum', 'shum.%4d.nc'%(yr)))
#     #hgt_ds1, u_ds1, v_ds1, shum_ds1 = hgt_ds.time.dt.month.isin([6,7,8]), u_ds.time.dt.month.isin([6,7,8]), u_ds.time.dt.month.isin([6,7,8]), shum_ds.time.dt.month.isin([6,7,8])
#     hgt_da1, u_da1, v_da1 = hgt_ds['hgt'].sel(level=850, lat=slice(60,0),lon=slice(80,160),time=hgt_ds['time'].dt.month.isin([6,7,8])), u_ds['uwnd'].sel(level=850, lat=slice(60,0),lon=slice(80,160),time=hgt_ds['time'].dt.month.isin([6,7,8])), v_ds['vwnd'].sel(level=850, lat=slice(60,0),lon=slice(80,160),time=hgt_ds['time'].dt.month.isin([6,7,8]))
#     hgt_np1[:,:,:, yr - 1980], u_np1[:,:,:, yr - 1980], v_np1[:,:,:, yr - 1980] = (hgt_da1.values / cons.g).reshape(25,33,92), u_da1.values.reshape(25,33,92), v_da1.values.reshape(25,33,92)
#     shum_da2, u_da2, v_da2 = shum_ds['shum'].sel(lat=slice(60,0), lon=slice(80, 160),time=hgt_ds['time'].dt.month.isin([6,7,8])), u_ds['uwnd'].sel(lat=slice(60,0), lon=slice(80, 160),time=hgt_ds['time'].dt.month.isin([6,7,8])), v_ds['vwnd'].sel(lat=slice(60,0), lon=slice(80, 160),time=hgt_ds['time'].dt.month.isin([6,7,8]))
#     lon1, lat1 = np.meshgrid(u_da2.lon, u_da2.lat)
#     dx, dy = calc.lat_lon_grid_deltas(lon1, lat1)
#     div_2, qu2, qv2 = np.zeros((shum_da2.level.shape[0], 25,33)), np.zeros((shum_da2.level.shape[0], 25,33)), np.zeros((shum_da2.level.shape[0], 25,33))
#     for ind1, pi in enumerate(shum_da2.level.values):
#         qi, ui, vi = shum_da2.sel(level=pi), u_da2.sel(level=pi), v_da2.sel(level=pi)
#         qu, qv = qi.values * ui.values / (cons.g*10**(-2)), qi.values * vi.values / (cons.g*10**(-2))
#         qu1, qv1 = np.nanmean(qu, axis=0), np.nanmean(qv, axis=0)
#         qu2[ind1,:,:], qv2[ind1,:,:] = qu1.reshape(25,33), qv1.reshape(25,33)
#         div_2[ind1,:,:] = calc.divergence(u=qu1.reshape(25,33), v=qv1.reshape(25,33), dx=dx, dy=dy)
#     total_div, total_qu, total_qv = np.trapezoid(div_2[::-1], shum_da2.level[::-1], axis=0) * 10 **5, np.trapezoid(qu2[::-1], shum_da2.level[::-1], axis=0)/100, np.trapezoid(qv2[::-1], shum_da2.level[::-1], axis=0)/100
#     shum_np2[:,:,yr - 1980], u_np2[:,:,yr-1980], v_np2[:,:,yr-1980] = total_div, total_qu, total_qv
# hgt_mean, u_mean, v_mean = np.nanmean(hgt_np1, axis=(2,3)), np.nanmean(u_np1, axis=(2,3)), np.nanmean(v_np1, axis=(2,3))
# shum_mean, qu_mean, qv_mean = np.nanmean(shum_np2, axis=(2)), np.nanmean(u_np2, axis=(2)), np.nanmean(v_np2, axis=(2))

# time_da = pd.read_excel('流域年最大6小时降雨量(面).xlsx',usecols=['扬之水max-tm','布设水max-tm','富资水max-tm','丰乐河max-tm','练江区间max-tm','新安江区间max-tm'])
# time_da = time_da.apply(pd.to_datetime)
# time_start = time_da - pd.Timedelta(hours=1)
#pre_da = pd.read_excel(r'D:\pythonProject5\歙县\20250219-年极值序列分析结果\流域降水年极值\流域年最大1小时降雨量(面).xlsx',usecols=['扬之水max','布设水max','富资水max','丰乐河max','练江区间max',#'新安江区间max'])
ti, te, length = [1980,1990,2000,2013], [1989,1999,2012,2024], [10,10,13,12]#[29,39,49,59], [39,49,59,73], [10,10,13,12]
title_l = ['(a) 1980-1989', '(b) 1990-1999', '(c) 2000-2012', '(d) 2013-2024']
fig1, ax1 = plt.subplots(2,2, figsize=(14,10), subplot_kw={'projection': cc.PlateCarree()})
fig2, ax2 = plt.subplots(2,2, figsize=(14,10), subplot_kw={'projection': cc.PlateCarree()})
# color_water = ['#0066FF', '#3D87FF', '#6AA6FF', '#A3C8FF', '#D4E6FF','#FFF9A5', '#FFEE7A', '#FFE03D', '#FFD100', '#FFC000']
# # 定义颜色（蓝色渐变到白色再到橘红色）
# bounds = np.arange(136,161,2)
# colors_neg = plt.cm.Blues_r(np.linspace(0.5, 0.8, len(bounds[(bounds >= 136) & (bounds < 148)])))  # 负值用蓝色
# colors_pos = plt.cm.Oranges(np.linspace(0.2, 0.5, len(bounds[(bounds >= 148) & (bounds <= 160)])))  # 正值用橘红
# colors = np.vstack((colors_neg, colors_pos))
# # 创建自定义色标
# cmap_hgt = mcolors.ListedColormap(colors)
# #color_hgt = #['#247afd','#069af3', '#04d9ff', '#6dedfd', '#c6fcff',  '#ffd8b1', '#ffb16d', '#f97306', '#ff5b00','#fe4b03']#'#ffffff',
hgt_np1, u_np1, v_np1 = np.zeros((25,33,45)), np.zeros((25,33,45)), np.zeros((25,33,45))
shum_np2, u_np2, v_np2 = np.zeros((25,33,45)), np.zeros((25,33,45)), np.zeros((25,33,45))
#t_l1 = []
# for i1 in range(29, 73):
#     time_i = time_da.loc[i1,]
#     dates_onlu = time_i.dt.date
#     most_date = dates_onlu.value_counts().idxmax()
#     t_l1.append(most_date)

#逐时找梅雨季内最大暴雨
pre_df= pd.read_excel('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/副本新安江流域-逐时降雨 1951-2024.xlsx', index_col=0, usecols=['tm', '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'])#'屯溪','黄备','王村',  新安江区间以上  '潜口','洽舍','临溪', '伏岭下','大源','呈川','溪头','新田','许村','杨溪','渔梁'
                                                                                                                                                        #主城区  '潜口','临溪','呈川','溪头','许村','渔梁'
pre_df.index = pd.to_datetime(pre_df.index)
pre_df.index = pre_df.index.round("1s")
pre_df1 = pre_df.replace('*',np.nan)

def rolling_max_meiyu(perds, st_yr, ed_yr):
    pre_max_df = pd.DataFrame()
    pre_rolling_df = pd.DataFrame()
    t_l2 = []
    for yr in range(st_yr, ed_yr+1):
        tr2 = pd.date_range(start=f'{yr}-{6}-{15} 00:00:00', end=f'{yr}-{7}-{10} 23:00:00', freq='h')
        pre_da = pre_df1.loc[tr2, :]
        pre_rolling_ = pre_da.rolling(perds).sum()
        pre_rolling_df = pd.concat([pre_rolling_df, pre_rolling_])
        #rolling_max = pre_rolling_[tr2,:]
        max24 = pre_rolling_.max()
        max24_tm = []
        for cl in pre_rolling_.columns:
            max24_tm.append(pre_rolling_[pre_rolling_[cl] == max24[cl]].index)
        alltime24 = list(itertools.chain.from_iterable(max24_tm))
        time_max24 = pd.Series(alltime24).mode().tolist()#.value_counts().idxmax()
        # print(alltime24)
        # print(time_max24)
        if len(time_max24) == 1:
            t_l2.append(time_max24[0])
            time_range24 = pd.date_range(end=time_max24[0], periods=perds, freq='h')
            pre24 = pre_df1.loc[time_range24,:].sum()
            #print(pre24)
            pre_max_df = pd.concat([pre_max_df, pre24.to_frame().T])
        elif len(time_max24) > 1:
            pre_meanl = []
            for ti in time_max24:
                time_range24_sub = pd.date_range(end=ti, periods=perds, freq='h')
                pre24_sub = pre_df1.loc[time_range24_sub, :].sum()
                pre24sub_mean = pd.DataFrame(pre24_sub).mean()
                pre_meanl.append(pre24sub_mean)
            idx_ = np.array(pre_meanl).argmax()
            t_l2.append(time_max24[idx_])
            time_range24 = pd.date_range(end=time_max24[idx_], periods=perds, freq='h')
            pre24 = pre_df1.loc[time_range24, :].sum()
            #print(pre24)
            pre_max_df = pd.concat([pre_max_df, pre24.to_frame().T])
    print(pre_max_df)
    return t_l2
t_l2 = rolling_max_meiyu(24,1980,2024)

for ind2, di in enumerate(t_l2):
    yr = di.year
    di = pd.to_datetime(di).strftime('%Y-%m-%d 00:00:00')  # 添加零点时间
    di = pd.to_datetime(di)  # 转换回datetime对象
    hgt_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/hgt', 'hgt.%4d.nc' % (yr)))
    uwnd_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/uwnd', 'uwnd.%4d.nc' % (yr)))
    vwnd_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/vwnd', 'vwnd.%4d.nc' % (yr)))
    shum_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/shum', 'shum.%4d.nc' % (yr)))
    hgt_da1 = hgt_ds['hgt'].sel(lat=slice(60, 0), lon=slice(80, 160), level=850, time=di)
    u_da1 = uwnd_ds['uwnd'].sel(lat=slice(60, 0), lon=slice(80, 160), level=850, time=di)
    v_da1 = vwnd_ds['vwnd'].sel(lat=slice(60, 0), lon=slice(80, 160), level=850, time=di)
    q_da2 = shum_ds['shum'].sel(lat=slice(60, 0), lon=slice(80, 160), time=di)
    u_da2 = uwnd_ds['uwnd'].sel(lat=slice(60, 0), lon=slice(80, 160), time=di)
    v_da2 = vwnd_ds['vwnd'].sel(lat=slice(60, 0), lon=slice(80, 160), time=di)
    hgt_np1[:, :, ind2], u_np1[:, :, ind2], v_np1[:, :, ind2] = hgt_da1.values, u_da1.values, v_da1.values
    # delta_h, delta_u, delta_v = hgt_da1.values -
    lon1, lat1 = np.meshgrid(u_da2.lon, u_da2.lat)
    dx, dy = calc.lat_lon_grid_deltas(lon1, lat1)
    div_2, qu2, qv2 = np.zeros((q_da2.level.shape[0], 25, 33)), np.zeros((q_da2.level.shape[0], 25, 33)), np.zeros((q_da2.level.shape[0], 25, 33))
    for ind3, pi in enumerate(q_da2.level.values):
        qi, ui, vi = q_da2.sel(level=pi), u_da2.sel(level=pi), v_da2.sel(level=pi)
        qu, qv = qi.values * ui.values / (cons.g * 10 ** (-2)), qi.values * vi.values / (cons.g * 10 ** (-2))
        # qu1, qv1 = np.nanmean(qu, axis=0), np.nanmean(qv, axis=0)
        qu2[ind3, :, :], qv2[ind3, :, :] = qu.reshape(25, 33), qv.reshape(25, 33)
        div_2[ind3, :, :] = calc.divergence(u=qu.reshape(25, 33), v=qv.reshape(25, 33), dx=dx, dy=dy)
    total_div, total_qu, total_qv = np.trapz(div_2[::-1], q_da2.level[::-1], axis=0) * 10 ** 5, np.trapz(qu2[::-1], q_da2.level[::-1], axis=0) / 100, np.trapz(qv2[::-1], q_da2.level[::-1], axis=0) / 100
    shum_np2[:, :, ind2], u_np2[:, :, ind2], v_np2[:, :, ind2] = total_div, total_qu, total_qv
hgt_mean, u_mean, v_mean = np.nanmean(hgt_np1, axis=(2)), np.nanmean(u_np1, axis=(2)), np.nanmean(v_np1, axis=(2))
shum_mean, qu_mean, qv_mean = np.nanmean(shum_np2, axis=(2)), np.nanmean(u_np2, axis=(2)), np.nanmean(v_np2, axis=(2))

for ind1, i in enumerate(ti):
    ri, ci = ind1 // 2, ind1 % 2
    t_l = rolling_max_meiyu(24,ti[ind1], te[ind1])
    hgt_np3, u_np3, v_np3 = np.zeros(( 25, 33, length[ind1])), np.zeros(( 25, 33, length[ind1])), np.zeros((25, 33, length[ind1]))
    shum_np4, u_np4, v_np4 = np.zeros(( 25, 33, length[ind1])), np.zeros(( 25, 33, length[ind1])), np.zeros((25, 33, length[ind1]))
    # for i1 in range(i, te[ind1]):
    #     time_i = time_da.loc[i1,]
    #     dates_onlu = time_i.dt.date
    #     most_date = dates_onlu.value_counts().idxmax()
    #     t_l.append(most_date)
    for ind2, di in enumerate(t_l):
        yr = di.year
        di = pd.to_datetime(di).strftime('%Y-%m-%d 00:00:00')  # 添加零点时间
        di = pd.to_datetime(di)  # 转换回datetime对象
        hgt_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/hgt', 'hgt.%4d.nc'%(yr)))
        uwnd_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/uwnd', 'uwnd.%4d.nc'%(yr)))
        vwnd_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/vwnd', 'vwnd.%4d.nc'%(yr)))
        shum_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/shum', 'shum.%4d.nc'%(yr)))
        hgt_da1 = hgt_ds['hgt'].sel(lat=slice(60,0), lon=slice(80, 160), level=850, time=di)
        u_da1 = uwnd_ds['uwnd'].sel(lat=slice(60,0), lon=slice(80, 160), level=850, time=di)
        v_da1 = vwnd_ds['vwnd'].sel(lat=slice(60,0), lon=slice(80, 160), level=850, time=di)
        q_da2 = shum_ds['shum'].sel(lat=slice(60,0), lon=slice(80, 160), time=di)
        u_da2 = uwnd_ds['uwnd'].sel(lat=slice(60,0), lon=slice(80, 160), time=di)
        v_da2 = vwnd_ds['vwnd'].sel(lat=slice(60,0), lon=slice(80, 160), time=di)
        hgt_np3[:, :, ind2], u_np3[:,:, ind2], v_np3[:,:, ind2] = hgt_da1.values, u_da1.values, v_da1.values
        # delta_h, delta_u, delta_v = hgt_da1.values -
        lon1, lat1 = np.meshgrid(u_da2.lon, u_da2.lat)
        dx, dy = calc.lat_lon_grid_deltas(lon1, lat1)
        div_2, qu2, qv2 = np.zeros((q_da2.level.shape[0], 25, 33)), np.zeros((q_da2.level.shape[0], 25, 33)), np.zeros((q_da2.level.shape[0], 25, 33))
        for ind3, pi in enumerate(q_da2.level.values):
            qi, ui, vi = q_da2.sel(level=pi), u_da2.sel(level=pi), v_da2.sel(level=pi)
            qu, qv = qi.values * ui.values / (cons.g * 10 ** (-2)), qi.values * vi.values / (cons.g * 10 ** (-2))
            #qu1, qv1 = np.nanmean(qu, axis=0), np.nanmean(qv, axis=0)
            qu2[ind3, :, :], qv2[ind3, :, :] = qu.reshape(25,33), qv.reshape(25,33)
            div_2[ind3, :, :] = calc.divergence(u=qu.reshape(25, 33), v=qv.reshape(25, 33), dx=dx, dy=dy)
        total_div, total_qu, total_qv = np.trapz(div_2[::-1], q_da2.level[::-1], axis=0) * 10 ** 5, np.trapz(qu2[::-1], q_da2.level[::-1], axis=0) / 100, np.trapz(qv2[::-1], q_da2.level[::-1], axis=0) / 100
        shum_np4[:, :, ind2], u_np4[:, :, ind2], v_np4[:, :, ind2] = total_div, total_qu, total_qv
    hgt_decade, u_decade, v_decade = np.nanmean(hgt_np3, axis=(2)), np.nanmean(u_np3, axis=(2)), np.nanmean(v_np3, axis=(2))
    shum_decade, qu_decade, qv_decade = np.nanmean(shum_np4, axis=(2)), np.nanmean(u_np4, axis=(2)), np.nanmean(v_np4, axis=(2))
    delta_hgt, delat_u, delat_v = hgt_decade - hgt_mean, u_decade - u_mean, v_decade - v_mean
    delta_q, delat_qu, delta_qv = shum_decade - shum_mean, qu_decade - qu_mean, qv_decade - qv_mean
    print(np.nanmax(delta_hgt), np.nanmin(delta_q))
    print(np.nanmax(delta_q), np.nanmin(delta_q))

    ax1[ri, ci].set_xticks(np.arange(80, 161, 20))
    ax1[ri, ci].set_xticklabels(['80°E', '100°E', '120°E', '140°E', '160°E'])
    ax1[ri, ci].set_yticks(np.arange(0, 61, 10))
    ax1[ri, ci].set_yticklabels(['EQ','10°N', '20°N', '30°N', '40°N', '50°N','60°N'])
    ax1[ri, ci].add_feature(cf.COASTLINE, edgecolor='k', alpha=0.5)
    ax1[ri, ci].add_feature(cf.BORDERS, edgecolor='k', alpha=0.5)
    lon2, lat2 = np.meshgrid(u_da2.lon, u_da2.lat)
    rect = Rectangle((117, 29), 2, 2, edgecolor='red', facecolor='none', zorder=2)  # 9900fa  alpha=0.5,
    ax1[ri, ci].add_patch(rect)
    qi = ax1[ri, ci].quiver(lon2, lat2, u_decade[:, :], v_decade[:, :], angles='uv', pivot='tail', zorder=2, scale=120)  #
    ax1[ri, ci].quiverkey(qi, 0.45 + 0.42 * ci, 0.9-0.42*ri, 8, label='8', labelpos='S', coordinates='figure', zorder=2)  # 0.45+0.44*i2
    ci1 = ax1[ri, ci].contourf(lon1, lat1, hgt_decade/10, levels=np.arange(136,161,2), zorder=1, cmap='GnBu',extend='both')  #
    cb_posi = fig1.add_axes([0.48 + 0.42 * ci, 0.55-0.42*ri, 0.01, 0.3])  # 0.47+0.44*i2
    cbi = plt.colorbar(ci1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
    cbi.ax.tick_params(labelsize=8)
    ax1[ri, ci].set_title(title_l[ind1], loc='left', fontsize=10)

    ax2[ri, ci].set_xticks(np.arange(80, 161, 20))
    ax2[ri, ci].set_xticklabels(['80°E', '100°E', '120°E', '140°E', '160°E'])
    ax2[ri, ci].set_yticks(np.arange(0, 61, 10))
    ax2[ri, ci].set_yticklabels(['EQ','10°N', '20°N', '30°N', '40°N', '50°N','60°N'])
    ax2[ri, ci].add_feature(cf.COASTLINE, edgecolor='grey', alpha=0.5)
    ax2[ri, ci].add_feature(cf.BORDERS, edgecolor='grey', alpha=0.5)
    rect2 = Rectangle((117, 29), 2, 2, edgecolor='red', facecolor='none', zorder=2)  # 9900fa
    ax2[ri, ci].add_patch(rect2)
    qi2 = ax2[ri, ci].quiver(lon2, lat2, qu_decade[:, :], qv_decade[:, :], angles='uv', pivot='tail', zorder=2, scale=50)  #
    ax2[ri, ci].quiverkey(qi2, 0.45 + 0.42 * ci, 0.9-0.42*ri, 2, label='2', labelpos='S', coordinates='figure', zorder=2)  # 0.45+0.44*i2
    ci2 = ax2[ri, ci].contourf(lon1, lat1, shum_decade, levels=np.arange(-20, 21, 4), zorder=1, cmap='coolwarm', extend='both')  #
    cb_posi2 = fig2.add_axes([0.48 + 0.42 * ci, 0.55-0.42*ri, 0.01, 0.3])  # 0.47+0.44*i2
    cbi2 = plt.colorbar(ci2, cax=cb_posi2, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
    cbi2.ax.tick_params(labelsize=8)
    ax2[ri, ci].set_title(title_l[ind1], loc='left', fontsize=10)
fig1.savefig('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/pic/年极值天气系统/24h_hgt_eventmean0618.jpg', dpi=300)
fig2.savefig('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/pic/年极值天气系统/24h_water_vapor_eventmean0618.jpg', dpi=300)
#plt.show()

###
def circular(tl,length1):
    hgt_np3, u_np3, v_np3 = np.zeros((25, 33, length1)), np.zeros((25, 33, length1)), np.zeros((25, 33, length1))
    shum_np4, u_np4, v_np4 = np.zeros((25, 33, length1)), np.zeros((25, 33, length1)), np.zeros((25, 33, length1))
    for ind2, di in enumerate(tl):
        yr = di.year
        di = pd.to_datetime(di).strftime('%Y-%m-%d 00:00:00')  # 添加零点时间
        di = pd.to_datetime(di)  # 转换回datetime对象
        hgt_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/hgt', 'hgt.%4d.nc'%(yr)))
        uwnd_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/uwnd', 'uwnd.%4d.nc'%(yr)))
        vwnd_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/vwnd', 'vwnd.%4d.nc'%(yr)))
        shum_ds = xr.open_dataset(os.path.join('/data1/data/NCEP/shum', 'shum.%4d.nc'%(yr)))
        hgt_da1 = hgt_ds['hgt'].sel(lat=slice(60,0), lon=slice(80, 160), level=850, time=di)
        u_da1 = uwnd_ds['uwnd'].sel(lat=slice(60,0), lon=slice(80, 160), level=850, time=di)
        v_da1 = vwnd_ds['vwnd'].sel(lat=slice(60,0), lon=slice(80, 160), level=850, time=di)
        q_da2 = shum_ds['shum'].sel(lat=slice(60,0), lon=slice(80, 160), time=di)
        u_da2 = uwnd_ds['uwnd'].sel(lat=slice(60,0), lon=slice(80, 160), time=di)
        v_da2 = vwnd_ds['vwnd'].sel(lat=slice(60,0), lon=slice(80, 160), time=di)
        hgt_np3[:, :, ind2], u_np3[:,:, ind2], v_np3[:,:, ind2] = hgt_da1.values, u_da1.values, v_da1.values
        # delta_h, delta_u, delta_v = hgt_da1.values -
        lon1, lat1 = np.meshgrid(u_da2.lon, u_da2.lat)
        dx, dy = calc.lat_lon_grid_deltas(lon1, lat1)
        div_2, qu2, qv2 = np.zeros((q_da2.level.shape[0], 25, 33)), np.zeros((q_da2.level.shape[0], 25, 33)), np.zeros((q_da2.level.shape[0], 25, 33))
        for ind3, pi in enumerate(q_da2.level.values):
            qi, ui, vi = q_da2.sel(level=pi), u_da2.sel(level=pi), v_da2.sel(level=pi)
            qu, qv = qi.values * ui.values / (cons.g * 10 ** (-2)), qi.values * vi.values / (cons.g * 10 ** (-2))
            #qu1, qv1 = np.nanmean(qu, axis=0), np.nanmean(qv, axis=0)
            qu2[ind3, :, :], qv2[ind3, :, :] = qu.reshape(25,33), qv.reshape(25,33)
            div_2[ind3, :, :] = calc.divergence(u=qu.reshape(25, 33), v=qv.reshape(25, 33), dx=dx, dy=dy)
        total_div, total_qu, total_qv = np.trapz(div_2[::-1], q_da2.level[::-1], axis=0) * 10 ** 5, np.trapz(qu2[::-1], q_da2.level[::-1], axis=0) / 100, np.trapz(qv2[::-1], q_da2.level[::-1], axis=0) / 100
        shum_np4[:, :, ind2], u_np4[:, :, ind2], v_np4[:, :, ind2] = total_div, total_qu, total_qv
    hgt_decade, u_decade, v_decade = np.nanmean(hgt_np3, axis=(2)), np.nanmean(u_np3, axis=(2)), np.nanmean(v_np3, axis=(2))
    shum_decade, qu_decade, qv_decade = np.nanmean(shum_np4, axis=(2)), np.nanmean(u_np4, axis=(2)), np.nanmean(v_np4, axis=(2))
    return hgt_decade, u_decade, v_decade, shum_decade, qu_decade, qv_decade

def delta_circular(s_yr, e_yr, s_yr1, e_yr1):
    t_l = rolling_max_meiyu(1, s_yr, e_yr)
    t_l1 = rolling_max_meiyu(1, s_yr1, e_yr1)
    hgt_decade, u_decade, v_decade, shum_decade, qu_decade, qv_decade= circular(t_l, e_yr-s_yr+1)
    hgt_decade1, u_decade1, v_decade1, shum_decade1, qu_decade1, qv_decade1 = circular(t_l1, e_yr1-s_yr1+1)

    delta_hgt, delta_u, delta_v = hgt_decade - hgt_decade1, u_decade - u_decade1, v_decade - v_decade1
    delta_q, delta_qu, delta_qv = shum_decade - shum_decade1, qu_decade - qu_decade1, qv_decade - qv_decade1

    return delta_hgt, delta_u, delta_v, delta_q, delta_qu, delta_qv

# ax1[1,1].axis('off')
# ax2[1,1].axis('off')
# title_l1 = ['(a) 2013-2024 and 2000-2012 difference field', '(b) 2013-2024 and 1990-1999 difference field', '(c) 1990-1999 and 1980-1989 difference field']
# for ind1 in range(3):
#     ri, ci = ind1 // 2, ind1 % 2
#     if ind1 == 0:
#         delta_hgt, delta_u, delta_v, delta_q, delta_qu, delta_qv = delta_circular(2013,2024,2000,2012)
#     elif ind1 == 1:
#         delta_hgt, delta_u, delta_v, delta_q, delta_qu, delta_qv = delta_circular(2013, 2024, 1990, 1999)
#     elif ind1 == 2:
#         delta_hgt, delta_u, delta_v, delta_q, delta_qu, delta_qv = delta_circular(1990, 1999, 1980, 1989)
#     print(np.nanmax(delta_hgt), np.nanmin(delta_q))
#     print(np.nanmax(delta_q), np.nanmin(delta_q))
#
#     ax1[ri, ci].set_xticks(np.arange(80, 161, 20))
#     ax1[ri, ci].set_xticklabels(['80°E', '100°E', '120°E', '140°E', '160°E'])
#     ax1[ri, ci].set_yticks(np.arange(0, 61, 10))
#     ax1[ri, ci].set_yticklabels(['EQ','10°N', '20°N', '30°N', '40°N', '50°N','60°N'])
#     ax1[ri, ci].add_feature(cf.COASTLINE, edgecolor='k', alpha=0.5)
#     ax1[ri, ci].add_feature(cf.BORDERS, edgecolor='k', alpha=0.5)
#     lon2, lat2 = np.meshgrid(np.arange(80,161,2.5), np.arange(0,61,2.5))
#     rect = Rectangle((117, 29), 2, 2, edgecolor='red', facecolor='none', zorder=2)  # 9900fa  alpha=0.5,
#     ax1[ri, ci].add_patch(rect)
#     qi = ax1[ri, ci].quiver(lon2, lat2, delta_u[:, :], delta_v[:, :], angles='uv', pivot='tail', zorder=2, scale=120)  #
#     ax1[ri, ci].quiverkey(qi, 0.45 + 0.42 * ci, 0.9-0.42*ri, 8, label='8', labelpos='S', coordinates='figure', zorder=2)  # 0.45+0.44*i2
#     ci1 = ax1[ri, ci].contourf(lon2, lat2, delta_hgt/10, levels=np.arange(-10,11,2), zorder=1, cmap='GnBu',extend='both')  #
#     cb_posi = fig1.add_axes([0.48 + 0.42 * ci, 0.55-0.42*ri, 0.01, 0.3])  # 0.47+0.44*i2
#     cbi = plt.colorbar(ci1, cax=cb_posi, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#     cbi.ax.tick_params(labelsize=8)
#     ax1[ri, ci].set_title(title_l1[ind1], loc='left', fontsize=10)
#
#     ax2[ri, ci].set_xticks(np.arange(80, 161, 20))
#     ax2[ri, ci].set_xticklabels(['80°E', '100°E', '120°E', '140°E', '160°E'])
#     ax2[ri, ci].set_yticks(np.arange(0, 61, 10))
#     ax2[ri, ci].set_yticklabels(['EQ','10°N', '20°N', '30°N', '40°N', '50°N','60°N'])
#     ax2[ri, ci].add_feature(cf.COASTLINE, edgecolor='grey', alpha=0.5)
#     ax2[ri, ci].add_feature(cf.BORDERS, edgecolor='grey', alpha=0.5)
#     rect2 = Rectangle((117, 29), 2, 2, edgecolor='red', facecolor='none', zorder=2)  # 9900fa
#     ax2[ri, ci].add_patch(rect2)
#     qi2 = ax2[ri, ci].quiver(lon2, lat2, delta_qu[:, :], delta_qv[:, :], angles='uv', pivot='tail', zorder=2, scale=50)  #
#     ax2[ri, ci].quiverkey(qi2, 0.45 + 0.42 * ci, 0.9-0.42*ri, 2, label='2', labelpos='S', coordinates='figure', zorder=2)  # 0.45+0.44*i2
#     ci2 = ax2[ri, ci].contourf(lon2, lat2, delta_q, levels=np.arange(-20, 21, 4), zorder=1, cmap='coolwarm', extend='both')  #
#     cb_posi2 = fig2.add_axes([0.48 + 0.42 * ci, 0.55-0.42*ri, 0.01, 0.3])  # 0.47+0.44*i2
#     cbi2 = plt.colorbar(ci2, cax=cb_posi2, orientation='vertical', extend='neither', pad=0.02, fraction=0.1, shrink=0.8)
#     cbi2.ax.tick_params(labelsize=8)
#     ax2[ri, ci].set_title(title_l1[ind1], loc='left', fontsize=10)
# fig1.savefig('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/pic/年极值天气系统/1h_hgt_eventmeandelta0619.jpg', dpi=300)
# fig2.savefig('/data1/data/ERA5-daily/pressure_levels/SESR/歙县/pic/年极值天气系统/1h_water_vapor_eventmeandelta0619.jpg', dpi=300)
#plt.show()
