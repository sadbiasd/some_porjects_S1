import pandas as pd
import numpy as np
import xarray as xr
import metpy.constants as mpconstants
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import metpy.calc as mpcalc
from metpy.units import units
from cartopy.io.shapereader import Reader
import cartopy.crs as ccrs
from cartopy.mpl.ticker import (LongitudeFormatter, LatitudeFormatter, )
from sklearn.cluster import KMeans
from sklearn.cluster import SpectralClustering
from sklearn.metrics import *

def extract_data(time, years, lev, lat, lon):
    shum_list = []
    uwnd_list = []
    vwnd_list = []
    hgt_list = []

    for i in range(len(years)):
        time_sel = time[i]
        year = years[i]

        shum = xr.open_dataset(f'D:\\NCEP\\shum\\shum.{year}.nc')
        uwnd = xr.open_dataset(f'D:\\NCEP\\uwnd\\uwnd.{year}.nc')
        vwnd = xr.open_dataset(f'D:\\NCEP\\vwnd\\vwnd.{year}.nc')
        hgt = xr.open_dataset(f'D:\\NCEP\\hgt\\hgt.{year}.nc')

        shum_i = shum.sel(time=time_sel, level=lev, lat=lat, lon=lon)
        uwnd_i = uwnd.sel(time=time_sel, level=lev, lat=lat, lon=lon)
        vwnd_i = vwnd.sel(time=time_sel, level=lev, lat=lat, lon=lon)
        hgt_i = hgt.sel(time=time_sel, level=lev, lat=lat, lon=lon)

        shum_i_values = shum_i['shum'].values.reshape(len(lev), shum_i['lat'].shape[0], shum_i['lon'].shape[0])
        uwnd_i_values = uwnd_i['uwnd'].values.reshape(len(lev), shum_i['lat'].shape[0], shum_i['lon'].shape[0])
        vwnd_i_values = vwnd_i['vwnd'].values.reshape(len(lev), shum_i['lat'].shape[0], shum_i['lon'].shape[0])
        hgt_i_values = hgt_i['hgt'].values.reshape(len(lev), shum_i['lat'].shape[0], shum_i['lon'].shape[0])

        shum_list.append(shum_i_values)
        uwnd_list.append(uwnd_i_values)
        vwnd_list.append(vwnd_i_values)
        hgt_list.append(hgt_i_values)

    shum_values = np.array(shum_list)
    uwnd_values = np.array(uwnd_list)
    vwnd_values = np.array(vwnd_list)
    hgt_values = np.array(hgt_list)

    return shum_values, uwnd_values, vwnd_values, hgt_values

def total_column_water_vapor(time, shum_values, lev, lat, lon):
    total_column_wv = np.zeros((len(time), len(lat), len(lon)))

    lev_pa = lev.values * 100
    g = mpconstants.g.magnitude

    for i in range(len(time)):
        shum_i = shum_values[i, :, :, :]
        shum_i_rev = shum_i[::-1, :, :]
        W = (1 / g) * np.trapz(shum_i_rev, x=lev_pa[::-1], axis=0)
        total_column_wv[i, :, :] = W

    return total_column_wv

def water_vapor_flux_array(time, uwnd, vwnd, shum, lev, lat, lon):
    dx, dy = mpcalc.lat_lon_grid_deltas(lon, lat)

    array_all_div = np.zeros((len(time), uwnd.shape[2], uwnd.shape[3]))
    array_all_flux = np.zeros((len(time), uwnd.shape[2], uwnd.shape[3]))
    array_all_q_u = np.zeros((len(time), uwnd.shape[2], uwnd.shape[3]))
    array_all_q_v = np.zeros((len(time), uwnd.shape[2], uwnd.shape[3]))

    for i in range(uwnd.shape[0]):
        div_qv = np.zeros((lev.shape[0], lat.shape[0], lon.shape[0]))

        qv_u_daily = np.zeros((lev.shape[0], lat.shape[0], lon.shape[0]))
        qv_v_daily = np.zeros((lev.shape[0], lat.shape[0], lon.shape[0]))

        for j in range(lev.shape[0]):
            qv_u = uwnd[i, j, :, :] * shum[i, j, :, :] / (mpconstants.g * 10 ** -2)
            qv_u = qv_u * units('kg/(m*hPa*s)')  # g的单位为m/s2，换算为N/kg，再换算为10-2hPa·m2/kg,最终单层水汽通量的单位是kg/m?hPa?s
            qv_v = vwnd[i, j, :, :] * shum[i, j, :, :] / (mpconstants.g * 10 ** -2)
            qv_v = qv_v * units('kg/(m*hPa*s)')
            div_qv[j, :, :] = mpcalc.divergence(u=qv_u, v=qv_v, dx=dx, dy=dy)  # 单位是kg/m2?hPa?s

            qv_u_daily[j, :, :] = qv_u
            qv_v_daily[j, :, :] = qv_v

        total_div_qv = np.trapz(div_qv, lev[::-1], axis=0) * 10 ** 5  # 单位为10-5kg/(m**2*s)
        array_all_div[i, :, :] = total_div_qv

        total_q_u = np.trapz(qv_u_daily, lev[::-1], axis=0)  # 将单位kg/(m*s)
        total_q_v = np.trapz(qv_v_daily, lev[::-1], axis=0)

        array_all_q_u[i, :, :] = total_q_u
        array_all_q_v[i, :, :] = total_q_v

    return array_all_div, array_all_q_u, array_all_q_v

def plot_hgt_wind(ax, hgt_abn, l2, l3, shum_abn, qu_sum_pps_ave, qv_sum_pps_ave, uv_label):
    # print(np.max(np.array(hgt_abn)[12:36, 32:64]), np.min(np.array(hgt_abn)[12:36, 32:64]))
    # print(np.max(np.array(shum_abn)[12:36, 32:64]), np.min(np.array(shum_abn)[12:36, 32:64]))
    # max_area = np.max(np.nan_to_num(hgt_abn[12:36, 32:64]))
    # min_area = np.min(np.nan_to_num(hgt_abn[12:36, 32:64]))
    # max = (int(max_area / 100) * 100 + 100.001) / 10
    # min = (int(min_area / 100) * 100) / 10
    # interval = int((max - min) / 20)
    lat0 = lat
    lon0 = lon
    lon1, lat1 = np.meshgrid(lon0, lat0)

    ax.set_extent([80, 160, 0, 60])
    ax.set_xticks(np.arange(80, 161, 20), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(0, 61, 10), crs=ccrs.PlateCarree())
    xticks_str = ['80°E', '100°E', '120°E', '140°E', '160°E']
    ax.set_xticklabels(xticks_str, fontsize=11)
    yticks_str = ['EQ°N', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N']
    ax.set_yticklabels(yticks_str, fontsize=11)
    plt.ylim(0, 60)
    # my_class.readshapefile('bou2_4l.shp', linewidth=1, ax=ax)
    # ax.add_geometries(Reader('D:/地理信息/地理信息/river1.shp').geometries(), ccrs.PlateCarree(),
    #                   facecolor='none', edgecolor='b',
    #                   linewidth=0.5)
    ax.add_geometries(Reader('D:/laptop/地理信息/china1.shp').geometries(), ccrs.PlateCarree(),
                       facecolor='none', edgecolor='k',
                      linewidth=0.8)
    ax.add_geometries(Reader('D:/laptop/地理信息/china2.shp').geometries(), ccrs.PlateCarree(),
                      facecolor='none', edgecolor='k',
                      linewidth=0.1)
    ax.add_geometries(Reader('D:/laptop/地理信息/ne_10m_land.shp').geometries(),
                      ccrs.PlateCarree(),
                      facecolor='none', edgecolor='k',
                      linewidth=0.8)
    # ax.add_geometries(Reader('D:\\歙县项目\\basin_shp\\merged_shapefile_4326.shp').geometries(),
    #                   ccrs.PlateCarree(),
    #                   facecolor='none', edgecolor='green',
    #                   linewidth=1)

    color = ["#3c86ff", '#55afff', '#75d3ff', '#99eaff', '#bbf9ff', '#ffffff',
             '#fff0bb', '#ffd699', '#ffac76', '#FF9B6C', '#ff7855', '#ff3f3f']  # 11

    c11 = ax.contourf(lon1, lat1, shum_abn, extend='both', transform=ccrs.PlateCarree(), cmap='GnBu',
                      levels=l3)

    ct = ax.contour(lon1, lat1, hgt_abn, levels=l2, colors='k', linewidths=1, transform=ccrs.PlateCarree())
    ax.clabel(ct, inline=True, fontsize=12, fmt='%.0f')
    cbar = plt.colorbar(c11, aspect=20, fraction=.0355, pad=0.03)

    cbar.set_ticks(l3)  # 设置colorbar范围和刻度标记间隔

    h1 = ax.quiver(lon1, lat1, qu_sum_pps_ave, qv_sum_pps_ave,  # X,Y,U,V 确定位置和对应的风速
                   width=0.002,  # 箭杆箭身宽度
                   scale=120,  # 箭杆长度,参数scale越小箭头越长
                   pivot='tail'  # 箭头的其实位置，这里表示从点起，还有点在中心的‘mid’
                   )

    ax.quiverkey(h1,  # 传入quiver句柄
                 X=0.98, Y=1.06,  # 确定 label 所在位置，都限制在[0,1]之间
                 U=uv_label,  # 参考箭头长度 表示20。
                 angle=0,  # 参考箭头摆放角度。默认为0，即水平摆放
                 label=f'{uv_label}',  # 箭头的补充：label的内容  +
                 labelpos='S',  # label在参考箭头的哪个方向; S表示南边
                 color='k', labelcolor='k',  # 箭头颜色 + label的颜色
                 )
    ax.tick_params(axis='both', labelsize=14)
    cbar.ax.tick_params(labelsize=14)
    ax.add_patch(plt.Rectangle(
        (115, 30),  # 左下角坐标 (经度, 纬度)
        4,  # 经度跨度
        4,  # 纬度跨度
        color="tab:red",
        fill=False,
        linewidth=1,
        ls='--'
    ))

def paint(ax, q_u, q_v, div, l2, q_uv_label):
    ax.set_extent([80, 160, 0, 60])

    color = ["#171cf7", "#2856ff", "#3c86ff", '#55afff', '#75d3ff', '#99eaff', '#bbf9ff', '#ffffff',
             '#fff0bb', '#ffd699', '#ffac76', '#FF9B6C', '#ff7855', '#ff3f3f']  # 13

    ax.add_geometries(Reader('D:/laptop/地理信息/china1.shp').geometries(), ccrs.PlateCarree(),
                       facecolor='none', edgecolor='k',
                      linewidth=0.8)
    ax.add_geometries(Reader('D:/laptop/地理信息/china2.shp').geometries(), ccrs.PlateCarree(),
                      facecolor='none', edgecolor='k',
                      linewidth=0.1)
    ax.add_geometries(Reader('D:/laptop/地理信息/ne_10m_land.shp').geometries(),
                      ccrs.PlateCarree(),
                      facecolor='none', edgecolor='k',
                      linewidth=0.8)
    # ax.add_geometries(Reader('D:\\歙县项目\\basin_shp\\merged_shapefile_4326.shp').geometries(),
    #                   ccrs.PlateCarree(),
    #                   facecolor='none', edgecolor='green',
    #                   linewidth=1)

    ax.set_xticks(np.arange(80, 161, 20), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(0, 61, 10), crs=ccrs.PlateCarree())

    lon_formatter = LongitudeFormatter()
    lat_formatter = LatitudeFormatter()
    ax.xaxis.set_major_formatter(lon_formatter)
    ax.yaxis.set_major_formatter(lat_formatter)
    xticks_str = ['80°E', '100°E', '120°E', '140°E', '160°E']
    ax.set_xticklabels(xticks_str, fontsize=11)
    yticks_str = ['EQ°N', '10°N', '20°N', '30°N', '40°N', '50°N', '60°N']
    ax.set_yticklabels(yticks_str, fontsize=11)
    plt.ylim(0, 60)

    l2 = l2

    c11 = ax.contourf(lon, lat, div, extend='both', transform=ccrs.PlateCarree(), cmap='coolwarm',
                      levels=l2)

    cbar = plt.colorbar(c11, aspect=20, fraction=.0355, pad=0.03)
    cbar.set_ticks(l2)

    h1 = ax.quiver(lon, lat, q_u, q_v, width=0.003,
                   transform=ccrs.PlateCarree(), scale=3500)

    ax.quiverkey(h1,  # 传入quiver句柄
                 X=0.98, Y=1.06,  # 确定 label 所在位置，都限制在[0,1]之间
                 U=q_uv_label,  # 参考箭头长度 表示20。
                 angle=0,  # 参考箭头摆放角度。默认为0，即水平摆放
                 label=f'{q_uv_label}',  # 箭头的补充：label的内容  +
                 labelpos='S',  # label在参考箭头的哪个方向; S表示南边
                 color='k', labelcolor='k',  # 箭头颜色 + label的颜色
                 )
    ax.tick_params(axis='both', labelsize=14)
    cbar.ax.tick_params(labelsize=14)
    ax.add_patch(plt.Rectangle(
        (115, 30),  # 左下角坐标 (经度, 纬度)
        4,  # 经度跨度
        4,  # 纬度跨度
        color="tab:red",
        fill=False,
        linewidth=1,
        ls='--'
    ))

# 读取日降雨数据
# '''
shexian_stations = pd.read_excel('新安江流域-逐日降雨 1951-2024 的副本.xlsx')
# shexian_stations.drop('临溪', axis=1, inplace=True)
shexian_stations['tm'] = pd.to_datetime(shexian_stations['tm'])
shexian_stations.set_index('tm', inplace=True)
shexian_stations.replace('*', np.nan, inplace=True)
shexian_stations.index = shexian_stations.index.normalize()
shexian_stations = shexian_stations[shexian_stations.index.year >= 1980]
shexian_stations = shexian_stations.drop(['屯溪', '王村', '黄备'], axis=1)

# shexian_stations_summer = shexian_stations[shexian_stations.index.month.isin([6, 7, 8])]
shexian_stations_summer = shexian_stations[
    ((shexian_stations.index.month == 6) & (shexian_stations.index.day >= 15)) |
    ((shexian_stations.index.month == 7) & (shexian_stations.index.day <= 10))
]

rain_threshold = shexian_stations_summer >= 50
rain_above_50_count = rain_threshold.sum(axis=1)
rainstorm_event_1980_2024 = shexian_stations_summer[rain_above_50_count >= 1]
# print(rainstorm_event)

# rainstorm_event_1980_2024 = pd.read_csv('聚类结果/暴雨站点大于等于1定义为区域暴雨/1980-2023暴雨事件.csv', index_col=0)
rainstorm_event_1980_2024.index = pd.to_datetime(rainstorm_event_1980_2024.index)
rainstorm_event_1980_2024_dates = rainstorm_event_1980_2024.index
rainstorm_event_1980_2024_years = rainstorm_event_1980_2024.index.year

rain_storm_event_1980s = rainstorm_event_1980_2024[
    (rainstorm_event_1980_2024.index.year >= 1980) &
    (rainstorm_event_1980_2024.index.year <= 1989)
]
# rain_storm_event_before2010 = rainstorm_event[rainstorm_event.index.year <= 2000]
# rain_storm_event_after2010 = rainstorm_event[rainstorm_event.index.year > 2000]
# print(rain_storm_event_before2010)
# print(rain_storm_event_after2010)

summer_period_dates = shexian_stations_summer.index
rain_storm_event_1980s_dates = rain_storm_event_1980s.index
# rain_storm_event_before2010_dates = rain_storm_event_before2010.index
# rain_storm_event_after2010_dates = rain_storm_event_after2010.index
summer_period_years = summer_period_dates.year.values
rain_storm_event_1980s_years = rain_storm_event_1980s_dates.year.values
# rain_storm_event_before2010_years = rain_storm_event_before2010_dates.year.values
# rain_storm_event_after2010_years = rain_storm_event_after2010_dates.year.values
# '''

# 读取高空数据
# '''
shum = xr.open_dataset('D:\\NCEP\\shum\\shum.1980.nc')
shum = shum.sel(lat=slice(60, 0), lon=slice(80, 160))
print(shum)
shum_attrs = shum['shum'].attrs
lat = shum.lat
lon = shum.lon
lev = shum.level
# print(lev)

lat_region = np.arange(35, 22.5, -2.5).round(1)
lon_region = np.arange(110, 127.5, 2.5).round(1)
shum_values, uwnd_values, vwnd_values, hgt_values = extract_data(rain_storm_event_1980s_dates, rain_storm_event_1980s_years,
                                                                 [1000, 925, 850, 700, 600, 500, 400, 300], lat_region, lon_region)
# '''

# 计算整层水汽
# '''
total_shum = total_column_water_vapor(rain_storm_event_1980s_dates, shum_values, lev, lat_region, lon_region)

# shum_values_summer, uwnd_values_summer, vwnd_values_summer, hgt_values_summer = extract_data(rainstorm_event_1980_2024_dates, rainstorm_event_1980_2024_years,
#                                                                                              lev, lat, lon)
# total_shum_summer = total_column_water_vapor(rainstorm_event_1980_2024_dates,
#                                              shum_values_summer, lev, lat, lon)
# total_div_summer, total_q_u_summer, total_q_v_summer = water_vapor_flux_array(rainstorm_event_1980_2024_dates,
#                                                                               uwnd_values_summer, vwnd_values_summer,
#                                                                               shum_values_summer,
#                                                                               lev, lat, lon)
# '''

# 进行聚类
'''
wind_data = []
for i in range(len(rain_storm_event_1980s_dates)):
    uwnd_reg = uwnd_values[i, :, :, :]
    # print(uwnd_reg.shape)
    # print(uwnd_reg.shape[0])# 第一次35:31, 115:122  第二次34:28, 112:123
    vwnd_reg = vwnd_values[i, :, :, :]
    # total_shum_reg = total_shum[i, :, :]
    hgt_reg = hgt_values[i, :, :, :]

    num1 = uwnd_reg.size  # num1 = 5 * 6 * 7 = 210
    uwnd_flat = uwnd_reg.reshape(num1)
    vwnd_flat = vwnd_reg.reshape(num1)
    hgt_flat = hgt_reg.reshape(num1)

    # num2 = total_shum_reg.size  # num2 = 6 * 7 = 42
    # total_shum_flat = total_shum_reg.reshape(num2)

    wind_reg = np.concatenate((uwnd_flat, vwnd_flat, hgt_flat))
    wind_data.append(wind_reg)

wind_data = np.array(wind_data)

for i in range(wind_data.shape[1]):
    feature_min = np.min(wind_data[:, i])
    feature_max = np.max(wind_data[:, i])
    wind_data[:, i] = (wind_data[:, i] - feature_min) / (feature_max - feature_min)
#
meandistortions = []
for j in range(2, 8):
    Kmeans = KMeans(n_clusters=j, init='k-means++', n_init=50, max_iter=300, random_state=213)
    Kmeans.fit(wind_data)
    # print(Kmeans.labels_)
    score = calinski_harabasz_score(wind_data, Kmeans.labels_)
    sc = silhouette_score(wind_data, Kmeans.labels_)
    meandistortions.append(sum(np.min(cdist(wind_data, Kmeans.cluster_centers_, 'euclidean'), axis=1)) / wind_data.shape[0])
    print(j)
    print(score)
    print(sc)
#
plt.plot(range(2, 8), meandistortions, 'bx-')
plt.grid(True)
plt.xlabel('Number of clusters')
plt.ylabel('Average within-cluster sum of squares')
plt.title('Elbow for Kmeans clustering')
plt.show()

num = 3
Kmeans = KMeans(n_clusters=num, init='k-means++', n_init=50, max_iter=300, random_state=213)
Kmeans.fit(wind_data)

rain_storm_event_1980s.reset_index(inplace=True)
for j in np.arange(num):
    data_type = rain_storm_event_1980s.values[Kmeans.labels_ == j]
    type = rain_storm_event_1980s_dates[Kmeans.labels_ == j]
    hgt_data1 = []
    uwnd_data1 = []
    vwnd_data1 = []
    df = pd.DataFrame(data_type)
    print(df)
    df.to_csv('D:/歙县项目/聚类结果/暴雨站点大于等于1定义为区域暴雨/1980-1989年梅雨季暴雨事件分型_type_' + str(j) + f'({num}type,风、位势高度聚类).csv')
'''

# 画出聚类结果图
# '''
letter = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm']
num = 3
len_df = 0
for j in range(num):
    df_len = pd.read_csv(f"D:\\歙县项目\\聚类结果\\暴雨站点大于等于1定义为区域暴雨\\1980-1989年梅雨季暴雨事件分型_type_{j}({num}type,风、位势高度聚类).csv")
    len_df = len_df + len(df_len)
print(len_df)

fig = plt.figure(figsize=(8 * 3, 6 * 2), dpi=300)
for j in range(6):
    if j % 3 == 0:
        df = pd.read_csv(f"D:\\歙县项目\\聚类结果\\暴雨站点大于等于1定义为区域暴雨\\1980-1989年梅雨季暴雨事件分型_type_0(3type,风、位势高度聚类).csv", index_col=0)
    elif j % 3 == 1:
        df = pd.read_csv(f"D:\\歙县项目\\聚类结果\\暴雨站点大于等于1定义为区域暴雨\\1980-1989年梅雨季暴雨事件分型_type_1(3type,风、位势高度聚类).csv", index_col=0)
    else:
        df = pd.read_csv(f"D:\\歙县项目\\聚类结果\\暴雨站点大于等于1定义为区域暴雨\\1980-1989年梅雨季暴雨事件分型_type_2(3type,风、位势高度聚类).csv", index_col=0)

    df.index = pd.to_datetime(df.index)
    type_dates = df.index
    type_years = df.index.year
    print(type_years)

    shum_values, uwnd_values, vwnd_values, hgt_values = extract_data(type_dates, type_years, lev, lat, lon)
    total_shum_j = total_column_water_vapor(type_dates, shum_values, lev, lat, lon)
    total_div_j, total_q_u_j, total_q_v_j = water_vapor_flux_array(type_dates, uwnd_values, vwnd_values, shum_values, lev, lat, lon)

    # shum_values_summer, uwnd_values_summer, vwnd_values_summer, hgt_values_summer = extract_data(rain_storm_event_1980s_dates, rain_storm_event_1980s_years,
    #                                                                                              lev, lat, lon)
    # total_shum_summer = total_column_water_vapor(rain_storm_event_1980s_dates,
    #                                              shum_values_summer, lev, lat, lon)
    # total_div_summer, total_q_u_summer, total_q_v_summer = water_vapor_flux_array(rain_storm_event_1980s_dates,
    #                                                                               uwnd_values_summer, vwnd_values_summer, shum_values_summer,
    #                                                                               lev, lat, lon)

    total_div_j_mean = np.mean(total_div_j, axis=0)
    total_q_u_j_mean = np.mean(total_q_u_j, axis=0)
    total_q_v_j_mean = np.mean(total_q_v_j, axis=0)
    total_shum_j_mean = np.mean(total_shum_j, axis=0)
    # total_div_summer_mean = np.mean(total_div_summer, axis=0)
    # total_q_u_summer_mean = np.mean(total_q_u_summer, axis=0)
    # total_q_v_summer_mean = np.mean(total_q_v_summer, axis=0)
    # total_shum_summer_mean = np.mean(total_shum_summer, axis=0)

    hgt_values_850 = np.mean(hgt_values[:, 2, :, :], axis=0)
    uwnd_values_850 = np.mean(uwnd_values[:, 2, :, :], axis=0)
    vwnd_values_850 = np.mean(vwnd_values[:, 2, :, :], axis=0)
    # print(np.max(total_shum_j_mean), np.max(hgt_values_850))
    # print(np.min(total_shum_j_mean), np.min(hgt_values_850))
    # hgt_values_summer_850 = np.mean(hgt_values_summer[:, 2, :, :], axis=0)
    # uwnd_values_summer_850 = np.mean(uwnd_values_summer[:, 2, :, :], axis=0)
    # vwnd_values_summer_850 = np.mean(vwnd_values_summer[:, 2, :, :], axis=0)

    # hgt_diff = hgt_values_850 - hgt_values_summer_850
    # uwnd_diff = uwnd_values_850 - uwnd_values_summer_850
    # vwnd_diff = vwnd_values_850 - vwnd_values_summer_850
    # total_shum_mean_diff = total_shum_j_mean - total_shum_summer_mean
    # total_div_mean_diff = total_div_j_mean - total_div_summer_mean
    # total_q_u_mean_diff = total_q_u_j_mean - total_q_u_summer_mean
    # total_q_v_mean_diff = total_q_v_j_mean - total_q_v_summer_mean

    l1 = np.arange(1400, 1550, 20)  # 850hPa
    l2 = np.arange(-18, 21, 3)
    l3 = np.arange(20, 110, 10)

    # l_hgt_diff_1 = np.arange(-16, 20, 4)
    # # l_hgt_diff_2 = np.arange(-100, 80, 20)
    # # l_hgt = [l_hgt_diff_1, l_hgt_diff_2]
    # uv_label = 1
    # l_shum_diff = np.arange(-6, 7, 1)
    # l_div_diff = np.arange(-30, 31, 6)
    # q_uv_label = 100

    # print(hgt_diff)
    # print(np.mean(hgt_diff), np.max(hgt_diff), np.min(hgt_diff))
    # print('hgt----------')
    # # print(uwnd_diff)
    # print(np.mean(uwnd_diff), np.max(uwnd_diff), np.min(uwnd_diff))
    # print('uwnd----------')
    # # print(vwnd_diff)
    # print(np.mean(vwnd_diff), np.max(vwnd_diff), np.min(vwnd_diff))
    # print('vwnd----------')
    # # print(total_shum_mean_diff)
    # print(np.mean(total_shum_mean_diff), np.max(total_shum_mean_diff), np.min(total_shum_mean_diff))
    # print('shum----------')
    # # print(total_div_mean_diff)
    # print(np.mean(total_div_mean_diff), np.max(total_div_mean_diff), np.min(total_div_mean_diff))
    # print('div----------')
    # # print(total_q_u_mean_diff)
    # print(np.mean(total_q_u_mean_diff), np.max(total_q_u_mean_diff), np.min(total_q_u_mean_diff))
    # print('q_u----------')
    # # print(total_q_v_mean_diff)
    # print(np.mean(total_q_v_mean_diff), np.max(total_q_v_mean_diff), np.min(total_q_v_mean_diff))
    # print('q_v----------')

    percent = round(len(df) / len_df * 100)

    ax1 = fig.add_subplot(2, 3, j+1, projection=ccrs.PlateCarree())
    ax1.set_title(f'({letter[j]}){percent}%', loc='left', fontsize=16)

    if j <= 2:
        plot_hgt_wind(ax1, hgt_values_850, l1, l3, total_shum_j_mean, uwnd_values_850, vwnd_values_850, 20)
    else:
        paint(ax1, total_q_u_j_mean, total_q_v_j_mean, total_div_j_mean, l2, 200)

plt.tight_layout(pad=1.0, h_pad=0.1, w_pad=0.1)
plt.savefig(f"D:\\歙县项目\\图片\\聚类结果\\暴雨站点大于等于1定义为区域暴雨\\1980-1989年梅雨季3类结果(风、位势高度聚类).jpg", bbox_inches='tight')
plt.show()
# '''




