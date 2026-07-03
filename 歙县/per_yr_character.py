# -*- coding：utf-8 -*-
import pandas as pd
import numpy as np
import os
import xarray as xr
import matplotlib.pyplot as plt
import geopandas as gpd
import pywt
from scipy.fftpack import fft
from eofs.standard import Eof
from scipy.interpolate import Rbf
import cartopy.crs as ccrs
import cartopy.feature as cf
from scipy.ndimage import gaussian_filter
import rioxarray as rio
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import scipy.stats as stats
import matplotlib
matplotlib.use('TkAgg')
plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

shp_1 = gpd.read_file(r'D:\pythonProject5\歙县\basin_shp1\歙县工程\研究区1_4326.shp')
shp_ = gpd.read_file(r'D:\pythonProject5\歙县\basin_shp1\basin_shp\merged_shapefile_4326.shp')
#sta_ = pd.read_csv(r'D:\pythonProject5\歙县\站点经纬度.csv')
#lon_, lat_ = [118.33,118.29,118.2,118.53,118.53,118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44],[29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75,30.01,30.05,30,30.16,29.86]
lon_, lat_ = [118.4,118.32,118.59,118.225,118.4,118.42],[29.95,30,30.1,29.98,29.92,29.77]
lon, lat = np.meshgrid(lon_, lat_)
dir_ = r'D:\pythonProject5\歙县\20250219-年极值序列分析结果\站点降水年极值'#r'D:\pythonProject5\歙县\20250219-年极值序列分析结果\流域降水年极值'#
fi_li = os.listdir(dir_)
fi_num = [1,4,7,0,3,2,5,6,8]#[1,3,5,7,8,0,2,4,6]
col_name = ['屯溪max', '潜口max', '洽舍max', '黄备max', '伏岭下max','大源max', '呈川max', '王村max', '溪头max', '新田max', '许村max','杨溪max', '渔梁max']#['布设水max', '富资水max', '扬之水max', '丰乐河max', '练江区间max', '新安江区间max']#'临溪max',
ti_name = ['屯溪max-tm', '潜口max-tm', '洽舍max-tm',  '黄备max-tm', '伏岭下max-tm','大源max-tm', '呈川max-tm', '王村max-tm', '溪头max-tm', '新田max-tm', '许村max-tm','杨溪max-tm', '渔梁max-tm']#['布设水max-tm', '富资水max-tm', '扬之水max-tm', '丰乐河max-tm', '练江区间max-tm', '新安江区间max-tm']#'临溪max-tm',
figi_num = ['(a) 1h','(b) 3h','(c) 6h','(d) 12h','(e) 24h','(f) 1d','(g) 3d','(h) 5d','(i) 7d']#['1h','3h','6h','12h','24h','1d','3d','5d','7d']
#yr_ =np.arange(0,44,1)
for ind_1 , ci in enumerate(col_name):
    fig_, ax_ = plt.subplots(3, 3, figsize=(15, 12))  #, subplot_kw={'projection': ccrs.PlateCarree()}
    plt.subplots_adjust(wspace=0.2, hspace=0.3)

    for ind_2, ind_ in enumerate(fi_num):
        coli, ri = ind_2 % 3, ind_2 // 3
        s_l, p_l = [], []
        # 单站趋势分布
    #for ind_1, ci in enumerate(col_name):
        pre_ = pd.read_excel(os.path.join(dir_, fi_li[ind_]), usecols=[ci])
        ti_ = pd.read_excel(os.path.join(dir_, fi_li[ind_]), usecols=[ti_name[ind_1]])
        pre_2, ti_2 = pre_.iloc[29:], ti_.iloc[29:]#
        pre_1, ti_1 = pre_2.dropna(), ti_2.dropna()#
        print(pre_1)
        x_yr1 = pd.to_datetime(ti_1[ti_name[ind_1]])
        x_yr = x_yr1.dt.year
        # pre_2 = pre_1[col_name[0]].values*(82.96/2022.84) + pre_1[col_name[1]].values*(170.26/2022.84) + pre_1[col_name[2]].values*(590.48/2022.84) + pre_1[col_name[3]].values*(289.51/2022.84) + pre_1[col_name[4]].values*(456.5/2022.84) + pre_1[col_name[5]].values*(433.13/2022.84)
        # print(pre_2)
        #fft
        # # 执行 FFT
        # N = len(x_yr)  # 数据点数
        # T = 1  # 采样间隔（1 年）
        # fft_values = fft(pre_1[ci].values)  # 计算 FFT
        # frequencies = np.fft.fftfreq(N, T)  # 计算频率
        #
        # # 计算功率谱
        # power_spectrum = np.abs(fft_values[:N // 2]) ** 2  # 取前半部分
        # freqs = frequencies[:N // 2]  # 只取正频率部分
        #
        # # 绘制功率谱
        # plt.figure(figsize=(8, 4))
        # plt.plot(1 / freqs[1:], power_spectrum[1:], 'o-', label="功率谱")  # 1/freq 转换为周期
        # plt.xlabel("周期（年）")
        # plt.ylabel("功率谱强度")
        # plt.title("FFT 功率谱分析")
        # plt.legend()
        # plt.grid()
        # plt.show()

        #cwt
    #     coeefs, freqs = pywt.cwt(pre_2, np.arange(1,50), 'cmor') #Morlet 小波（cmor） 是复数小波，适用于周期信号分析，常用于气象、水文、经济数据的周期性分析。
    #     aci = ax_[ri, coli].contourf(x_yr, 1/freqs, np.abs(coeefs),cmap='viridis',levels=50)
    #     # ax_[ri,coli].set_xticks(np.arange(0,len(x_yr), 10))
    #     # ax_[ri, coli].set_xticklabels([x_yr[i] for i in range(0, len(x_yr),10)], fontsize=8)
    #     # ax_[ri, coli].set_yticks(np.arange(0, 51, 10))
    #     # ax_[ri, coli].set_yticklabels([0,10,20,30,40,50], fontsize=8)
    #     ax_[ri, coli].tick_params(axis='both', labelsize=8)
    #     ax_[ri, coli].set_title(figi_num[ind_2], loc='left', fontsize=8)
    #     if ri == 2:
    #         ax_[ri, coli].set_xlabel('年份', fontsize=8)
    #     if coli == 0:
    #         ax_[ri, coli].set_ylabel('周期/年', fontsize=8)
    #
    # ax1 = fig_.add_axes([0.92,0.15,0.01,0.68])
    # cb1 = plt.colorbar(aci, cax=ax1, orientation='vertical')
    # cb1.ax.tick_params(labelsize=8)
    # plt.savefig(os.path.join(r'D:\pythonProject5\歙县\pic', 'basin_sequence.jpg'), dpi=300)
    # plt.show()
        #ax_[ri, coli].plot(x_yr, pre_1[ci].values,color='k',marker='o',markersize=2.5)
    # #plt.show()
    #
        mi, si = LinearRegression(), StandardScaler()
        y_, x_ = si.fit_transform(pre_1[ci].values.reshape(-1,1)).flatten(), x_yr.values.reshape(-1,1)
        mi.fit(x_, y_)
        inter_, slope_ = mi.intercept_, mi.coef_[0]
        y_1 = mi.predict(x_)
        y_2 = si.inverse_transform(y_1.reshape(-1,1)).flatten()
        ax_[ri, coli].plot(x_yr, y_2, color='red')
        ax_[ri, coli].plot(x_yr, pre_1, color='k')

        slope1, intercept1, r_value1, p_value1, std_err1 = stats.linregress(x_.flatten(), y_)
#         s_l.append(slope1), p_l.append(p_value1)
#     size = np.abs(s_l) / np.max(np.abs(s_l)) * 100#0.1
#     for ind_3, (si, pi) in enumerate(zip(s_l, p_l)):
#         if si > 0:
#             if pi <= 0.1:
#                 ax_[ri, coli].scatter(lon_[ind_3], lat_[ind_3], s=size[ind_3], marker='^', color='#fa4224', edgecolor='k')
#             else:
#                 ax_[ri, coli].scatter(lon_[ind_3], lat_[ind_3], s=size[ind_3], marker='^', facecolor='none', edgecolor='k')
#         else:
#             if pi <= 0.1:
#                 ax_[ri, coli].scatter(lon_[ind_3], lat_[ind_3], s=size[ind_3], marker='v', color='#069af3', edgecolor='k')
#             else:
#                 ax_[ri, coli].scatter(lon_[ind_3], lat_[ind_3], s=size[ind_3], marker='v', facecolor='none', edgecolor='k')
#     ax_[ri, coli].set_title(figi_num[ind_2], loc='left', fontsize=14)
#     ax_[ri, coli].set_extent([118, 119, 29.5, 30.3], crs=ccrs.PlateCarree())  # 20 85 40 115
#     ax_[ri, coli].set_xticks([118,118.5,119])
#     ax_[ri, coli].set_xticklabels(['118°E', '118.5°E', '119°E'], fontsize=12)
#     ax_[ri, coli].set_yticks([29.5,29.9,30.3])
#     ax_[ri, coli].set_yticklabels(['29.5°N', '29.9°N', '30.3°N'], fontsize=12)
#     shp1_feature = cf.ShapelyFeature(shp_1.geometry, ccrs.PlateCarree(), edgecolor='grey', facecolor='none', zorder=1)
#     ax_[ri, coli].add_feature(shp1_feature)
# # 定义 4 种不同的标记样式
# markers = ['^', 'v', '^', 'v']  # 圆形、方形、三角形、菱形
# labels = ['上升显著', '下降显著', '上升不显著', '下降不显著']  # 对应图例名称
# colors = ['#fa4224', '#069af3', 'none', 'none']  # 颜色
# color1 = ['#fa4224', '#069af3', '#fa4224', '#069af3']  # 颜色
# # **手动创建用于图例的 scatter 对象**
# legend_handles = [plt.Line2D([0], [0], marker=markers[i], color='k',linestyle='None', markerfacecolor=colors[i], markersize=8, label=labels[i]) for i in [0,2,1,3]]#取消横线,
# # 添加图例
# fig_.legend(handles=legend_handles, ncol=4, loc='upper center', fontsize=12, bbox_to_anchor=(0.5,0.95))
# plt.savefig(os.path.join(r'D:\pythonProject5\歙县\pic','basin_trend_dis_0425.jpg'), dpi=300)
# plt.show()
        if p_value1 <= 0.05:
            equation_ = f'y = {slope_: .2f}x+{inter_: .2f} **\np_value = {p_value1: .2f}'
        elif 0.05 <= p_value1 <= 0.1:
            equation_ = f'y = {slope_: .2f}x+{inter_: .2f} *\np_value = {p_value1: .2f}'
        elif p_value1 >= 0.1:
            equation_ = f'y = {slope_: .2f}x+{inter_: .2f}\np_value = {p_value1: .2f}'
        ax_[ri, coli].text(0.97, 0.97, equation_, ha='right', va='top', transform=ax_[ri, coli].transAxes, fontsize=12, color='black', bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))
        ax_[ri, coli].set_title(figi_num[ind_2], loc='left',fontsize=14)
        # ax_[ri, coli].set_xticklabels(fontsize=8)
        # ax_[ri, coli].set_yticklabels(fontsize=8)
        ax_[ri, coli].tick_params(axis='both',labelsize=14)
        if ri == 2:
            ax_[ri, coli].set_xlabel('年份',fontsize=14)
        if coli == 0:
            ax_[ri, coli].set_ylabel('降水量/mm', fontsize=14)

        pre_1['bini']= (x_yr // 10) *10
        pre_mean = pre_1.groupby('bini')[ci].mean()
        print(pre_mean)
        for dei, mean_values in pre_mean.items():
            deci = pre_1[pre_1['bini'] == dei]
            print(dei)
            if dei == pre_1['bini'].iloc[0]:
                stai, endi = dei + (10-len(deci)), dei+9
                print(stai, endi)
            elif dei == pre_1['bini'].iloc[-1]:
                stai, endi = dei, dei + len(deci) -1
                print(stai, endi)
            else:
                stai, endi = dei, dei + 9
        # pre_mean2 = pre_mean[col_name[0]].values * (82.96 / 2022.84) + pre_mean[col_name[1]].values * ( 170.26 / 2022.84) + pre_mean[col_name[2]].values * (590.48 / 2022.84) + pre_mean[
        #                 col_name[3]].values * (289.51 / 2022.84) + pre_mean[col_name[4]].values * (456.5 / 2022.84) + pre_mean[col_name[5]].values * (433.13 / 2022.84)
        # sta_yr, end_yr = [1980,1990,2000,2010,2020], [1989,1999,2009,2019,2023]#1976,1979
        # for ind_3, pre_meani in enumerate(pre_mean2):
            ax_[ri, coli].hlines(mean_values, stai, endi,colors='blue')#pre_meani, sta_yr[ind_3], end_yr[ind_3]
    plt.savefig(os.path.join(r'D:\pythonProject5\歙县\pic', '%s_0425.jpg')%(ci), dpi=300)
    plt.show()

#eofs
# for ind1, fi_lii in enumerate(fi_li) :
#     pre_ = pd.read_excel(os.path.join(dir_, fi_lii), usecols=col_name)
#     pre_1 = pre_.iloc[29:]
#
#     solver = Eof(pre_1.values)
#     eof_modes = solver.eofs()  # 空间模态
#     pc_modes = solver.pcs()  # 时间主成分
#     variance_fraction = solver.varianceFraction()  # 解释方差
#
#     figi, axi = plt.subplots(2,2, figsize=(8,8), subplot_kw={'projection': ccrs.PlateCarree()})
#     lon_1, lat_1 = np.linspace(118,119,200), np.linspace(29.5,30.5,200)
#     lon1, lat1 = np.meshgrid(lon_1, lat_1)
#     rbf = Rbf(lon_, lat_, eof_modes[0,:], function='linear')
#     z = rbf(lon1, lat1)
#     # z_gdf = gpd.GeoDataFrame()
#     z_da = xr.DataArray(z, coords=[lat_1, lon_1], dims=['lat', 'lon'])
#     z_da = z_da.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
#     z_da = z_da.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
#     # geometries = shp3.geometry.values
#     z_clip = z_da.rio.clip(shp_.geometry.values, shp_.crs, drop=True)
#     #print(z_da.values.max(), z_da.values.min())
#     lat_clip, lon_clip = z_clip['lat'].values, z_clip['lon'].values
#     lonclip, latclip = np.meshgrid(lon_clip, lat_clip)
#     axi[0,0].set_extent([118, 119, 29.5, 30.3], crs=ccrs.PlateCarree())  # 20 85 40 115
#     axi[0,0].set_xticks([118,118.5,119])
#     axi[0,0].set_xticklabels(['118°E', '118.5°E', '119°E'], fontsize=8)
#     axi[0,0].set_yticks([29.5,29.9,30.3])
#     axi[0,0].set_yticklabels(['29.5°N', '29.9°N', '30.3°N'], fontsize=8)
#     ac1 = axi[0,0].contourf(lonclip, latclip, z_clip,levels=[-0.9,-0.6,-0.3,0,0.3,0.6,0.9],cmap='coolwarm', transform=ccrs.PlateCarree())
#     shp1_feature = cf.ShapelyFeature(shp_1.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
#     axi[0,0].add_feature(shp1_feature)
#     axi[0,0].set_title(f'(a)EOF1 {variance_fraction[0]*100: .2f}%',loc='left', fontsize=8)
#     cb1 = figi.add_axes([0.485,0.57,0.01,0.27])
#     cb11 = plt.colorbar(ac1, cax=cb1, orientation='vertical')
#     cb11.ax.tick_params(labelsize=6)
#
#     axi[0,1].axis('off')
#     ax1 = figi.add_axes([0.6,0.56,0.39,0.29])
#     color1 = ['#fa4224' if val >= 0 else '#069af3' for val in pc_modes[:,0]]
#     ax1.bar(yr_, pc_modes[:,0].flatten(), color=color1)
#     z11 = np.polyfit(yr_, pc_modes[:,0].flatten(), 1)
#     tend1 = np.polyval(z11, yr_)
#     ax1.plot(yr_, tend1, color='k')
#     smoo1 = gaussian_filter(pc_modes[:,0].flatten(), sigma=2)
#     ax1.plot(yr_, smoo1, color='grey')
#     ax1.set_title('(b)PC1' ,loc='left', fontsize=8)
#     ax1.set_xticks(np.arange(0, 44, 5))
#     ax1.set_xticklabels(np.arange(1980, 2024, 5))
#     #ax1.set_xlabel('年份', fontsize=8)
#     ax1.tick_params(axis='both', labelsize=8)
#
#     rbf1 = Rbf(lon_, lat_, eof_modes[1,:], function='linear')
#     z1 = rbf1(lon1, lat1)
#     # z_gdf = gpd.GeoDataFrame()
#     z_da1 = xr.DataArray(z1, coords=[lat_1, lon_1], dims=['lat', 'lon'])
#     z_da1 = z_da1.rio.set_spatial_dims(x_dim='lon', y_dim='lat', inplace=True)
#     z_da1 = z_da1.rio.write_crs("EPSG:4326", inplace=True)  # 假设数据的坐标系为 WGS84  EPSG:4326
#     # geometries = shp3.geometry.values
#     z_clip1 = z_da1.rio.clip(shp_.geometry.values, shp_.crs, drop=True)
#     #print(z_da.values.max(), z_da.values.min())
#     lat_clip, lon_clip = z_clip['lat'].values, z_clip['lon'].values
#     lonclip, latclip = np.meshgrid(lon_clip, lat_clip)
#     axi[1,0].set_extent([118, 119, 29.5, 30.3], crs=ccrs.PlateCarree())  # 20 85 40 115
#     axi[1,0].set_xticks([118,118.5,119])
#     axi[1,0].set_xticklabels(['118°E', '118.5°E', '119°E'], fontsize=8)
#     axi[1,0].set_yticks([29.5,29.9,30.3])
#     axi[1,0].set_yticklabels(['29.5°N', '29.9°N', '30.3°N'], fontsize=8)
#     ac2 = axi[1,0].contourf(lonclip, latclip, z_clip1,levels=[-0.9,-0.6,-0.3,0,0.3,0.6,0.9],cmap='coolwarm', transform=ccrs.PlateCarree())
#     shp1_feature = cf.ShapelyFeature(shp_1.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none', zorder=1)
#     axi[1,0].add_feature(shp1_feature)
#     axi[1,0].set_title(f'(c)EOF2 {variance_fraction[1]*100: .2f}%',loc='left', fontsize=8)
#     cb2 = figi.add_axes([0.485,0.15,0.01,0.27])
#     cb21 = plt.colorbar(ac2, cax=cb2, orientation='vertical')
#     cb21.ax.tick_params(labelsize=6)
#
#
#     axi[1,1].axis('off')
#     ax2 = figi.add_axes([0.6,0.14,0.39,0.29])
#     color2 = ['#fa4224' if val >= 0 else '#069af3' for val in pc_modes[:,1]]
#     ax2.bar(yr_, pc_modes[:,1].flatten(), color=color2)
#     z21 = np.polyfit(yr_, pc_modes[:,1].flatten(), 1)
#     tend2 = np.polyval(z21, yr_)
#     ax2.plot(yr_, tend2, color='k')
#     smoo2 = gaussian_filter(pc_modes[:,1].flatten(), sigma=2)
#     ax2.plot(yr_, smoo2, color='grey')
#     ax2.set_title('(d)PC2' ,loc='left', fontsize=8)
#     ax2.set_xticks(np.arange(0,44,5))
#     ax2.set_xticklabels(np.arange(1980,2024,5))
#     ax2.tick_params(axis='both', labelsize=8)
#
#     plt.savefig(os.path.join(r'D:\pythonProject5\歙县\pic', '%seof.jpg'%(figi_num[ind1])), dpi=300)
#     plt.show()

