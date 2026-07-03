# -*- coding：utf-8 -*-
import ast
import datetime
import math
import os.path

import pandas as pd
import numpy as np
import itertools
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import linregress
import matplotlib.pyplot as plt
import glob
import cartopy.crs as ccrs
import cartopy.feature as cf
import geopandas as gpd
import cartopy.crs as cc
import scipy.signal as sig
from scipy.ndimage import gaussian_filter1d

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']


def time_squence(ax1, l,y_s, ti, start_yr, sofar_yr, savefig, title_na,c=0):
    #fig1, ax1 = plt.subplots(1, 1, figsize=(6, 6))
    yr_l = [_ for _ in range(start_yr,2025)]
    yr_l1 = [_ for _ in range(2000,2025)]
    mi, si, mi90, si90 = LinearRegression(), StandardScaler(), LinearRegression(), StandardScaler()
    y_, x_ = si.fit_transform(np.array(l)[(start_yr-1965):].reshape(-1, 1)).flatten(), np.array(yr_l).reshape(-1, 1)
    y_90, x_90 = si90.fit_transform(np.array(l)[sofar_yr:].reshape(-1, 1)).flatten(), np.array(yr_l1).reshape(-1, 1)
    mi.fit(x_, y_)
    inter_, slope_ = mi.intercept_, mi.coef_[0]
    y_1 = mi.predict(x_)
    y_2 = si.inverse_transform(y_1.reshape(-1, 1)).flatten()
    mi90.fit(x_90, y_90)
    inter_90, slope_90 = mi90.intercept_, mi90.coef_[0]
    y_1_90 = mi90.predict(x_90)
    y_2_90 = si90.inverse_transform(y_1_90.reshape(-1, 1)).flatten()
    slope1, intercept1, r_value1, p_value1, std_err1 = linregress(x_.flatten(), y_)
    slope1_90, intercept1_90, r_value1_90, p_value1_90, std_err1_90 = linregress(x_90.flatten(), y_90)
    ax1.plot(yr_l, l[(start_yr-1965):], color='k', marker='o', markersize=3)
    ax1.plot(yr_l, y_2, color='red')
    ax1.plot(yr_l1, y_2_90, color='#FFA500')
    if p_value1 <= 0.1:
        equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} *\n'#f'y1 = {slope_: .2f}x+{inter_: .2f} * \np_value = {p_value1: .2f}'   f'p_value1 = {p_value1:.2f}'
    elif p_value1 >= 0.1:
        equation_1 = f'y1 = {slope_:.2f}x {f"+ {inter_:.2f}" if inter_ >= 0 else f"- {-inter_:.2f}"} \n'#f'y1 = {slope_: .2f}x+{inter_: .2f} \np_value = {p_value1: .2f}'   f'p_value1 = {p_value1:.2f}'
    ax1.text(0.05, 0.98, equation_1, ha='left', va='top', transform=ax1.transAxes, fontsize=20, color='red')#, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
    if p_value1_90 <= 0.1:
        equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} *\n'#f'y2 = {slope_90: .2f}x+{inter_90: .2f} * \np_value = {p_value1_90: .2f}' f'p_value2 = {p_value1_90:.2f}'
    elif p_value1_90 >= 0.1:
        equation_2 = f'y2 = {slope_90:.2f}x {f"+ {inter_90:.2f}" if inter_90 >= 0 else f"- {-inter_90:.2f}"} \n'#f'y2 = {slope_90: .2f}x+{inter_90: .2f} \np_value = {p_value1_90: .2f}'  f'p_value2 = {p_value1_90:.2f}'
    ax1.text(0.05, 0.93, equation_2, ha='left', va='top', transform=ax1.transAxes, fontsize=20, color='#FFA500')#
    if c == 0:
        for i in range(ti):
            dai2 = l[15+i*5: 15+i*5+5]
            mean = np.mean(dai2)
            ax1.hlines(mean, yr_l[i*5], yr_l[i*5+4], color='blue')
    elif c== 1:
        for i in range(ti):
            print(i)
            if i == 0:
                dai2 = l[22+i*5: 22+i*5+3]
                mean = np.mean(dai2)
                ax1.hlines(mean, yr_l[i*5], yr_l[i*5+3], color='blue')
                print(yr_l[i*5], yr_l[i*5+3])
            else:
                dai2 = l[22 + i * 5: 22 + i * 5 + 5]
                mean = np.mean(dai2)
                ax1.hlines(mean, yr_l[i * 5-1], yr_l[i * 5 + 3], color='blue')
    ax1.set_xlabel('年份', fontsize=28)
    ax1.set_ylabel('%s'%y_s, fontsize=28)
    ax1.set_title(title_na,loc='left', fontsize=28)
    if c == 0:
        ax1.set_xticks([i for i in range(1980,2021,10)])
        #ax1.set_xticklabels([1980,1990,2000,2010,2020])
    elif c == 1:
        ax1.set_xticks([i for i in range(1990, 2021, 10)])
        #ax1.set_xticklabels([1990, 2000, 2010, 2020])
    ax1.tick_params(labelsize=24)
    #fig1.savefig('%s'%savefig, dpi=300)
    #plt.tight_layout()
    #plt.show()



def draw_distribut(s_l, p_l,max_val, ax1, fig1, title_na):
        sta_lat, sta_lon = [29.71,29.87,29.95,29.99,29.76,30.14,30.11,29.95,29.75,30.01,30.05,30,30.16,29.86], [118.33,118.29,118.2,118.53, 118.53,118.73,118.51,118.4,118.4,118.47,118.25,118.32,118.64,118.44]
        sta_name = ['屯溪','潜口','洽舍','临溪','黄备','伏岭下','大源','呈川','王村','溪头','新田','许村','杨溪','渔梁']
        #fig1, ax1 = plt.subplots(1, 1, figsize=(6, 6), subplot_kw={'projection': cc.PlateCarree()})
        sgp_ = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\歙县工程\研究区1_4326.shp')
        merge_shp = gpd.read_file(r'D:\pythonProject5\歙县\歙县工程1\basin_shp\merged_shapefile_4326.shp')
        ax1.set_extent([118, 118.9, 29.5, 30.3])
        ax1.set_xticks(np.arange(118, 118.9, 0.2))
        ax1.set_xticklabels(['118°E', '118.2°E', '118.4°E', '118.6°E', '118.8°E'], fontsize=30)
        ax1.set_yticks(np.arange(29.5, 30.4, 0.2))
        ax1.set_yticklabels(['29.5°N', '29.7°N', '29.9°N', '30.1°N', '30.3°N'], fontsize=30)
        sgp_.plot(ax=ax1, edgecolor='k', facecolor='none', zorder=2)
        #s_l.append(slope1), p_l.append(p_value1)
        size = np.abs(s_l) / np.max(np.abs(max_val)) * 100  # 0.1
        for ind_3, (si, pi) in enumerate(zip(s_l, p_l)):
            if si > 0:
                if pi <= 0.1:
                    ax1.scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3]*10, marker='^', color='#fa4224', edgecolor='#fa4224')
                else:
                    ax1.scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3]*10, marker='^', facecolor='none', edgecolor='#fa4224')
            else:
                if pi <= 0.1:
                    ax1.scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3]*10, marker='v', color='#069af3', edgecolor='#069af3')
                else:
                    ax1.scatter(sta_lon[ind_3], sta_lat[ind_3], s=size[ind_3]*10, marker='v', facecolor='none', edgecolor='#069af3')
        ax1.set_title(title_na, fontsize=40)
        # 定义 4 种不同的标记样式
        markers = ['^', 'v', '^', 'v']  # 圆形、方形、三角形、菱形
        labels = ['显著正相关', '显著负相关', '不显著正相关', '不显著负相关']  # 对应图例名称
        colors = ['#fa4224', '#069af3', 'none', 'none']  # 颜色
        color1 = ['#fa4224', '#069af3', '#fa4224', '#069af3']  # 颜色
        # **手动创建用于图例的 scatter 对象**
        legend_handles = [plt.Line2D([0], [0], marker=markers[i], color='k',linestyle='None', markerfacecolor=colors[i], markeredgecolor=color1[i],markersize=15, label=labels[i]) for i in [0,2,1,3]]#取消横线,
        # 添加图例
        ax1.legend(handles=legend_handles, ncol=1, loc='lower left', fontsize=20, bbox_to_anchor=(0.02,0.02))
        # fig1.savefig(r'D:\pythonProject5\歙县\pic\暴雨中心趋势0527.jpg', dpi=300)
        # plt.show()


# #dir_ = r'D:\pythonProject5\歙县\歙县部分\梅雨季逐时年极值'
# fig1, ax1  =plt.subplots(4,4, figsize=(24,24))
# plt.subplots_adjust(wspace=0.25)  # 子图之间的宽度间距为0.5英寸
# ax1[3,3].axis('off'), ax1[3,2].axis('off')
# df = pd.read_csv(r'D:\pythonProject5\歙县\歙县部分\梅雨季逐时年极值\1965-2024_梅雨季24时年最大暴雨雨量0619.csv', index_col=0)
# for indi, ci in enumerate(df.columns):
#     dai = df.loc[:,ci]
#     #print(dai)
#     rowi, coli = indi // 4, indi % 4
#     if ci == '临溪':
#         time_squence(ax1[rowi, coli], dai, '降雨量/mm', 7, 1987, 35, r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\梅雨季内1h年极值暴雨最大站点雨量1980_0619.jpg', ci, c=1)
#     else:
#         time_squence(ax1[rowi,coli],dai,'降雨量/mm', 9, 1980, 35, r'D:\pythonProject5\歙县\work_file\逐时滑动\梅雨期\梅雨季内1h年极值暴雨最大站点雨量1980_0619.jpg',ci)
# plt.tight_layout()
# fig1.savefig(r'D:\pythonProject5\歙县\work_file\图片修改1107\梅雨季内24h年极值暴雨最大雨量.jpg', dpi=300)
# plt.show()

fig1, ax1  =plt.subplots(2,3, figsize=(30,18), subplot_kw={'projection':cc.PlateCarree()})
#plt.subplots_adjust(hspace=0.05)
ax1[1,2].axis('off')
#def file_sereis():
dir_ = r'D:\pythonProject5\歙县\work_file\极值雨量与水汽相关性'
max_dal = []
for ti in [1,3,6,12,24]:
    corr_df = pd.read_csv(os.path.join(dir_, '%dhwpsh_cor_2000.csv'%(ti)), index_col=0)
    for vari in corr_df['corr'].values:
        vari1 = ast.literal_eval(vari)
        max_dal.append(vari1[0])
print(max_dal)
max_ = np.max(max_dal)
title_l = ['1h极值雨量', '3h极值雨量', '6h极值雨量', '12h极值雨量', '24h极值雨量']
for indi, ti in enumerate([1,3,6,12,24]):
    rowi, coli = indi // 3, indi % 3
    corr_df = pd.read_csv(os.path.join(dir_, '%dhwpsh_cor_2000.csv'%(ti)), index_col=0)
    #corr_l, p_l = ast.literal_eval(corr_df['corr'].values), ast.literal_eval(corr_df['p_value'].values)
    corr_l, p_l = [], []
    for (vari, pi) in zip(corr_df['corr'].values, corr_df['p_value'].values):
        vari1, pi1 = ast.literal_eval(vari), ast.literal_eval(pi)
        corr_l.append(vari1[0]), p_l.append(pi1[0])
    draw_distribut(corr_l, p_l, max_, ax1[rowi, coli], fig1, title_l[indi])

plt.tight_layout()
fig1.savefig(r'D:\pythonProject5\歙县\work_file\图片修改1107\2000_副高与雨量相关.jpg', dpi=300)
plt.show()