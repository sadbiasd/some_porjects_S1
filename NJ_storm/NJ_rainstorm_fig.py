# -*- coding：utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib
import pylab as pl
import geopandas as gpd
from shapely import Point
from scipy.interpolate import Rbf
import cartopy.crs as cc

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import re

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']

#事件特征统计
df = pd.read_csv(r'D:\yilw\pythonProject5\NJ_Storm\pre_25_meanover50_5-8mnth.csv',index_col=0,header=0)
df1 = pd.DataFrame()
max_l, sta_l, mean_l, sum_l, a_l = [], [], [], [], []
m6, m7, m8 = 0, 0, 0
d3, d4, d5 = 0, 0, 0
s2, s3, s4, s5 = 0, 0, 0, 0
s235, s237, s238, s339, s340 = 0, 0, 0, 0, 0
for ind1, ri in df.iterrows():
    i1 = re.findall(r"array\(\[([^\]]+)\]\)", ri['pre_mean'])
    i2 = [list(map(float, i3.split(','))) for i3 in i1]
    sum_i = sum([i2_1[0] for i2_1 in i2])
    max_i = max([i2_1[0] for i2_1 in i2])
    mean_i = sum_i / len(i2)
    sum_l.append(sum_i),max_l.append(max_i),mean_l.append(mean_i)
    end_i, sta_i = pd.to_datetime(ri['end_day']), re.findall(r"array\(\[([^\]]+)\]\)", ri['sta'])
    sta_i2 = [list(map(int, sta_i3.split(','))) for sta_i3 in sta_i]
    daterange_i = pd.date_range(end=end_i, periods=len(sta_i2), freq='D')
    sta_numi = []
    #for i3 in sta_i2:
    sta_numi.extend([ele4 for i3 in sta_i2 for ele4 in i3 if ele4 not in sta_numi])
    sta_numi1 = list(set(sta_numi))
    print(sta_numi1)
    a = 0
    if len(sta_numi1) == 4:
        s4 += 1
        for i3 in sta_numi1:
            if i3 == 58235:
                s235 += 1
                a += 1560.247447
            elif i3 == 58237:
                s237 += 1
                a += 2386.140908
            elif i3 == 58238:
                s238 += 1
                a += 1283.442095
            elif i3 == 58339:
                s339 += 1
                a += 1883.612018
            elif i3 == 58340:
                s340 += 1
                a += 2025.552965
    elif len(sta_numi1) == 5:
        a = 9138.995434
        s5 += 1
        s235 += 1
        s237 += 1
        s238 += 1
        s339 += 1
        s340 += 1
    a_l.append(a)
#print(a_l)
# s_l = [s2,s3,s4,s5]
# sta_l = [s235, s237, s238, s339, s340]
# xlabel_s, xlabel_sta = ['2站','3站','4站','5站'], ['六合','浦口','江宁','高淳','潥水']
# fig1 = plt.figure(figsize=(6,3))
# index1, index2= np.arange(len(s_l)), np.arange(len(sta_l))
# ax1 = fig1.add_axes([0.08,0.15,0.3,0.75])
# b1 = ax1.bar(index1, s_l, width=0.25, color='#C0C0C0')
# ax1.bar_label(b1, fontsize=8, padding=0.5)
# ax1.set_xticks(index1)
# ax1.set_xticklabels(xlabel_s, fontsize=8)
# ax1.set_xlabel('站点范围',fontsize=8)
# ax1.set_ylabel('频率',fontsize=8)
# ax1.tick_params(axis='y',labelsize=8)
# ax1.set_title('(a)', loc='left', fontsize=8)
# ax2 = fig1.add_axes([0.5,0.15,0.4,0.75])
# b2 = ax2.bar(index2, sta_l, width=0.25, color='#C0C0C0')
# ax2.bar_label(b2, fontsize=8, padding=0.5)
# ax2.set_xticks(index2)
# ax2.set_xticklabels(xlabel_sta, fontsize=8)
# ax2.set_xlabel('各站站名',fontsize=8)
# ax2.tick_params(axis='y',labelsize=8)
# ax2.set_title('(b)', loc='left', fontsize=8)
# #ax2.set_ylabel('频率',fontsize=8)
# plt.savefig(r'D:\yilw\pythonProject5\NJ_Storm\stats31225.svg',format="svg",dpi=300)
# plt.show()
    # print(len(sta_i2),daterange_i.month)
    if len(sta_i2) == 3:
        d3 += 1
    elif len(sta_i2) == 4:
        d4 += 1
    elif len(sta_i2) == 5:
        d5 += 1
    #print(np.unique(daterange_i.month))
    if [6] in np.unique(daterange_i.month):
        m6 += 1
    elif [7] in np.unique(daterange_i.month):
        m7 += 1
    elif [8] in np.unique(daterange_i.month):
        m8 += 1
m61, m71, m81, d31, d41, d51 = round(m6 /17 *100,1), round(m7 /17 *100,1), round(m8 /17 *100,1), round(d3 /17 *100,1), round(d4 /17 *100,1), round(d5 /17 *100,1)
m_l, d_l, plum_l, yr_l = [m61, m71, m81], [d31, d41, d51], [round(15/17*100,1), round(2/17*100,1)], [round(3/17*100,1),round(1/17*100,1),round(2/17*100,1),round(3/17*100,1),round(3/17*100,1),round(5/17*100,1)]
xlabel_m, xlabel_d, xlabel_p, xlabel_yr = ['6月', '7月', '8月'], ['3天', '4天', '5天'], ['在梅雨期内', '不在梅雨期内'], ['1960S','1970S','1980S','1990S','2000S','2010S']#['60s','70s','80s','90s','00s','10s']
#fig1, ax1 = plt.subplots(2,2, figsize=(6,6), sharey=True, )
fig1 = plt.figure(figsize=(6,6))
ax1 = fig1.add_axes([0.5,0.55,0.3,0.4])
index1 = np.arange(len(xlabel_m))
b1 = ax1.bar(index1, m_l, width=0.3, color='#C0C0C0')
ax1.set_xticks(index1)
ax1.set_xticklabels(xlabel_m,fontsize=8)
ax1.bar_label(b1, fontsize=8 ,padding=1)
ax1.set_xlabel('发生月份', fontsize=8)
#ax1.set_ylabel('概率%',fontsize=8)
ax1.tick_params(axis='y',labelsize=8)
ax1.set_title('(b)',loc='left', fontsize=8)
ax2 = fig1.add_axes([0.5,0.07,0.3,0.4])
index2 = np.arange(len(xlabel_d))
b2 = ax2.bar(index2, d_l, width=0.3, color='#C0C0C0')
ax2.set_xticks(index2)
ax2.set_xticklabels(xlabel_d,fontsize=8)
ax2.bar_label(b2, fontsize=8 ,padding=1)
ax2.set_xlabel('持续天数', fontsize=8)
#ax2.set_ylabel('概率%',fontsize=8)
ax2.tick_params(axis='y',labelsize=8)
ax2.set_title('(d)',loc='left', fontsize=8)
ax3 = fig1.add_axes([0.15,0.07,0.2,0.4])
index3 = np.arange(len(xlabel_p))
b3 = ax3.bar(index3, plum_l, width=0.3, color='#C0C0C0')
ax3.set_xticks(index3)
ax3.set_xticklabels(xlabel_p,fontsize=8)
ax3.bar_label(b3, fontsize=8 ,padding=1)
ax3.set_xlabel('梅雨期内发生频率',fontsize=8)
ax3.tick_params(axis='y',labelsize=8)
ax3.set_ylabel('频率%',fontsize=8)
ax3.set_title('(c)',loc='left', fontsize=8)
ax4 = fig1.add_axes([0.15,0.55,0.3,0.4])
index4 = np.arange(6)#len(xlabel_yr)
b1 = ax4.bar(index4, yr_l, width=0.3, color='#C0C0C0')
ax4.set_xticks(np.arange(len(index4)))#[0,2,4]
ax4.set_xticklabels( xlabel_yr,fontsize=8)
ax4.bar_label(b1, fontsize=8 ,padding=1)
ax4.set_xlabel('发生年代', fontsize=8)
ax4.set_ylabel('频率%',fontsize=8)
ax4.tick_params(axis='y',labelsize=8)
ax4.set_title('(a)',loc='left', fontsize=8)
# plt.savefig(r'D:\yilw\pythonProject5\NJ_Storm\stats41225.svg',format='svg',dpi=500)
# plt.show()
bin1= [50,60,70,80,90,100, float('inf')]
goup_max, group_mean = pd.cut(max_l, bins=bin1), pd.cut(mean_l, bins=bin1)
cnt_max, cnt_mean = goup_max.value_counts(), group_mean.value_counts()
per_max, per_mean = cnt_max / 17 * 100, cnt_mean / 17 * 100
fig1,ax1 = plt.subplots(1,1,figsize=(4,4))
x_label = ['50-60','60-70','70-80','80-90','90-100','100+']
index1 = np.arange(len(x_label))
b1 = ax1.bar(index1,np.round(per_max.values,1), width=0.3,color='#808080',label='日最大降水量')#per_max.index.astype(str)
b2 = ax1.bar(index1+0.3,np.round(per_mean.values,1), width=0.3,color='#C0C0C0',label='日均降水量')
for i in range(len(x_label)):
        if per_max.values[i] == per_mean.values[i]:
            # 对于相同的值，显示一个居中的标签
            #help(ax1.text)
            ax1.text(index1[i]-0.05,per_mean.values[i] + 0.5, np.round(per_mean.values[i],1),fontsize=8)
        else:
            # 分别为两个数据列添加标签
            ax1.text(index1[i], per_max.values[i] + 0.5, str(np.round(per_max.values[i], 1)), ha='center', va='bottom', fontsize=8)
            if per_mean.values[i] != 0.0:
                ax1.text(index1[i]+0.15, per_mean.values[i] + 0.5, str(np.round(per_mean.values[i], 1)), fontsize=8)
        #ax1.bar_label(b1, fontsize=8, padding=1)
        #ax1.bar_label(b2, fontsize=8, padding=1)#, ha='center', va='bottom'
# ax1.bar_label(b1, fontsize=8, padding=1)
# # 通过手动调整第二列标签的位置，稍微右移
# for i in range(len(x_label)):
#     ax1.text(index1[i] + 0.3 + 0.1, per_mean.values[i] + 0.5, str(np.round(per_mean.values[i],1)),
#             ha='center', va='bottom', fontsize=8)
#ax1.bar_label(b2, fontsize=8, padding=1)
ax1.set_xticks(index1 + 0.3 / 2)
ax1.set_xticklabels(x_label,fontsize=8)
ax1.legend(loc='best',fontsize=8)
ax1.set_xlabel('降水量(mm)',fontsize=8)
ax1.set_ylabel('频率%' ,fontsize=8)
#plt.subplots_adjust(bottom=0.15)
# plt.savefig(r'D:\yilw\pythonProject5\NJ_Storm\stats11225.svg',format='svg', dpi=500)
# plt.show()

#print(df['pre_mean'].values[0])
# for ind_, i in enumerate(df['pre_mean'].values):
#     i1 = re.findall(r"array\(\[([^\]]+)\]\)",i)
#     i2 = [list(map(float, i3.split(','))) for i3 in i1]
#     s1 = re.findall(r"array\(\[([^\]]+)\]\)",df['sta'].values[ind_])
#     s2 = [list(map(float, i3.split(','))) for i3 in s1]
#     mea_ = np.mean([i3[0] for i3 in i2])
#     max_val = max([i3[0] for i3 in i2])
#     max_ind = i2.index(next(i3 for i3 in i2 if max_val in i3))
#     p = np.sum([i3[0]*len(i3) for i3 in i2])
#     sta_val = len(s2[max_ind])
#     max_l.append(max_val), sta_l.append(sta_val),mean_l.append(mea_),sum_l.append(p)
# #print(max_l,sta_l,mean_l)
# bin1, bin2, bin3 = [50,70,90,110,130], [50,60,70,80,90,100], [500,750,1000,1250,1500,1750]
# group1 = pd.cut(max_l,bins=bin1)
# cout1 = group1.value_counts()
# per_1 = cout1 / 11 * 100
# group2 = pd.cut(mean_l,bins=bin2)
# cout2 = group2.value_counts()
# per_2 = cout2 / 11 * 100
# group3 = pd.cut(sum_l,bins=bin3)
# cout3 = group3.value_counts()
# per_3 = cout3 / 11 * 100
# print(per_3,per_2,per_1)

# fig,axes = plt.subplots(1,3,figsize=(9,3))
# axes[0].bar(per_1.index.astype(str),per_1.values)
# #axes[1].bar(per_2.index.astype(str),per_2.values)
# axes[2].bar(per_3.index.astype(str),per_3.values)
# plt.show()
#     if mea_ >= 50:
#         row = df.iloc[ind_]
#         df1 = pd.concat([df1, row.to_frame().T])
# df1.to_csv(r'D:\pythonProject5\NJ_Storm\pre_30_meanover50_1-12mnth.csv')

# #雨量分布
# pre_da1 = [0,0,0,0,0]
# pre_df = pd.read_csv(r'D:\pythonProject5\NJ_Storm\5_station\merged_data.csv',index_col=0,header=0)
# pre_df.index = pd.to_datetime(pre_df.index)
# for indi, ri in df.iterrows():
#     ti = pd.date_range(end=pd.to_datetime(ri['end_day']), freq='1D', periods=int(indi))
#     for tii in ti:
#         dai = pre_df.loc[tii,:]
#         pre_da1 += dai.values
# fig3, ax3 = plt.subplots(1,1,figsize=(6,6),subplot_kw={'projection': cc.PlateCarree()})
# shp_ = gpd.read_file(r'D:\pythonProject5\NJ_Storm\NJ_shp\NJ.shp')
# lon, lat = [118.85, 118.58,118.9,118.9,119.03], [32.37, 32.07,31.93,31.33,31.65]
# loni, lati = np.meshgrid(lon,lat)
# lon1, lat1 = np.linspace(118,120,300), np.linspace(31,33,300)
# lon2, lat2 = np.meshgrid(lon1, lat1)
# points = [Point(x,y) for (x,y) in zip(lon2.ravel(), lat2.ravel())]
# mask = np.array([shp_.contains(pi).any() for pi in points])
# mask = mask.reshape(lon2.shape)
# pre_mean = pre_da1 / 57
# rbf1 = Rbf(lon,lat,pre_mean, function='gaussian')
# z1 = rbf1(lon2,lat2)
# masked_z1 = np.where(mask, z1, np.nan)
# z11 = masked_z1.reshape(z1.shape)
# c1 = ax3.contourf(lon2, lat2, z11, cmap='binary')
# cb_pos1 = fig3.add_axes([0.82,0.14,0.015,0.7])
# cb1 = plt.colorbar(c1,cax=cb_pos1,orientation='vertical',extend='neither',pad=0.02,fraction=0.1,shrink=0.8)
# cb1.ax.tick_params(labelsize=8)
# ax3.set_extent([118,119.5,31,32.8])
# ax3.set_xticks([118,118.5,119,119.5])
# ax3.set_xticklabels(['118°E','118.5°E','119°E','119.5°E'],fontsize=8)
# ax3.set_yticks([31,31.5,32,32.5])
# ax3.set_yticklabels(['31°N','31.5°N','32°N','32.5°N'],fontsize=8)
# shp_.plot(ax=ax3, edgecolor='black',facecolor='none',alpha=0.5,zorder=2)
# fig3.savefig(r'D:\pythonProject5\NJ_Storm\stat50525.jpg', dpi=300)
# plt.show()