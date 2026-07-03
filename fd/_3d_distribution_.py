# -*- coding：utf-8 -*-
import pandas as pd
import numpy as np
import xarray as xr
import geopandas as gpd
import ast
import json
from shapely import Point
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter
from matplotlib.ticker import FuncFormatter
from matplotlib.font_manager import FontProperties
from func_to_process_droughtcharacter0816 import day_of_year_to_date, event_start_end_month, draw_lineartrend, draw_scatter
from func_of_variable_relation import check_onset_point
from scipy.stats import norm
import cartopy.feature as cf
import datetime as dt
import matplotlib
matplotlib.use('TkAgg')

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']
#plt.rcParams["text.usetex"] = True
times_new_roman = FontProperties(family='Times New Roman')
chinese_font = FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=14)
#df = pd.read_csv(r'D:\FD\Result_SM\file_re\sd_2.csv',header=0,index_col=None)
ds = xr.open_dataset(r'D:\yilw\FD\data_\1979_per_alltime.nc')
lon,lat = ds['lon'].values,ds['lat'].values
sm_ = ds['sm'].values
#n = np.zeros((len(ds.lon),len(ds.lat),45))
#dic_t = {'lon':None,'lat':None,'freq':n}

#event_average
# unique_val1 = np.unique(df['label'].values)
# l_ = []
# for i in unique_val1:
#     row = df[df['label'] == i]
#     g_l = []
#     indexes = row.index
#     for i1,r_i in row.iterrows():
#         n_i = [i2 for i2, r_i2 in enumerate(indexes) if r_i2 == i1][0]
#         pentad_ = df.loc[i1,'start_'] + n_i
#         yr_i1, yr_l1 = pentad_ // 73, pentad_ % 73
#         df.loc[i1,'year'] = 1979 + yr_i1
#         df.loc[i1, 'left_'] = yr_l1
#         grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#         grid_1 = grid_2.replace('\n ', ' ').replace(' ',',')
#         grid_ = ast.literal_eval(grid_1)
#         g_l.append(grid_)
#     if g_l.count(g_l[0]) == len(g_l):  #len(set(g_l)) == 1
#         l_.append(i)
# #print(df)
# unique_val = [i for i in unique_val1 if i not in l_]
# s_l = []
# # print(unique_val)
# for i in unique_val:
#     g_l,g_dic = [], {'g_i':[]}
#     row = df[df['label'] == i]  # np.unique(df[df['label'] == i]['grid'].values)
#     #for i1, r_i in row.iterrows():
#         # grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#         # # print(r_i['grid'],grid_2)
#         # grid_1 = grid_2.replace('\n ', ' ').replace(' ', ',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
#         # grid_ = ast.literal_eval(grid_1)
#         # g_l += [i2 for i2 in grid_ if i2 not in g_l]
#     if '_' not in i:
#         row1 = df[df['label'] == i]#np.unique(df[df['label'] == i]['grid'].values)
#         yr_i2 = np.unique(row1['year'].values)
#         for i3,yr_i3 in enumerate(yr_i2):
#             row = df[df['year'] == yr_i3]
#             g_dic['yr'] = yr_i3
#
#             for i1, r_i in row.iterrows():
#                 grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#                 # print(r_i['grid'],grid_2)
#                 grid_1 = grid_2.replace('\n ', ' ').replace(' ',',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
#                 grid_ = ast.literal_eval(grid_1)
#                 g_dic['g_i'] = [i2 for i2 in grid_ if i2 not in g_dic['g_i']]#
#     else:
#         s_i = i.split('_')[0]
#         if s_i in s_l:
#             continue
#         #print(s_i)
#         row = df[(df['label'].str.contains(s_i))]
#         yr_i2 = np.unique(row['year'].values)
#         s_l.append(s_i)
#         for i3,yr_i3 in enumerate(yr_i2):
#             row = df[df['year'] == yr_i3]
#             g_dic['yr'] = yr_i3
#             for i1, r_i in row.iterrows():
#                 grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#                 # print(r_i['grid'],grid_2)
#                 grid_1 = grid_2.replace('\n ', ' ').replace(' ',',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
#                 grid_ = ast.literal_eval(grid_1)
#                 g_dic['g_i'] += [i2 for i2 in grid_ if i2 not in g_dic['g_i']]
#     g_l.append(g_dic)
#     for i3,g_i in enumerate(g_l):
#         if g_i:
#             for i4 ,g_i1 in enumerate(g_i['g_i']):
#                 if g_i1 is Ellipsis:
#                     continue
#                 lon_i,lat_i = lon[g_i1[1]],lat[g_i1[0]]
#                 ind_ = int(g_i['yr'] - 1979)
#                 n[g_i1[1],g_i1[0],ind_] += 1
# # df1 = pd.DataFrame(n,[('lon',ds['lon'].values),('lat',ds['lat'].values)])
# # print(np.repeat(lon, len(lat)),np.tile(lat, len(lon)))
# df2 = pd.DataFrame({'lon': np.repeat(lon, len(lat)),'lat': np.tile(lat, len(lon)),'yr':np.arange(1979,2024),'freq': n.flatten()})  # n 为对应的值
# print(df2)
# df2.to_csv(r'D:\FD\sd_6.csv')

#3d_event_character
fd_df = pd.read_csv(r'D:\yilw\FD\fd_3d改仅用长江上游shp内的格点_0115_补充时间.csv',index_col=0,header=0)
sd_df = pd.read_csv(r'D:\yilw\FD\sd_3d改仅用长江上游shp内的格点_0115_补充时间.csv',index_col=0,header=0)
fd_1d = pd.read_csv(r'D:\yilw\FD\file_re\drought_event_protype\fd_1979_6.csv', index_col=0, header=0)
sd_1d = pd.read_csv(r'D:\yilw\FD\file_re\drought_event_protype\sd_1979_5.csv', index_col=0, header=0)
_shp = gpd.read_file(r'D:\yilw\FD\data_\Ytz_upper\ytz_up.shp')

# def cal_cha_1d(df, s1, s2):
#     l1, l2 = [], []
#     for i1 in df[s1].values:
#         if isinstance(i1, str):
#             i12 =i1.replace(', ', ',')
#             i13 = ast.literal_eval(i12)
#             for i2 in i13:
#                 l1.append(i2)
#     for i1 in df[s2].values:
#         if isinstance(i1, str):
#             i12 = i1.replace(', ', ',')
#             i13 = ast.literal_eval(i12)
#             for i2 in i13:
#                 i21 = 40 - i2
#                 if i21 < 0:
#                     print(i2)
#                 l2.append(i21)
#     return l1, l2
# l1_1d, l2_1d = cal_cha_1d(fd_1d, 'fd.length', 'fd.severity')
# l3_1d, l4_1d = cal_cha_1d(sd_1d, 'sd.length', 'sd.severity')
# print(max(l1_1d), min(l1_1d))
# print(max(l2_1d), min(l2_1d))
# print(max(l3_1d), min(l3_1d))
# print(max(l4_1d), min(l4_1d))

la_f, la_s = np.unique(fd_df['label'].values), np.unique(sd_df['label'].values)

with open(r'D:\yilw\FD\pic\水文气象要素pic\result_ET_perpentad_0115.json', 'r') as f:
    label_ = json.load(f)
fd_label1, fd_label2 = label_['fd_type1'], label_['fd_type2']
sd_label1, sd_label2 = label_['sd_type1'], label_['sd_type2']

print(la_f)
print(fd_label1)


def cal_character(l,df, flag=0, **kwargs):
    # l1, l2 = [], []
    # for i in l:
    #     ri = df[df['label'] == i]
    #     if len(set(ri['grid1'])) > 1:
    #         l1.append(i)
    # for i1 in l1:
        # p_l = 0
        # row = df[df['label'] == i1]
        # lengthi = row['length'].values[0]
        # for i2, r_i in row.iterrows():
        #     # grid_2 = r_i['grid1'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
        #     # grid_1 = grid_2.replace(', ', ',')  # replace('\n ', ' ')
        #     # grid_ = ast.literal_eval(grid_1)
        #     # for g_i in grid_:
        #     #     lon1, lat1 = lon[g_i[1]], lat[g_i[0]]
        #     #     #pi = Point(lon1, lat1)
        #     #     pi_gdf = gpd.GeoDataFrame(geometry=[Point(lon1, lat1)], crs="EPSG:4326")#"EPSG:4326")
        #     #     pi_crs = pi_gdf.to_crs(_shp.crs)
        #     cxi, cyi = r_i['centroid_x'], r_i['centroid_y']
        #     pi_gdf = gpd.GeoDataFrame(geometry=[Point(cxi, cyi)], crs="EPSG:4326")#"EPSG:4326")
        #     pi_crs = pi_gdf.to_crs(_shp.crs)
        #     if _shp['geometry'].contains(pi_crs).any():
        #         p_l += 1
        # if p_l / lengthi >= 0.5:
        #     l2.append(i1)
        # #         p_l.append(pi)
        # # p_l_series = gpd.GeoSeries(p_l)
        # # contain_ = p_l_series.apply(lambda x: _shp['geometry'].contains(x).any())
        # # if contain_.any():
        # #     l2.append(i1)
    if flag == 0:
        t_l, i_l, a_l = [], [], []
        #print(len(l2), len(l))
        for i3 in l:
            ri1 = df[df['label'] == i3]
            ti, ii, ai = ri1['length'].values[0], np.max(ri1['intensity'].values)*100, np.max(ri1['total_grid'].values)*625
            if ii > 40:
                print(i3, ri1)
            t_l.append(ti), i_l.append(ii), a_l.append(ai)
        return t_l, i_l, a_l
    elif flag == 1:
        drought_num = kwargs.get('dought_type')
        t_l1, a_l1 = [], []
        t_l2, a_l2 = [], []
        for i3 in l:
            print(i3)
            ri1 = df[df['label'] == i3]
            #imax = np.argmax(ri1['intensity'].values), 更改爆发节点计算方式
            imax = check_onset_point(sm_, ri1, dought_type=drought_num)
            ti = ri1['length'].values[0]
            t_l1.append(imax+1), t_l2.append(ti-imax-1)
            if imax +1 < ti:
                area1, area2 = np.max(ri1['total_grid'].values[:imax+1])*625, np.max(ri1['total_grid'].values[imax+1:])*625
                a_l1.append(area1), a_l2.append(area2)
            else:
                area1 = np.max(ri1['total_grid'].values[:imax + 1]) * 625
                a_l1.append(area1), a_l2.append(0)
        return t_l1, t_l2, a_l1,a_l2
#la_f1, la_s1 = event_start_end_month(fd_df, la_f, 4, 9, 1, [_ for _ in range(1979, 2024)]), event_start_end_month(sd_df, la_s, 4, 9, 1,[_ for _ in range(1979, 2024)])
t_fd, i_fd, a_fd = cal_character(fd_label1, fd_df)
t_sd, i_sd, a_sd = cal_character(sd_label1, sd_df)

#求年序列
t_FD, i_FD, a_FD, t_SD, i_SD, a_SD = [], [], [], [], [], []
for yri in range(1979,2024):
    la_f1, la_s1 = event_start_end_month(fd_df, la_f, 1, 12, 2, [_ for _ in range(yri, yri+1)]), event_start_end_month(sd_df, la_s, 1, 12, 2,[_ for _ in range(yri, yri+1)])
    t_fdi, i_fdi, a_fdi = cal_character(la_f1, fd_df)
    t_sdi, i_sdi, a_sdi = cal_character(la_s1, sd_df)
    t_FD.append(np.nanmean(t_fdi)), i_FD.append(np.nanmean(i_fdi)), a_FD.append(np.nansum(a_fdi)/1000), t_SD.append(np.nanmean(t_sdi)), i_SD.append(np.nanmean(i_sdi)), a_SD.append(np.nansum(a_sdi)/1000)

#频率直方图
bin1 = list(np.arange(4,26,1)) + [np.inf]
t_fd1,t_fd2 = np.histogram(t_fd, bins=list(np.arange(4,26,1)))
t_sd1,t_sd2 = np.histogram(t_sd, bins=list(np.arange(4,26,1)))
t_freq1, t_freq2 = np.round(t_fd1/len(t_fd),4)*100, np.round(t_sd1/len(t_sd),4)*100
bin_cen1, bin_cen2 = (t_fd2[:-1] + t_fd2[1:]) / 2, (t_sd2[:-1] + t_sd2[1:]) / 2
# smoothie1, smoothie2 = savgol_filter(t_freq1, window_length=3, polyorder=2), savgol_filter(t_freq2, window_length=3, polyorder=2)
smoothie1, smoothie2 = gaussian_filter(t_freq1, sigma=2), gaussian_filter(t_freq2, sigma=2)
#print(smoothie2,smoothie1)
#print(bin1,t_freq1,t_freq2)
figi = plt.figure(figsize=(10,7.5))
ax1 = plt.subplot(2,2,1)
sns.histplot(t_fd,bins=bin1,stat='percent',color='lightpink',label='Flash drought',ax=ax1,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
sns.histplot(t_sd,bins=bin1,stat='percent',color='lightskyblue',label='Slow drought',ax=ax1,alpha=0.3)
# plt.xlim(4,35)
ax1.plot(bin_cen1,smoothie1, color='lightpink')
ax1.plot(bin_cen2,smoothie2, color='lightskyblue')
# ax12 = ax1.twinx()
# sns.kdeplot(t_fd,color='lightpink',clip=(0,32),ax=ax12)#
# sns.kdeplot(t_sd,color='lightblue',clip=(0,32),ax=ax12)
# ax12.yaxis.tick_right()
# ax12.yaxis.set_label_position('right')
# ax1.set_ylabel('概率密度')
x_tcik1 = [5,10,15,20,25]
plt.xticks(x_tcik1)
y_tick1 = [0,5,10,15,20,25,30,35]
plt.yticks(y_tick1)
# ax1.set_xticks(np.arange(len(x_tcik1)))
# ax1.set_xticklabels(x_tcik1)#,fontsize=10
ax1.set_xlabel('Duration(pentads)',fontsize=12)
ax1.set_ylabel('Frequency(%)',fontsize=12)
ax1.tick_params(axis='both', direction='in',labelsize=12)
ax1.set_title('(a)Duration',loc='left',fontsize=14)
#ax1.legend(loc='upper right',fontsize=10,markerscale=0.6)
# ax12.tick_params(axis='both', direction='in',labelsize=8)

# for i in i_fd:
#     if 29 < i < 30:
#         print(1)
# for i in i_sd:
#     if 29 < i < 30:
#         print(2)

bin2 = list(np.arange(12,41,1))
i_fd1,i_fd2 = np.histogram(i_fd, bins=bin2)
i_sd1,i_sd2 = np.histogram(i_sd, bins=bin2)
i_freq1, i_freq2 = np.round(i_fd1/len(i_fd),4)*100, np.round(i_sd1/len(i_sd),4)*100
bin_cen3, bin_cen4 = (i_fd2[:-1] + i_fd2[1:]) / 2, (i_sd2[:-1] + i_sd2[1:]) / 2
# smoothie1, smoothie2 = savgol_filter(t_freq1, window_length=3, polyorder=2), savgol_filter(t_freq2, window_length=3, polyorder=2)
smoothie3, smoothie4 = gaussian_filter(i_freq1, sigma=1), gaussian_filter(i_freq2, sigma=1)
#print(bin1,t_freq1,t_freq2)
ax2 = plt.subplot(2,2,2)
sns.histplot(i_fd,bins=bin2,stat='percent',kde=True,color='lightpink',label='Flash drought',ax=ax2,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
sns.histplot(i_sd,bins=bin2,stat='percent',kde=True,color='lightskyblue',label='Slow drought',ax=ax2,alpha=0.3)
# plt.plot(bin_cen3,smoothie4, color='lightpink')
# plt.plot(bin_cen3,smoothie4, color='lightskyblue')
# ax12 = ax1.twinx()
# sns.kdeplot(t_fd,color='lightpink',clip=(0,32),ax=ax12)#
# sns.kdeplot(t_sd,color='lightblue',clip=(0,32),ax=ax12)
# ax12.yaxis.tick_right()
# ax12.yaxis.set_label_position('right')
# ax1.set_ylabel('概率密度')
x_tcik2 = [15,20,25,30,35,40]
plt.xticks(x_tcik2)
y_tick2 = [0,5,10,15,20,25]
plt.yticks(y_tick2)
# ax1.set_xticks(np.arange(len(x_tcik1)))
# ax1.set_xticklabels(x_tcik1)#,fontsize=10
ax2.set_xlabel('Intensity(%)',fontsize=12)
ax2.set_ylabel('Frequency(%)',fontsize=12)
ax2.tick_params(axis='both', direction='in',labelsize=12)
ax2.set_title('(b)Intensity',loc='left',fontsize=14)
#ax2.legend(loc='upper right',fontsize=10,markerscale=0.6)

def formatter_func(value,tick_number):
    if value != 0:
        return r"$10^{"+str(int(np.log10(value)))+"}$"
log1, log2 = np.log10(a_fd), np.log10(a_sd)
#print(log1,log2)
bin31 = np.log10([2500,3750,5000,6250,7500,10**4,2*10**4,3*10**4,4*10**4,5*10**4,6*10**4,7*10**4,8*10**4,9*10**4,10**5])  #    list(np.arange(2500,10**4,5))+list(np.arange(10**4,10**5,10))
bin3 = np.append(bin31,np.inf)#[4,8,16,32,160,np.inf]   + [,10**6    [2500,5000,10**4,2*10**4,5*10**4,10**5]
a_fd1,a_fd2 = np.histogram(log1, bins=bin31)
a_sd1,a_sd2 = np.histogram(log2, bins=bin31)
#print(a_fd2, a_sd2)
a_freq1, a_freq2 = np.round(a_fd1/len(a_fd),4)*100, np.round(a_sd1/len(a_sd),4)*100
bin_cen5, bin_cen6 = (a_fd2[:-1] + a_fd2[1:]) / 2, (a_sd2[:-1] + a_sd2[1:]) / 2
# smoothie1, smoothie2 = savgol_filter(t_freq1, window_length=3, polyorder=2), savgol_filter(t_freq2, window_length=3, polyorder=2)
smoothie5, smoothie6 = gaussian_filter(a_freq1, sigma=5), gaussian_filter(a_freq2, sigma=5)
#print(bin1,t_freq1,t_freq2)
ax3 = plt.subplot(2,2,3)
sns.histplot(log1,bins=bin3,stat='percent',kde=True,color='lightpink',edgecolor='lightgray',label='Flash drought',ax=ax3,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
sns.histplot(log2,bins=bin3,stat='percent',kde=True,color='lightskyblue',edgecolor='lightgray',label='Slow drought',ax=ax3,alpha=0.3)
#plt.xlim(2500,10**5)
plt.plot(bin_cen5,smoothie5, color='lightpink')
plt.plot(bin_cen6,smoothie6, color='lightskyblue')
# ax12 = ax1.twinx()
# sns.kdeplot(t_fd,color='lightpink',clip=(0,32),ax=ax12)#
# sns.kdeplot(t_sd,color='lightblue',clip=(0,32),ax=ax12)
# ax12.yaxis.tick_right()
# ax12.yaxis.set_label_position('right')
# ax1.set_ylabel('概率密度')
x_tcik3 = np.log10([2500,10**4,10**5])
x_lable3 = [2500,r"10$^4$", r"10$^5$"]#$\mathrm{2500}$
plt.xticks(x_tcik3, x_lable3,fontsize=10, fontname='Times New Roman')#
y_tick3 = [0,10,20,30,40,50]
plt.yticks(y_tick3)
#plt.gca().xaxis.set_major_formatter(FuncFormatter(formatter_func))
# ax3.set_xticks(np.arange(len(x_tcik3)))
# ax3.set_xticklabels(x_tcik3)#,fontsize=10
ax3.set_xlabel("Area(km$^{2}$)", fontsize=12)#$\text{\textbf{km}}^{\textbf{2}}$" + r"$\mathrm{km^2}$", ,fontproperties=chinese_font
ax3.set_ylabel('Frequncy(%)',fontsize=12)
ax3.tick_params(axis='both', direction='in',labelsize=12)
ax3.set_title('(c)Area',loc='left',fontsize=14)
#ax3.legend(loc='upper right',fontsize=10,markerscale=0.6)
#
#
# # ax4 = plt.subplot(3,2,2)
# # #bin4 = list(np.arange(4,36,1))# + [np.inf]
# # sns.histplot(l1_1d,bins='auto',stat='percent',kde=True,color='lightpink',label='骤旱',ax=ax4,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
# # sns.histplot(l3_1d,bins='auto',stat='percent',kde=True,color='lightskyblue',label='缓旱',ax=ax4,alpha=0.3)
# #
# # ax5 = plt.subplot(3,2,4)
# # bin5 = list(np.arange(8,41,1))
# # sns.histplot(l2_1d,bins=bin5,stat='percent',kde=True,color='lightpink',label='骤旱',ax=ax5,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
# # sns.histplot(l4_1d,bins=bin5,stat='percent',kde=True,color='lightskyblue',label='缓旱',ax=ax5,alpha=0.3)
# # x_tcik5 = [20,25,30,35,40]
# # plt.xticks(x_tcik5)
# # y_tick5 = [0,5,10,15,20,25]
# # plt.yticks(y_tick5)
#
han1, la1 = ax1.get_legend_handles_labels()
figi.legend(han1, la1, loc='upper center', ncol=2, bbox_to_anchor=(0.5,0.96), fontsize=12)#, markerscale=0.8
plt.subplots_adjust(hspace=0.25)
plt.savefig(r'D:\yilw\FD\pic_fdessay\highenergy_fsd_character_dis0525.jpg',dpi=300,bbox_inches='tight')
plt.show()


#特征时序趋势图
# fig5, ax5 = plt.subplots(2,2, figsize=(10,7.5))
# ax5[1,1].axis('off')
# plt.subplots_adjust(hspace=0.3)
# draw_lineartrend(ax5[0,0],pd.Series(t_FD,index=range(1979, 2024)),'持续时间/候','(a) 持续时间','#2C3E50','tab:red',0,'o')#
# draw_lineartrend(ax5[0,0],pd.Series(t_SD,index=range(1979, 2024)),'持续时间/候','(a) 持续时间','#7F8C8D','tab:blue',1,'s')#
# draw_lineartrend(ax5[0,1],pd.Series(i_FD, index=range(1979, 2024)),'干旱烈度/%','(b) 干旱烈度','#2C3E50','tab:red',0,'o')
# draw_lineartrend(ax5[0,1],pd.Series(i_SD,index=range(1979, 2024)),'干旱烈度/%','(b) 干旱烈度','#7F8C8D','tab:blue',1,'s')
# draw_lineartrend(ax5[1,0],pd.Series(a_FD,index=range(1979, 2024)),'干旱面积/$10^3~\mathrm{km}^2$','(c) 干旱面积','#2C3E50','tab:red',0,'o')
# draw_lineartrend(ax5[1,0],pd.Series(a_SD,index=range(1979, 2024)),'干旱面积/$10^3~\mathrm{km}^2$','(c) 干旱面积','#7F8C8D','tab:blue',1,'s')
# plt.savefig(r'D:\yilw\FD\pic\干旱特征\fsd_chatrend_0218.jpg', dpi=300)
# plt.show()

#特征散点相关图
# fig6, ax6 = plt.subplots(2,2, figsize=(10,7.5), gridspec_kw={'hspace':0.3, 'wspace':0.2})
# ax6[1,1].axis('off')
# draw_scatter(t_sd, i_sd, ax6[0,0],'干旱烈度/%', '持续时间/候', [_ for _ in range(4,21,4)], '(a) 持续时间 vs 干旱烈度 ')
# draw_scatter(t_sd, [x/1000 for x in a_sd], ax6[0,1], '干旱面积/$10^3~\mathrm{km}^2$', '持续时间/候', [_ for _ in range(4,21,4)], '(b) 持续时间 vs 干旱面积')
# draw_scatter(i_sd, [x/1000 for x in a_sd], ax6[1,0], '干旱面积/$10^3~\mathrm{km}^2$', '干旱烈度/%', [_ for _ in range(15,31,3)], '(c) 干旱烈度 vs 干旱面积')
# plt.savefig(r'D:\FD\pic\sd_cha_scatter.jpg', dpi=300)
# plt.show()


# #分别统计DD和RD的面积及时长
# t_fd1, t_fd2, a_fd1, a_fd2 = cal_character(la_f, fd_df, 1, dought_type=1)
# t_sd1, t_sd2, a_sd1, a_sd2 = cal_character(la_s, sd_df, 1, dought_type=0)
#
# figi,axi = plt.subplots(2,2,figsize=(12,12))
# plt.subplots_adjust(hspace=0.2)
#
# bin1 = list(np.arange(1,26,1)) + [np.inf]
# t_fd1_1,t_fd1_2 = np.histogram(t_fd1, bins=list(np.arange(1,26,1)))
# t_sd1_1,t_sd1_2 = np.histogram(t_sd1, bins=list(np.arange(1,26,1)))
# t_freq1, t_freq2 = np.round(t_fd1_1/len(t_fd1),4)*100, np.round(t_sd1_1/len(t_sd1),4)*100
# bin_cen1, bin_cen2 = (t_fd1_2[:-1] + t_fd1_2[1:]) / 2, (t_sd1_2[:-1] + t_sd1_2[1:]) / 2
# smoothie1, smoothie2 = gaussian_filter(t_freq1, sigma=2), gaussian_filter(t_freq2, sigma=2)
# sns.histplot(t_fd1,bins=bin1,stat='percent',color='lightpink',label='骤旱',ax=axi[0,0],alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
# sns.histplot(t_sd1,bins=bin1,stat='percent',color='lightskyblue',label='缓旱',ax=axi[0,0],alpha=0.3)
# # plt.xlim(4,35)
# axi[0,0].plot(bin_cen1,smoothie1, color='lightpink')
# axi[0,0].plot(bin_cen2,smoothie2, color='lightskyblue')
# x_tcik1 = [1,5,10,15,20,25]
# axi[0,0].set_xticks(x_tcik1)
# axi[0,0].set_xticklabels(x_tcik1,fontsize=10, fontname='Times New Roman')
# y_tick1 = [0,5,10,15,20,25,30]
# plt.yticks(y_tick1)
# axi[0,0].set_xlabel('持续时间/侯',fontsize=12)
# axi[0,0].set_ylabel('频率/%',fontsize=12)
# axi[0,0].tick_params(axis='both', direction='in',labelsize=12)
# axi[0,0].set_title('(a)爆发阶段-干旱时长',loc='left',fontsize=14)
#
# bin2 = list(np.arange(0,11,1)) + [np.inf]
# t_fd2_1,t_fd2_2 = np.histogram(t_fd2, bins=list(np.arange(0,11,1)))
# t_sd2_1,t_sd2_2 = np.histogram(t_sd2, bins=list(np.arange(0,11,1)))
# t_freq1_2, t_freq2_2 = np.round(t_fd2_1/len(t_fd2),4)*100, np.round(t_sd2_1/len(t_sd2),4)*100
# bin_cen1_2, bin_cen2_2 = (t_fd2_2[:-1] + t_fd2_2[1:]) / 2, (t_sd2_2[:-1] + t_sd2_2[1:]) / 2
# smoothie1_2, smoothie2_2 = gaussian_filter(t_freq1_2, sigma=2), gaussian_filter(t_freq2_2, sigma=2)
# sns.histplot(t_fd2,bins=bin2,stat='percent',color='lightpink',label='骤旱',ax=axi[0,1],alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
# sns.histplot(t_sd2,bins=bin2,stat='percent',color='lightskyblue',label='缓旱',ax=axi[0,1],alpha=0.3)
# # plt.xlim(4,35)
# axi[0,1].plot(bin_cen1_2,smoothie1_2, color='lightpink')
# axi[0,1].plot(bin_cen2_2,smoothie2_2, color='lightskyblue')
# x_tcik2 = [0,1,2,3,4,5,6,7,8,9,10]
# plt.xticks(x_tcik2)
# y_tick2 = [0,10,20,30,40]
# plt.yticks(y_tick2)
# axi[0,1].set_xlabel('持续时间/侯',fontsize=12)
# axi[0,1].set_ylabel('频率/%',fontsize=12)
# axi[0,1].tick_params(axis='both', direction='in',labelsize=12)
# axi[0,1].set_title('(b)恢复阶段-干旱时长',loc='left',fontsize=14)
#
# #log1, log2 = np.log10(a_fd1), np.log10(a_sd1)
# #print(log1,log2)
# bin31 = np.arange(2500,5001,625)#[2500,2750,3000,3250,3500,3750,4000,4250,4500]# + [np.inf]
# bin3 = np.append(bin31,np.inf)
# a_fd1_1,a_fd1_2 = np.histogram(a_fd1, bins=bin31)
# a_sd1_1,a_sd1_2 = np.histogram(a_sd1, bins=bin31)
# #print(a_fd2, a_sd2)
# a_freq1_1, a_freq1_2 = np.round(a_fd1_1/len(a_fd1),4)*100, np.round(a_sd1_1/len(a_sd1),4)*100
# bin_cen5, bin_cen6 = (a_fd1_2[:-1] + a_fd1_2[1:]) / 2, (a_sd1_2[:-1] + a_sd1_2[1:]) / 2
# # smoothie1, smoothie2 = savgol_filter(t_freq1, window_length=3, polyorder=2), savgol_filter(t_freq2, window_length=3, polyorder=2)
# smoothie5, smoothie6 = gaussian_filter(a_freq1_1, sigma=5), gaussian_filter(a_freq1_2, sigma=5)
# sns.histplot(a_fd1,bins=bin3,stat='percent',kde=True,color='lightpink',edgecolor='lightgray',label='骤旱',ax=axi[1,0],alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
# sns.histplot(a_sd1,bins=bin3,stat='percent',kde=True,color='lightskyblue',edgecolor='lightgray',label='缓旱',ax=axi[1,0],alpha=0.3)
# #plt.xlim(2500,10**5)
# axi[1,0].plot(bin_cen5,smoothie5, color='lightpink')
# axi[1,0].plot(bin_cen6,smoothie6, color='lightskyblue')
# x_tcik3 = [2500,3125,3750,4375,5000]
# x_lable3 = [2500,3125,3750,4375,5000]#$\mathrm{2500}$  r'$2.5\times10^3$',r'$3\times10^3$',r'$3.5\times10^3$',r'$4\times10^3$',r'$4.5\times10^3$',r'$5\times10^3$'
# # x_tcik3 = np.log10([2500,10**4,10**5])
# # x_lable3 = [2500,r"10$^4$", r"10$^5$"]#$\mathrm{2500}$
# #plt.xticks(x_tcik3, x_lable3,fontsize=10, fontname='Times New Roman')#
# axi[1,0].set_xticks(x_tcik3)
# axi[1,0].set_xticklabels(x_lable3,fontsize=10, fontname='Times New Roman')
# y_tick3 = [0,10,20,30,40,50]
# plt.yticks(y_tick3)
# axi[1,0].set_xlabel("干旱面积/km$^{2}$", fontsize=12)#$\text{\textbf{km}}^{\textbf{2}}$" + r"$\mathrm{km^2}$", ,fontproperties=chinese_font
# axi[1,0].set_ylabel('频率/%',fontsize=12)
# axi[1,0].tick_params(axis='both', direction='in',labelsize=12)
# axi[1,0].set_title('(c)爆发阶段-干旱面积',loc='left',fontsize=14)
#
#
# log1_2, log2_2 = np.log10(a_fd2), np.log10(a_sd2)
# bin41 = np.log10([2500,3750,5000,6250,7500,10**4,2*10**4,3*10**4,4*10**4,5*10**4,6*10**4,7*10**4,8*10**4,9*10**4,10**5])  #    list(np.arange(2500,10**4,5))+list(np.arange(10**4,10**5,10))
# bin4 = np.append(bin41,np.inf)
# a_fd2_1,a_fd2_2 = np.histogram(log1_2, bins=bin41)
# a_sd2_1,a_sd2_2 = np.histogram(log2_2, bins=bin41)
# #print(a_fd2, a_sd2)
# a_freq2_1, a_freq2_2 = np.round(a_fd2_1/len(a_fd2),4)*100, np.round(a_sd2_1/len(a_sd2),4)*100
# bin_cen2_5, bin_cen2_6 = (a_fd2_2[:-1] + a_fd2_2[1:]) / 2, (a_sd2_2[:-1] + a_sd2_2[1:]) / 2
# # smoothie1, smoothie2 = savgol_filter(t_freq1, window_length=3, polyorder=2), savgol_filter(t_freq2, window_length=3, polyorder=2)
# smoothie2_5, smoothie2_6 = gaussian_filter(a_freq2_1, sigma=5), gaussian_filter(a_freq2_2, sigma=5)
# sns.histplot(log1_2,bins=bin4,stat='percent',kde=True,color='lightpink',edgecolor='lightgray',label='骤旱',ax=axi[1,1],alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
# sns.histplot(log2_2,bins=bin4,stat='percent',kde=True,color='lightskyblue',edgecolor='lightgray',label='缓旱',ax=axi[1,1],alpha=0.3)
# #plt.xlim(2500,10**5)
# axi[1,1].plot(bin_cen2_5,smoothie2_5, color='lightpink')
# axi[1,1].plot(bin_cen2_6,smoothie2_6, color='lightskyblue')
# x_tcik4 = np.log10([2500,10**4,10**5])
# x_lable4 = [2500,r"10$^4$", r"10$^5$"]#$\mathrm{2500}$
# plt.xticks(x_tcik4, x_lable4,fontsize=10, fontname='Times New Roman')#
# y_tick4 = [0,10,20,30,40,50,60]
# plt.yticks(y_tick4)
# axi[1,1].set_xlabel("干旱面积/km$^{2}$", fontsize=12)#$\text{\textbf{km}}^{\textbf{2}}$" + r"$\mathrm{km^2}$", ,fontproperties=chinese_font
# axi[1,1].set_ylabel('频率/%',fontsize=12)
# axi[1,1].tick_params(axis='both', direction='in',labelsize=12)
# axi[1,1].set_title('(d)恢复阶段-干旱面积',loc='left',fontsize=14)
#
# print(axi[1,0].get_xlim())
# print(axi[1,1].get_ylim())
#
# han1, la1 = axi[1,1].get_legend_handles_labels()
# figi.legend(han1, la1, loc='upper center', ncol=2, bbox_to_anchor=(0.5,0.96), fontsize=12)#, markerscale=0.8
# plt.subplots_adjust(hspace=0.25)
# plt.savefig(r'D:\yilw\FD\pic\干旱特征\ytz_3devent_development_character_0311_改变爆发阶段定义.jpg',dpi=300,bbox_inches='tight')
# plt.show()
#
# #DD&RD_trend
# t_FD1, t_FD2, a_FD1, a_FD2, t_SD1, t_SD2, a_SD1, a_SD2 = [], [], [], [], [], [], [], []
# for yri in range(1979,2024):
#     la_f1, la_s1 = event_start_end_month(fd_df, la_f, 1, 12, 2, [_ for _ in range(yri, yri+1)]), event_start_end_month(sd_df, la_s, 1, 12, 2,[_ for _ in range(yri, yri+1)])
#     t_fd1, t_fd2, a_fd1, a_fd2 = cal_character(la_f1, fd_df,1,dought_type=1)
#     t_sd1, t_sd2, a_sd1, a_sd2 = cal_character(la_s1, sd_df,1,dought_type=0)
#     t_FD1.append(np.nanmean(t_fd1)), t_FD2.append(np.nanmean(t_fd2)), a_FD1.append(np.nansum(a_fd1)/1000), a_FD2.append(np.nanmean(a_fd2))
#     t_SD1.append(np.nanmean(t_sd1)), t_SD2.append(np.nanmean(t_sd2)), a_SD1.append(np.nansum(a_sd1) / 1000), a_SD2.append(np.nanmean(a_sd2))
# fig5, ax5 = plt.subplots(2,2, figsize=(12,12))
# plt.subplots_adjust(hspace=0.2)
# draw_lineartrend(ax5[0,0],pd.Series(t_FD1,index=range(1979, 2024)),'持续时间/候','(a) 爆发阶段-持续时间','#2C3E50','tab:red',0,'o')#
# draw_lineartrend(ax5[0,0],pd.Series(t_SD1,index=range(1979, 2024)),'持续时间/候','(a) 爆发阶段-持续时间','#7F8C8D','tab:blue',1,'s')#
# draw_lineartrend(ax5[0,1],pd.Series(t_FD2, index=range(1979, 2024)),'持续时间/候','(b) 恢复阶段-持续时间','#2C3E50','tab:red',0,'o')
# draw_lineartrend(ax5[0,1],pd.Series(t_SD2,index=range(1979, 2024)),'持续时间/候','(b) 恢复阶段-持续时间','#7F8C8D','tab:blue',1,'s')
# draw_lineartrend(ax5[1,0],pd.Series(a_FD1,index=range(1979, 2024)),'干旱面积/$10^3~\mathrm{km}^2$','(c) 爆发阶段-干旱面积','#2C3E50','tab:red',0,'o')
# draw_lineartrend(ax5[1,0],pd.Series(a_SD1,index=range(1979, 2024)),'干旱面积/$10^3~\mathrm{km}^2$','(c) 爆发阶段-干旱面积','#7F8C8D','tab:blue',1,'s')
# draw_lineartrend(ax5[1,1],pd.Series(a_FD2,index=range(1979, 2024)),'干旱面积/$10^3~\mathrm{km}^2$','(d) 恢复阶段-干旱面积','#2C3E50','tab:red',0,'o')
# draw_lineartrend(ax5[1,1],pd.Series(a_SD2,index=range(1979, 2024)),'干旱面积/$10^3~\mathrm{km}^2$','(d) 恢复阶段-干旱面积','#7F8C8D','tab:blue',1,'s')
# plt.savefig(r'D:\yilw\FD\pic\干旱特征\fsd_DDRD_chatrend_0311_改变爆发阶段定义.jpg', dpi=300)
# plt.show()