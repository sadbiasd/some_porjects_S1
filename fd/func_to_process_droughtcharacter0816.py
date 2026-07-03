# -*- coding：utf-8 -*-
import calendar
import numpy as np
import datetime as dt
import pandas as pd
import ast
import matplotlib.pyplot as plt
from scipy.stats import linregress
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from scipy.ndimage import gaussian_filter
import optuna
import libpysal as lps
from esda.moran import Moran
from esda.getisord import G_Local
from scipy import sparse, stats
from scipy.spatial import distance
import statsmodels.api as sm
import seaborn as sns
import xarray as xr
import matplotlib
matplotlib.use('TkAgg')

def day_of_year_to_date(year, day_of_year):
    if isinstance(day_of_year, (np.integer)):
        day_of_year = int(day_of_year)
    # 创建该年份的第一天
    first_day = dt.datetime(year, 1, 1)
    # 加上日数减1天（因为第一天已经是1月1日）
    target_date = first_day + dt.timedelta(days=day_of_year)
    return target_date.month, target_date.day

def pentad_to_yrmnd(df, li):
    row_i = df[df['label'] == li]
    yr_l, mn_l, day_l, pentad_l = [], [], [], []
    for i in range(0, row_i['length'].values[0]):
        process_ = row_i['start_'].values[0] + i
        dalta_yr_ = process_ // 73
        yri_ = dalta_yr_ + 1979
        if calendar.isleap(yri_):
            pentadi1 = process_ - dalta_yr_ * 73
            if pentadi1 >= 11:   #2025.11.19改
                days1 = pentadi1 * 5 + 1
            else:
                days1 = pentadi1 * 5
            # if pentadi1 == 11:
            #     days1 = pentadi1 * 6
            # else:
            #     days1 = pentadi1 * 5
        else:
            pentadi1 = process_ - dalta_yr_ * 73
            days1 = pentadi1 * 5
        mni_, datei_ = day_of_year_to_date(yri_, days1)
        yr_l.append(yri_), mn_l.append(mni_), day_l.append(datei_), pentad_l.append(pentadi1)
    return yr_l, mn_l, day_l, pentad_l

def event_start_end_month(df,l,mn1,mn2, flag1, yr_range):
    l1 = []
    for li in l:
        row_i = df[df['label'] == li]

        start_ = row_i['start_'].values[0]
        dalta_yr = start_ // 73
        yri = dalta_yr + 1979
        if calendar.isleap(yri):
            pentadi = start_ - dalta_yr * 73
            if pentadi >= 11:   #2025.11.19改
                days = pentadi * 5 + 1
            else:
                days = pentadi * 5
            # if pentadi == 11:
            #     days = pentadi * 6
            # else:
            #     days = pentadi * 5
        else:
            days = (start_ - dalta_yr * 73) * 5
        mni, datei = day_of_year_to_date(yri, days)

        inten_ = row_i['intensity'].values
        start_end_posi_ = np.argmax(inten_)
        end_ = row_i['start_'].values[0] + start_end_posi_#+ row_i['length'].values[0] - 1
        dalta_yr1 = end_ // 73
        yri1 = dalta_yr1 + 1979
        if calendar.isleap(yri1):
            pentadi1 = end_ - dalta_yr1 * 73
            if pentadi1 >= 11:   #2025.11.19改
                days1 = pentadi1 * 5 + 1
            else:
                days1 = pentadi1 * 5
            # if pentadi1 == 11:
            #     days1 = pentadi1 * 6
            # else:
            #     days1 = pentadi1 * 5
        else:
            days1 = (end_ - dalta_yr1 * 73) * 5
        mni1, datei1 = day_of_year_to_date(yri1, days1)

        #同年
        if flag1 == 1:
            if yri in yr_range or yri1 in yr_range:
                if yri == yri1:
                    if (mn1 <= mni <= mn2) and (mn1 <= mni1 <= mn2):
                        l1.append(li)
        #跨一年非生长季
        elif flag1 == 0:
            if yri1 == 1979 and mni1 <= 3:
                l1.append(li)
            else:
                date_start, date_end = dt.date(yri, 10, 1), dt.date(yri+1, 3, 31)
                if date_start<= dt.date(yri, mni, datei) <= date_end and date_start<= dt.date(yri1, mni1, datei1) <= date_end:
                    l1.append(li)
        elif flag1 == 2:
            if yri in yr_range or yri1 in yr_range:
                l1.append(li)
    return l1

def convert_to_list(cell):  #1d文件
    if pd.isnull(cell):
        return None  # 保持 NaN 不变
    elif isinstance(cell, str):
        try:
            return ast.literal_eval(cell)
        except (ValueError, SyntaxError):
            return [float(cell)]  # 将单个值转换为浮点数列表
    elif isinstance(cell, (list, tuple)):
        return list(cell)
    else:
        return [float(cell)]  # 将单个值转换为浮点数列表

def cal_character(l,df):
    t_l, i_l, a_l, imax_l = [], [], [], []
    for i3 in l:
        ri1 = df[df['label'] == i3]
        ti, ii, ai, imaxi = ri1['length'].values[0], np.mean(ri1['intensity'].values)*100, np.mean(ri1['total_grid'].values)*625, np.max(ri1['intensity'].values)*100
        if ii > 40:
            print(i3, ri1)
        t_l.append(ti), i_l.append(ii), a_l.append(ai), imax_l.append(imaxi)
    return t_l, i_l, a_l, imax_l

def calc_accumalative_(ds, freq, var_name,year_name, method_=0):
    #print(np.nanmax(ds['tp'].values), np.nanmin(ds['tp'].values))
    if method_ == 0:
        ds_accu_ = ds.rolling(time=freq).sum()
        #print(np.nanmax(ds_accu_['tp'].values), np.nanmin(ds_accu_['tp'].values))
    elif method_ == 1:
        ds_accu_ = ds.rolling(time=freq).mean()

    ds_accu_multi = ds_accu_.set_index(time=[year_name, 'pentad'])
    ds_accu_unstack_ = ds_accu_multi.unstack(dim='time')
    #print(np.nanmax(ds_accu_multi['tp'].values), np.nanmin(ds_accu_multi['tp'].values))
    ds_accu_unstack_val = ds_accu_unstack_[var_name].values.reshape(81,121,45,73)
    scler = StandardScaler()
    #dta1, dta2 = np.zeros((81,121,45,73)), np.zeros((81,121,45,73))
    # for i1 in range(81):
    #     for i2 in range(121):
    #         for i3 in range(73):
    #             da_i = ds_accu_unstack_[i1,i2,:,i3]
    #             da_i1 = [stats.percentileofscore(da_i, i4) for i4 in da_i]
    #             da_i2 = scler.fit_transform(da_i.reshape(-1,1)).flatten()
    #             dta1[i1,i2,:,i3], dta2[i1,i2,:,i3] = da_i1, da_i2

    data_replace1 = np.moveaxis(ds_accu_unstack_val, 2, -1)
    shape_1 = data_replace1.shape
    data_replace1_2d = data_replace1.reshape(-1, shape_1[-1])
    scaled_data_ = scler.fit_transform(data_replace1_2d)
    scaled_data_ = scaled_data_.reshape(shape_1)
    scaled_data_1 = np.moveaxis(scaled_data_, -1, 2)

    #print(np.nanmax(scaled_data_1), np.nanmin(scaled_data_1))

    data_2d_df = pd.DataFrame(data_replace1_2d)
    rank_ = data_2d_df.rank(axis=1, pct=True)*100
    rank_data_ = rank_.values.reshape(shape_1)
    rank_data_1 = np.moveaxis(rank_data_, -1, 2)

    lats, lons, yrs, pentads = [i for i in np.arange(20, 40.25, 0.25)], [i for i in np.arange(85, 115.25, 0.25)], [i for i in range(1979,2024)], [i for i in range(0,73)]
    #_1979_ = xr.Dataset({f'{var_name}': (['lat', 'lon', 'yr', 'pentad'], ds_accu_unstack_val)},coords={'lat': lats, 'lon': lons, 'yr': yrs, 'pentad': pentads})
    _1979_per = xr.Dataset({f'{var_name}': (['lat', 'lon', 'yr', 'pentad'], scaled_data_1)},coords={'lat': lats, 'lon': lons, 'yr': yrs, 'pentad': pentads})
    _1979_scaler = xr.Dataset({f'{var_name}': (['lat', 'lon', 'yr', 'pentad'], rank_data_1)},coords={'lat': lats, 'lon': lons, 'yr': yrs, 'pentad': pentads})

    ds2 = _1979_per.stack(time=['yr', 'pentad']).reset_index('time')
    ds3 = _1979_scaler.stack(time=['yr', 'pentad']).reset_index('time')

    return ds_accu_, ds2, ds3

def _1d_drought_growingseason(df, col_name1, col_name2, col_name3, col_name4):
    new_df = pd.DataFrame()
    for ri in df.iterrows():
        cnt = 0
        strat_l, end_l, length_l, intensity_l, onset_l = [], [], [], [], []
        dic_ = {}
        if pd.notna(ri[1][col_name1]):
            l1, l2, l3, l4 = ast.literal_eval(ri[1][col_name1]), ast.literal_eval(ri[1][col_name2]), ast.literal_eval(ri[1][col_name3]), ast.literal_eval(ri[1][col_name4])#, ast.literal_eval(ri[1][col_name5])
            for ind1, (d1, d2) in enumerate(zip(l1,l2)):
                remaider1, remaider2 = d1 % 73, d2 % 73
                quotient1, quotient2 = d1 // 73, d2 // 73
                if remaider1 >= 18 and remaider2 <= 54 and quotient1 == quotient2:
                    cnt += 1
                    strat_l.append(d1), end_l.append(d2), length_l.append(l3[ind1]), intensity_l.append(l4[ind1])#, onset_l.append(l5[ind1])
            dic_['lat'], dic_['lon'] = ri[1]['lat'], ri[1]['lon']
            dic_['start'], dic_['end'], dic_['length'], dic_['severity'] = [strat_l], [end_l], [length_l], [intensity_l]
            dic_['freq'] = cnt
            dfi = pd.DataFrame(dic_)
            new_df = pd.concat([new_df, dfi])
        else:
            dic_['lat'], dic_['lon'] = ri[1]['lat'], ri[1]['lon']
            dic_['start'], dic_['end'], dic_['length'], dic_['severity'] = [None], [None], [None], [None]
            dic_['freq'] = 0
            dfi = pd.DataFrame(dic_)
            new_df = pd.concat([new_df, dfi])
    return new_df

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['font.serif'] = ['Times New Roman']
def month_to_season(month):
    season_map = {
        1: '冬季', 2: '冬季', 3: '春季',
        4: '春季', 5: '春季', 6: '夏季',
        7: '夏季', 8: '夏季', 9: '秋季',
        10: '秋季', 11: '秋季', 12: '冬季'
    }
    return season_map.get(month, '无效月份')

# sd_df, fd_df = pd.read_csv(r'D:\FD\sd324-3d1.csv', index_col=0), pd.read_csv(r'D:\FD\fd324-3d1.csv', index_col=0)
# sd_date, fd_date = pd.read_csv(r'D:\FD\sd_date.csv',index_col=0), pd.read_csv(r'D:\FD\fd_date.csv',index_col=0)
# sd_date['date'] = pd.to_datetime(sd_date['date'].values)
# fd_date['date'] = pd.to_datetime(fd_date['date'].values)
# sd_date['yr'] = sd_date['date'].dt.year
# fd_date['yr'] = fd_date['date'].dt.year
# for indi, ri in sd_date.iterrows():
#     rowi = sd_df[sd_df['label'] == indi]
#     leni, ini, areai = rowi['length'].values[0], max(rowi['intensity'].values), max(rowi['total_grid'].values)*625
#     seasoni = month_to_season(ri['date'].month)
#     sd_date.at[indi, 'season'], sd_date.at[indi, 'length'], sd_date.at[indi, 'max_inten'], sd_date.at[indi, 'max_area'] = seasoni, leni, ini, areai
# for indi, ri in fd_date.iterrows():
#     rowi = fd_df[fd_df['label'] == indi]
#     leni, ini, areai = rowi['length'].values[0], max(rowi['intensity'].values), max(rowi['total_grid'].values)*625
#     seasoni = month_to_season(ri['date'].month)
#     fd_date.at[indi, 'season'], fd_date.at[indi, 'length'], fd_date.at[indi, 'max_inten'], fd_date.at[indi, 'max_area'] = seasoni, leni, ini, areai
# sd_season, fd_season = sd_date.groupby('season').size(), fd_date.groupby('season').size()
# len_sd, ini_sd, area_sd = sd_date.groupby('yr')['length'].mean(), sd_date.groupby('yr')['max_inten'].mean(), sd_date.groupby('yr')['max_area'].mean()
# len_fd, ini_fd, area_fd = fd_date.groupby('yr')['length'].mean(), fd_date.groupby('yr')['max_inten'].mean(), fd_date.groupby('yr')['max_area'].mean()
# fig, ax = plt.subplots(3,2, figsize=(10,12),gridspec_kw={'hspace':0.28})
# t_l = ['(a) 骤旱-持续时间', '(b) 缓旱-持续时间', '(c) 骤旱-干旱烈度', '(d) 缓旱-干旱烈度', '(e) 骤旱-干旱面积', '(f) 缓旱-干旱面积']

def draw_3d_event_character(t_fd,t_sd,i_fd,i_sd,a_fd,a_sd,x_tikc1,x_tick2,x_tick3,y_tick1,y_tick2,y_tick3):
    #频率直方图
    bin1 = list(np.arange(1,36,1)) + [np.inf]
    t_fd1,t_fd2 = np.histogram(t_fd, bins=list(np.arange(4,36,1)))
    t_sd1,t_sd2 = np.histogram(t_sd, bins=list(np.arange(4,36,1)))
    t_freq1, t_freq2 = np.round(t_fd1/len(t_fd),4)*100, np.round(t_sd1/len(t_sd),4)*100
    bin_cen1, bin_cen2 = (t_fd2[:-1] + t_fd2[1:]) / 2, (t_sd2[:-1] + t_sd2[1:]) / 2
    # smoothie1, smoothie2 = savgol_filter(t_freq1, window_length=3, polyorder=2), savgol_filter(t_freq2, window_length=3, polyorder=2)
    smoothie1, smoothie2 = gaussian_filter(t_freq1, sigma=2), gaussian_filter(t_freq2, sigma=2)
    #print(smoothie2,smoothie1)
    #print(bin1,t_freq1,t_freq2)
    figi = plt.figure(figsize=(10,7.5))
    ax1 = plt.subplot(2,2,1)
    sns.histplot(t_fd,bins=bin1,stat='percent',color='lightpink',label='骤旱',ax=ax1,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
    sns.histplot(t_sd,bins=bin1,stat='percent',color='lightskyblue',label='缓旱',ax=ax1,alpha=0.3)
    # plt.xlim(4,35)
    ax1.plot(bin_cen1,smoothie1, color='lightpink')
    ax1.plot(bin_cen2,smoothie2, color='lightskyblue')
    # ax12 = ax1.twinx()
    # sns.kdeplot(t_fd,color='lightpink',clip=(0,32),ax=ax12)#
    # sns.kdeplot(t_sd,color='lightblue',clip=(0,32),ax=ax12)
    # ax12.yaxis.tick_right()
    # ax12.yaxis.set_label_position('right')
    # ax1.set_ylabel('概率密度')
    #x_tcik1 = [5,10,15,20,25,30,35]
    plt.xticks(x_tikc1)
    #y_tick1 = [0,5,10,15,20,25,30]
    plt.yticks(y_tick1)
    # ax1.set_xticks(np.arange(len(x_tcik1)))
    # ax1.set_xticklabels(x_tcik1)#,fontsize=10
    ax1.set_xlabel('干旱历时/侯',fontsize=10)
    ax1.set_ylabel('频率/%',fontsize=10)
    ax1.tick_params(axis='both', direction='in',labelsize=10)
    ax1.set_title('(a)',loc='left',fontsize=10)
    #ax1.legend(loc='upper right',fontsize=10,markerscale=0.6)
    # ax12.tick_params(axis='both', direction='in',labelsize=8)

    bin2 = list(np.arange(1,31,1))
    i_fd1,i_fd2 = np.histogram(i_fd, bins=bin2)
    i_sd1,i_sd2 = np.histogram(i_sd, bins=bin2)
    i_freq1, i_freq2 = np.round(i_fd1/len(i_fd),4)*100, np.round(i_sd1/len(i_sd),4)*100
    bin_cen3, bin_cen4 = (i_fd2[:-1] + i_fd2[1:]) / 2, (i_sd2[:-1] + i_sd2[1:]) / 2
    # smoothie1, smoothie2 = savgol_filter(t_freq1, window_length=3, polyorder=2), savgol_filter(t_freq2, window_length=3, polyorder=2)
    smoothie3, smoothie4 = gaussian_filter(i_freq1, sigma=1), gaussian_filter(i_freq2, sigma=1)
    #print(bin1,t_freq1,t_freq2)
    ax2 = plt.subplot(2,2,2)
    sns.histplot(i_fd,bins=bin2,stat='percent',kde=True,color='lightpink',label='骤旱',ax=ax2,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
    sns.histplot(i_sd,bins=bin2,stat='percent',kde=True,color='lightskyblue',label='缓旱',ax=ax2,alpha=0.3)
    # plt.plot(bin_cen3,smoothie4, color='lightpink')
    # plt.plot(bin_cen3,smoothie4, color='lightskyblue')
    # ax12 = ax1.twinx()
    # sns.kdeplot(t_fd,color='lightpink',clip=(0,32),ax=ax12)#
    # sns.kdeplot(t_sd,color='lightblue',clip=(0,32),ax=ax12)
    # ax12.yaxis.tick_right()
    # ax12.yaxis.set_label_position('right')
    # ax1.set_ylabel('概率密度')
    #x_tcik2 = [10,15,20,25,30]
    plt.xticks(x_tick2)
    #y_tick2 = [0,4,8,12,16,20]
    plt.yticks(y_tick2)
    # ax1.set_xticks(np.arange(len(x_tcik1)))
    # ax1.set_xticklabels(x_tcik1)#,fontsize=10
    ax2.set_xlabel('干旱烈度/%',fontsize=10)
    ax2.set_ylabel('频率/%',fontsize=10)
    ax2.tick_params(axis='both', direction='in',labelsize=10)
    ax2.set_title('(b)',loc='left',fontsize=10)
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
    sns.histplot(log1,bins=bin3,stat='percent',kde=True,color='lightpink',edgecolor='lightgray',label='骤旱',ax=ax3,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
    sns.histplot(log2,bins=bin3,stat='percent',kde=True,color='lightskyblue',edgecolor='lightgray',label='缓旱',ax=ax3,alpha=0.3)
    #plt.xlim(2500,10**5)
    plt.plot(bin_cen5,smoothie5, color='lightpink')
    plt.plot(bin_cen6,smoothie6, color='lightskyblue')
    # ax12 = ax1.twinx()
    # sns.kdeplot(t_fd,color='lightpink',clip=(0,32),ax=ax12)#
    # sns.kdeplot(t_sd,color='lightblue',clip=(0,32),ax=ax12)
    # ax12.yaxis.tick_right()
    # ax12.yaxis.set_label_position('right')
    # ax1.set_ylabel('概率密度')
    #x_tcik3 = np.log10([2500,10**4,10**5])
    x_lable3 = [2500,5000,r"10$^4$",r"5*10$^4$"]#$\mathrm{2500}$   , r"10$^5$"
    plt.xticks(x_tick3, x_lable3,fontsize=10, fontname='Times New Roman')#
    #y_tick3 = [0,10,20,30,40,50,60,70]
    plt.yticks(y_tick3)
    #plt.gca().xaxis.set_major_formatter(FuncFormatter(formatter_func))
    # ax3.set_xticks(np.arange(len(x_tcik3)))
    # ax3.set_xticklabels(x_tcik3)#,fontsize=10
    ax3.set_xlabel("干旱面积/km$^{2}$", fontsize=10)#$\text{\textbf{km}}^{\textbf{2}}$" + r"$\mathrm{km^2}$", ,fontproperties=chinese_font
    ax3.set_ylabel('频率/%',fontsize=10)
    ax3.tick_params(axis='both', direction='in',labelsize=10)
    ax3.set_title('(c)',loc='left',fontsize=10)
    #ax3.legend(loc='upper right',fontsize=10,markerscale=0.6)

    plt.savefig(r'D:\FD\pic\干旱特征\fsd_onset_character_1103.jpg', dpi=300, bbox_inches='tight')

    # ax4 = plt.subplot(3,2,2)
    # #bin4 = list(np.arange(4,36,1))# + [np.inf]
    # sns.histplot(l1_1d,bins='auto',stat='percent',kde=True,color='lightpink',label='骤旱',ax=ax4,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
    # sns.histplot(l3_1d,bins='auto',stat='percent',kde=True,color='lightskyblue',label='缓旱',ax=ax4,alpha=0.3)
    #
    # ax5 = plt.subplot(3,2,4)
    # bin5 = list(np.arange(8,41,1))
    # sns.histplot(l2_1d,bins=bin5,stat='percent',kde=True,color='lightpink',label='骤旱',ax=ax5,alpha=0.3)#kde=True, kde_kws={'bw_adjust': 2},
    # sns.histplot(l4_1d,bins=bin5,stat='percent',kde=True,color='lightskyblue',label='缓旱',ax=ax5,alpha=0.3)
    # x_tcik5 = [20,25,30,35,40]
    # plt.xticks(x_tcik5)
    # y_tick5 = [0,5,10,15,20,25]
# # plt.yticks(y_tick5)
#
# han1, la1 = ax1.get_legend_handles_labels()
# figi.legend(han1, la1, loc='upper center', ncol=2, bbox_to_anchor=(0.5,0.96), fontsize=10)#, markerscale=0.8
# plt.subplots_adjust(hspace=0.25)
# plt.savefig(r'D:\FD\pic\干旱特征\ytz_3devent_character_918.jpg',dpi=500,bbox_inches='tight')
# plt.show()


def draw_lineartrend(ax,cha_l, ylabel,titlw, color1, color2,i, maker):
    # 补全所有年份并填充0
    all_years = pd.DataFrame(index=range(1979, 2024))  # 完整年份范围
    result = cha_l.reindex(all_years.index, fill_value=0)
    print(result)
    result.plot(ax=ax, color=color1, marker=maker, markersize=3)
    slope, _, _, p_value, _ = linregress(result.index, result.values)#np.arange(45)
    # 在图中右上角添加显著性标注
    sign = '*' if p_value < 0.05 else ' '  # 或者用p_mk
    text_str = f"Slope: {slope:.3f} p = {p_value:.3f} {sign}"#\n
    ax.text(
        0.59, 0.97-0.05*i, text_str,
        transform=ax.transAxes,  # 使用坐标轴相对位置
        ha='left', va='top',  # 右对齐+顶部对齐
        fontsize=10, color=color2
    )#bbox=dict(facecolor='none', alpha=0.8, edgecolor='none', boxstyle='round'),
    x = np.arange(1979,2024)
    z = np.polyfit(x, result, 1)
    p = np.poly1d(z)
    ax.plot(x, p(x), color=color2)
    # if ci == 0:
    #     ax[ri,ci].plot(x, p(x), color='lightpink')
    # elif ci == 1:
    #     ax[ri,ci].plot(x, p(x), color='lightskyblue')
    # ax[ri,ci].set_xticks([_ for _ in range(1,45,5)])
    # ax[ri, ci].set_xticklabels([_ for _ in range(1980, 2024, 5)])
    ax.set_xlabel('年份', fontsize=12)
    ax.tick_params(labelsize=12, axis='both')
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(titlw, loc='left', fontsize=12)
# cha_l = [len_fd, len_sd, ini_fd, ini_sd, area_fd/1000, area_sd/1000]
# for indi, cha_li in enumerate(cha_l):
#     ri, ci = indi // 2, indi % 2
#     draw(ri, ci, cha_li)
#     if ri == 0 and ci == 0:
#         ax[ri,ci].set_ylabel('持续时间/候', fontsize=10)
#     elif ri == 1 and ci == 0:
#         ax[ri,ci].set_ylabel('干旱烈度', fontsize=10)
#     elif ri == 2 and ci == 0:
#         ax[ri,ci].set_ylabel('干旱面积/$10^3~\mathrm{km}^2$', fontsize=10)
#     ax[ri,ci].set_title(t_l[indi], loc='left', fontsize=10)

def draw_scatter(l1, l2, ax,ylabel,xlabel, xticks,ax_title, density_bool=False):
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
    if density_bool == False:
        for i in range(len(l2)):
            ax.scatter(l1[i], l2[i], marker='o',s=3,color='k')
    elif density_bool == True:
        x_y = np.vsplit([l1, l2])
        kde_ = stats.gaussian_kde(x_y)
        z_ = kde_(x_y)
        # idx_ = z_.argsort()
        # l1_,l2_,z_ = l1[idx_], l2[idx_], z_[idx_]
        ax.scatter(l1, l2,c=z_, marker='o', s=3, cmap='YlGn')
        #需要增加colorbar

    ax.plot(l1, sm_predict,linewidth=1, color='tab:red')#linestyle='--',
    ax.set_ylabel('%s'%(ylabel), fontsize=10)
    ax.set_xlabel('%s' % (xlabel), fontsize=10)
    #ax.set_xticks(xticks)
    ax.set_title('%s'%(ax_title), fontsize=10,loc='left')

def spearman_significant_test(df):
    re_ = []
    var_ = df.columns
    np_2 = np.zeros((9,9))#(len(L_), len(L_))
    for i in range(len(var_)):
        for j in range(i+1, len(var_)):
            var1, var2 = var_[i], var_[j]
            corr_, p_ = stats.pearsonr(df[var1], df[var2])
            np_2[i,j] = p_
            if p_ <= 0.1 :# and p_ > 0.05:
                re_.append({'var_pair': f'{var1} & {var2}','corrcoef': corr_, 'p_val': p_, 'significant': '*'})
            # elif p_ <= 0.05:
            #     re_.append({'var_pair': f'{var1} & {var2}', 'corrcoef': corr_, 'p_val': p_, 'significant': '**'})
            else:
                re_.append({'var_pair': f'{var1} & {var2}','corrcoef': corr_, 'p_val': p_, 'significant': ' '})
    return re_, pd.DataFrame(re_), np_2

def cor_draw(df_corrcoef, dfsd_corr, ax, p_fd, p_sd, t):
    combined_matrix1 = np.zeros_like(df_corrcoef)
    for i in range(df_corrcoef.shape[0]):
        for j in range(df_corrcoef.shape[1]):
            if i < j:#up triangle_fd
                combined_matrix1[i,j] = df_corrcoef.iloc[i,j]
            elif i > j:
                combined_matrix1[i, j] = dfsd_corr.iloc[i, j]
            else:
                combined_matrix1[i, j] = np.nan
    mask_up = np.tril(np.ones_like(combined_matrix1, dtype=bool), k=-1)
    mask_down = np.triu(np.ones_like(combined_matrix1, dtype=bool), k=1)
    # 创建一个标注矩阵
    annot_fd, annot_sd = df_corrcoef.round(2).astype(str), dfsd_corr.round(2).astype(str)
    for i in range(len(df_corrcoef.columns)):
        for j in range(len(df_corrcoef.columns)):  # i+1即上三角区域
            if i < j:
                p_fd1 = p_fd[i, j]
                # if p_fd1 > 0.1:
                #     annot_fd.iloc[i, j] = ''
                if p_fd1 < 0.1:
                    annot_fd.iloc[i, j] += ' *'
                # elif p_fd1 < 0.05:
                #     annot_fd.iloc[i, j] += ' **'
            elif i > j:
                p_sd1 = p_sd[i, j]
                # if p_sd1 > 0.1:
                #     annot_sd.iloc[i, j] = ''
                if p_sd1 < 0.1:
                    annot_sd.iloc[i, j] += ' *'
                # elif p_sd1 < 0.05:
                #     annot_sd.iloc[i, j] += ' **'
    var_name = ['土壤湿度','降水','温度','风速','潜在蒸发','蒸发','太阳辐射','可降水量','水汽通量散度']
    #fig1 = plt.figure(figsize=(12,6))
    #annot_fd1, annot_sd1 = np.where(mask_up,'',annot_fd), np.where(mask_down,'',annot_sd)
    ax11 = sns.heatmap(combined_matrix1,mask=mask_down,annot=annot_sd,fmt='s',square=True,cbar=False,cmap='Blues',xticklabels=False,yticklabels=False, ax=ax)#
    ax1 = sns.heatmap(combined_matrix1,mask=mask_up,annot=annot_fd,fmt='s',square=True,cbar=False,cmap='Reds',xticklabels=var_name,yticklabels=var_name, ax=ax)
    ax1.xaxis.tick_top()
    ax.set_xticklabels(var_name,rotation=45, fontsize=8, fontweight='bold')
    ax.set_yticklabels(var_name,rotation=0, fontsize=8, fontweight='bold')
    #ax.set_title(t, loc='left', fontsize=10)
    #return fig1
# fig1, ax1 = plt.subplots(1,1, figsize=(12,6))
# cor_draw(fdfdcor, sdsdcor, ax1,p_fddf, p_sdsd, ax1)
#cor_draw(sdfdcor, sdsdcor, ax1[1], p_sdfd, p_sdsd, '(b)')
#plt.savefig(r'D:\FD\pic\fsdhigh_t-1_cor0414.jpg',dpi=300)
#plt.show()


def dbscan_param(data, falg=0, eps=None, mipts=None):#silhouette_score轮廓系数或K距离法
    if falg == 0:#silhouette_score轮廓系数寻优
        best_score, best_eps, best_minpts = 0, 0, 0
        l = []
        for i in eps:
            for j in mipts:
                db_ = DBSCAN(eps=i, min_samples=j)#输入仅是经纬度方法  metric='haversine',因为默认计算距离是欧式距离
                db_predict = db_.fit_predict(data)
                n_cluster_, n_noise_ = len(db_predict) - (1 if -1 in db_predict else 0), list(db_predict).count(-1)
                if n_cluster_ - n_noise_ >= 1 and n_cluster_ >= 2:
                    try:
                        mask_ = db_predict != -1
                        if sum(mask_) >= 1:
                            si_score = silhouette_score(data[mask_], db_predict[mask_])
                            ration_, cluser_ = len(db_predict[db_predict == -1]) / len(db_predict), len(set(db_predict)) - (1 if -1 in db_predict else 0)
                            l.append([i,j,si_score, ration_, cluser_])
                            if si_score > best_score:
                                best_minpts, best_eps, best_score = j, i, si_score
                    except:
                        continue
        df_ = pd.DataFrame(l, columns=['eps', 'minpts', 'si_score', 'ratio', 'cluster'])
        return best_minpts, best_eps, best_score, df_
    #elif falg == 1:#K距离



#先照文献中的与面积进行计算，应该也与烈度、时长均可一算
def calc_Moran_Iindex(coords, values, k):
    #thre_ = lps.weights.min_threshold_distance(coords)
    #weights = lps.weights.DistanceBand(coords, threshold=1.2 * thre_)
    weights = lps.weights.KNN.from_dataframe(coords,k=k)
    moran_i = Moran(values, weights)
    return moran_i.I, moran_i.p_sim, moran_i.z_sim

def check_uncorrect_matrix(weights):
    flag = 0
    if hasattr(weights, 'sparse'):
        sparse_new_matrix = weights.sparse
        print(sparse_new_matrix.shape, sparse_new_matrix.dtype)
        data_new = sparse_new_matrix.data
        # 检查部分数据
        if data_new.dtype == bool:
            flag = -1
        elif np.any(np.isin(data_new, [True, False])):
            flag = -1
    if weights.full()[0].dtype == bool:#检查完整矩阵
         flag = -1
    return flag

def fix_uncorrect_matrix(weights, n):
    if hasattr(weights, 'sparse'):
        if hasattr(weights, 'sparse'):
            sparse_matrix = weights.sparse
            data = sparse_matrix.data.copy()
            # 方法2: 更安全的清理方式
            data_cleaned = np.zeros_like(data, dtype=np.float64)
            for i in range(len(data)):
                if data[i] is True or data[i] == True:
                    data_cleaned[i] = 1.0
                elif data[i] is False or data[i] == False:
                    data_cleaned[i] = 0.0
                else:
                    data_cleaned[i] = float(data[i])
            new_sparse_matrix_ = sparse.csr_matrix((data_cleaned, sparse_matrix.indices, sparse_matrix.indptr), shape=sparse_matrix.shape)
            wsp_ =lps.weights.WSP(new_sparse_matrix_)
            return wsp_.to_W()
    return weights


def create_manual_weights(coords, threshold=1000):
    """完全手动创建权重矩阵"""
    print("手动创建权重矩阵...")
    n = len(coords)

    # 计算距离矩阵
    dist_matrix = distance.cdist(coords, coords)

    # 创建邻居字典和权重字典
    neighbors = {}
    weights_dict = {}

    for i in range(n):
        neighbors[i] = []
        weights_dict[i] = {}

        for j in range(n):
            if i != j and dist_matrix[i, j] <= threshold:
                neighbors[i].append(j)
                # 使用反距离权重
                weights_dict[i][j] = 1.0 / (dist_matrix[i, j] + 1e-10)

    # 从numpy数组创建权重对象
    return lps.weights.W(neighbors, weights_dict)


def mauual_cal_Getis_ordGistar(values, gdf_projected,threshold=1000, alpha=0.1):
    """
        完全手动计算Getis-Ord Gi*并识别冷热点区域
        """
    # 准备数据
    # coords = np.column_stack([gdf.geometry.x, gdf.geometry.y])
    # values = gdf[value_column].values.astype(np.float64)
    n = len(values)

    # 计算基本统计量
    mean_val = np.mean(values)
    std_val = np.std(values)
    if std_val == 0:
        std_val = 1e-10

    # 计算距离矩阵
    #先提取距离
    coords = np.array(list(zip(gdf_projected.geometry.x, gdf_projected.geometry.y)))
    dist_matrix = distance.cdist(coords, coords)

    # 计算Gi*统计量
    Gi_star = np.zeros(n)
    p_values = np.zeros(n)
    significance = np.full(n, 'Not Significant', dtype=object)
    hotspot_type = np.full(n, 'Not Significant', dtype=object)

    for i in range(n):
        weighted_sum = 0.0
        sum_weights = 0.0
        sum_squared_weights = 0.0

        # 计算权重和加权和
        for j in range(n):
            if i != j and dist_matrix[i, j] <= threshold:
                weight = 1.0 / (dist_matrix[i, j] + 1e-10)
                weighted_sum += weight * values[j]
                sum_weights += weight
                sum_squared_weights += weight ** 2

        # 计算Gi*统计量
        if n > 1:
            S = np.sqrt((n * sum_squared_weights - sum_weights ** 2) / (n - 1))
        else:
            S = 1e-10

        if S == 0:
            S = 1e-10

        Gi_star[i] = (weighted_sum - mean_val * sum_weights) / (std_val * S)

        # 计算p值
        p_values[i] = 2 * (1 - stats.norm.cdf(np.abs(Gi_star[i])))

        # 判断显著性
        if p_values[i] < alpha:
            significance[i] = 'Significant'
            if Gi_star[i] > 0:
                hotspot_type[i] = 'Hot Spot'
            elif Gi_star[i] < 0:
                hotspot_type[i] = 'Cold Spot'
        else:
            significance[i] = 'Not Significant'
            hotspot_type[i] = 'Not Significant'
    gi_star = {
        'Gi_star': Gi_star,
        'p_values': p_values,
        'significance': significance,
        'hotspot_type': hotspot_type,
        'coordinates': coords
    }
    thrreshoul_sensitivity_l = [np.mean(Gi_star), np.max(Gi_star), np.min(Gi_star)]
    return gi_star, thrreshoul_sensitivity_l

def calc_Getis_ordGistar(coords, values, k, significant_ = 0.1):
    if any(isinstance(_, bool) for _ in values):
        print(0.2)
    if not isinstance(values, np.ndarray):
        values_arr = np.array(values)
    thre_ = lps.weights.min_threshold_distance(coords)
    weights = lps.weights.DistanceBand.from_array(coords, threshold=1.2*thre_, binary=False, alpha=-1)#lps.weights.KNN.from_array(coords, k=k)#
    #weights.sparse = weights.sparse.astype(np.float64)
    print(weights.weights[0])
    weights.transform = 'r'#行标准化
    print(weights.weights[0])
    new_weights = fix_uncorrect_matrix(weights, 1)
    #muual_weigths = create_manual_weights(coords, threshold=5)
    #计算Gi*统计量
    gi_star = G_Local(values_arr, new_weights, transform='B', star=.5, permutations=999)
    z_, p_ = gi_star.Zs, gi_star.p_sim
    hotspot, coldspot, nonsignificant_ = (z_ > 0)&(p_ <= significant_), (z_ < 0)&(p_ <= significant_), p_ > significant_
    num_hotspot, num_coldspot, num_non_ = np.sum(hotspot), np.sum(coldspot), np.sum(nonsignificant_)
    result_ = {'z_score':z_,'p_value':p_, 'hot_':hotspot, 'cold_':coldspot, 'non_':nonsignificant_, 'hot_num':num_hotspot, 'cold_num':num_coldspot, 'non_num': num_non_, 'hot_index':np.where(hotspot)[0], 'cold_index':np.where(coldspot)[0]}
    k_sensitivity_l = [np.mean(z_), np.max(z_), np.min(z_)]# 'mean_z':np.mean(z_), 'max_z':np.max(z_), 'min_z':np.min(z_),
    return result_, k_sensitivity_l

def draw_hot_coldspot(coords, results, ax, symbol=1, marker='o'):
    if not isinstance(coords, np.ndarray):
        coord_arr = np.array(coords)
    if symbol == 1:
        ax.scatter(coord_arr[np.where(results['hotspot_type'] == 'Hot Spot')[0],0], coord_arr[np.where(results['hotspot_type'] == 'Hot Spot')[0],1], color='tab:red',s=0.5)
        ax.scatter(coord_arr[np.where(results['hotspot_type'] == 'Cold Spot')[0],0], coord_arr[np.where(results['hotspot_type'] == 'Cold Spot')[0],1], color='tab:blue',s=0.5)
    elif symbol == 0:
        ax.scatter(coord_arr[np.where(results['hotspot_type'] == 'Hot Spot')[0],0], coord_arr[np.where(results['hotspot_type'] == 'Hot Spot')[0],1], color='tab:orange', marker='s',s=0.5)
        ax.scatter(coord_arr[np.where(results['hotspot_type'] == 'Cold Spot')[0],0], coord_arr[np.where(results['hotspot_type'] == 'Cold Spot')[0],1], color='dodgerblue', marker='s',s=0.5)



def pls_cross_validation(max_components, X,y, nsplits, cv_=5):#KFold
    #cv_ = KFold(n_splits=nsplits, shuffle=True, random_state=42)
    rsme_l = []
    for compi in range(1, max_components+1):
        reg_model_ = PLSRegression(n_components=compi)
        score_ = cross_val_score(reg_model_,X, y, cv=cv_, scoring='neg_mean_squared_error')
        rsme_ = np.sqrt(-score_).mean()
        rsme_l.append(rsme_)
    optimal_n_comp_index_ = np.argmin(rsme_l)
    optimal_n_comp_, min_score_ = [_ for _ in range(1, max_components+1)][optimal_n_comp_index_], rsme_l[optimal_n_comp_index_]
    improvement_l = []
    for i in range(1, len(rsme_l)):
        improvementi_ = (rsme_l[i-1] - rsme_l[i]) / rsme_l[i-1] * 100
        improvement_l.append(improvementi_)
    return optimal_n_comp_, min_score_, improvement_l

#计算variable importance in projection
def _calculate_vips(model):   #Where model is a trained instance of a PLSRegression object.
    t = model.x_scores_
    w = model.x_weights_
    q = model.y_loadings_
    p, h = w.shape   #p行h列
    vips = np.zeros((p,))
    s = np.diag(np.matmul(np.matmul(np.matmul(t.T,t),q.T), q)).reshape(h, -1)
    total_s = np.sum(s)
    for i in range(p):
        weight = np.array([ (w[i,j] / np.linalg.norm(w[:,j]))**2 for j in range(h) ])
        vips[i] = np.sqrt(p*(np.matmul(s.T, weight))/total_s)
    return vips


def draw_var_importance(x_l,y_l1, y_l2, ax, color1,width1, name1, name2, name3, name31, name32, model_=0, **kwargs):
    y_combined = np.concatenate([y_l1, y_l2])
    print(y_combined)
    plot_data = pd.DataFrame({name1:x_l*2, name2:y_combined, name3:[name31]*len(x_l)+[name32]*len(x_l)})
    bar1 = sns.barplot(data=plot_data, x=name1, y=name2, hue=name3, ax=ax, palette=color1, fill=True, width=width1, dodge=True,legend=False)
    if model_ == 0 or model_ == 1:
        non_empty_patches = [patch for patch in bar1.patches if patch.get_height() > 0]
        for i, bari in enumerate(non_empty_patches):
            cueent_posi_, current_height_ = bari.get_x(), bari.get_height()
            #bari.set_x(cueent_posi_ + param1)
            bar1.text(bari.get_x() + bari.get_width() / 2, current_height_, f'{current_height_:.2f}', ha='center',va='bottom', fontsize=12)# current_height_ + 0.01
    elif model_ == 2:
        non_empty_patches = [patch for patch in bar1.patches if patch.get_height() != 0]
        if kwargs:
            p_l1, p_l2 = kwargs['p_l1'], kwargs['p_l2']
            p_combined = np.concatenate([p_l1, p_l2])
            name4 = kwargs['name4']
            plot_data[name4] = p_combined
            for i, (xi, pi) in enumerate(zip(non_empty_patches, plot_data[name4])):
                y_pos1 = xi.get_height() if xi.get_height() >= 0 else xi.get_height()-0.002
                if i < len(x_l):
                    x_pos1 = xi.get_x()+ xi.get_width() / 2
                    bar1.text(x_pos1,y_pos1, f'{xi.get_height():.2f}', ha='center', va='bottom' if xi.get_height() > 0 else 'top', fontsize=16)
                else:
                    x_pos1 = xi.get_x() + xi.get_width() / 2
                    bar1.text(x_pos1 + 0.05, y_pos1, f'{xi.get_height():.2f}', ha='center',va='bottom' if xi.get_height() > 0 else 'top', fontsize=16)
                if pi <= 0.1:
                    y_pos2 = xi.get_height()-0.02 if xi.get_height() >= 0 else xi.get_height() + 0.02
                    bar1.text(x_pos1, y_pos2, '*', ha='center', va='bottom' if xi.get_height() > 0 else 'top', fontsize=12)
        else:
            for i, xi in enumerate(non_empty_patches):
                y_pos1 = xi.get_height() if xi.get_height() >= 0 else xi.get_height()-0.01
                if i < len(x_l):
                    x_pos1 = xi.get_x() + xi.get_width() / 2
                    bar1.text(x_pos1, y_pos1, f'{xi.get_height():.2f}', ha='center',va='bottom' if xi.get_height() > 0 else 'top', fontsize=16)
                else:
                    x_pos1 = xi.get_x() + xi.get_width() / 2
                    bar1.text(x_pos1+ 0.05, y_pos1, f'{xi.get_height():.2f}', ha='center',va='bottom' if xi.get_height() > 0 else 'top', fontsize=16)
    if model_ == 0:
        ax.axhline(y=1,color='k', linestyle='--', linewidth=1)
    if model_ == 2:
        ax.axhline(y=0,color='k', linewidth=1)
    # ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    # ax.tick_params(axis='both', labelsize=8)
    # legend = ax.get_legend()
    # if legend:
    #     plt.legend(loc='upper right',ncol=2)
    #     # 直接设置标题字体属性，不改变文字
    #     legend_title = legend.get_title()
    #     legend_title.set_fontsize(8)
    #     # legend_title.set_fontweight('bold')
    #     # legend_title.set_color('darkblue')
    #     # 设置图例项字体
    #     for text in legend.get_texts():
    #         text.set_fontsize(8)
    #         #text.set_color('navy')

def draw_var_importance_upgrade(x_l,Y_L, ax, color1,width1, name1, name2, name3, name3l, model_=0, **kwargs):
    y_combined = np.concatenate(Y_L)
    print(y_combined, x_l*len(Y_L))
    name3_l = [name3i for name3i in name3l for _ in range(len(x_l))]
    print(name3_l)
    plot_data = pd.DataFrame({name1:x_l*len(Y_L), name2:y_combined, name3:name3_l})
    bar1 = sns.barplot(data=plot_data, x=name1, y=name2, hue=name3, ax=ax, palette=color1, fill=True, width=width1, dodge=True)
    if model_ == 0 or model_ == 1:
        non_empty_patches = [patch for patch in bar1.patches if patch.get_height() > 0]
        for i, bari in enumerate(non_empty_patches):
            cueent_posi_, current_height_ = bari.get_x(), bari.get_height()
            #bari.set_x(cueent_posi_ + param1)
            bar1.text(bari.get_x() + bari.get_width() / 2, current_height_, f'{current_height_:.2f}', ha='center',va='bottom', fontsize=12)# current_height_ + 0.01
    elif model_ == 2:
        non_empty_patches = [patch for patch in bar1.patches if patch.get_height() != 0]
        if kwargs:
            P_L = kwargs['p_l']
            p_combined = np.concatenate(P_L)
            name4 = kwargs['name4']
            plot_data[name4] = p_combined
            for i, (xi, pi) in enumerate(zip(non_empty_patches, plot_data[name4])):
                y_pos1 = xi.get_height() if xi.get_height() >= 0 else xi.get_height()-0.002
                if i < len(x_l):
                    x_pos1 = xi.get_x()+ xi.get_width() / 2
                    bar1.text(x_pos1,y_pos1, f'{xi.get_height():.2f}', ha='center', va='bottom' if xi.get_height() > 0 else 'top', fontsize=16)
                else:
                    x_pos1 = xi.get_x() + xi.get_width() / 2
                    bar1.text(x_pos1 + 0.05, y_pos1, f'{xi.get_height():.2f}', ha='center',va='bottom' if xi.get_height() > 0 else 'top', fontsize=16)
                if pi <= 0.1:
                    y_pos2 = xi.get_height()-0.02 if xi.get_height() >= 0 else xi.get_height() + 0.02
                    bar1.text(x_pos1, y_pos2, '*', ha='center', va='bottom' if xi.get_height() > 0 else 'top', fontsize=12)
        else:
            for i, xi in enumerate(non_empty_patches):
                y_pos1 = xi.get_height() if xi.get_height() >= 0 else xi.get_height()-0.01
                if i < len(x_l):
                    x_pos1 = xi.get_x() + xi.get_width() / 2
                    bar1.text(x_pos1, y_pos1, f'{xi.get_height():.2f}', ha='center',va='bottom' if xi.get_height() > 0 else 'top', fontsize=16)
                else:
                    x_pos1 = xi.get_x() + xi.get_width() / 2
                    bar1.text(x_pos1+ 0.05, y_pos1, f'{xi.get_height():.2f}', ha='center',va='bottom' if xi.get_height() > 0 else 'top', fontsize=16)
    if model_ == 0:
        ax.axhline(y=1,color='k', linestyle='--', linewidth=1)
    if model_ == 2:
        ax.axhline(y=0,color='k', linewidth=1)

def rf_params_(X,y, trials=10, random_states=42):
    def rf_params_validation1(trial,cv_=5):
        params_ = {'n_estimators': trial.suggest_int('n_estimators', 1,200,1),
                   'max_depth': trial.suggest_int('max_depth', 1,10,1),
                   'min_samples_split':trial.suggest_int('min_samples_split',2,10,1)}
        rf_ = RandomForestRegressor(**params_, random_state=random_states)
        score_ = cross_val_score(rf_, X,y, cv=cv_, scoring='neg_mean_squared_error')
        rsme_ = np.sqrt(-score_).mean()
        return rsme_

    def rf_params_validation2(trial,base_params_, cv_=5):
        params_ = {'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1,10,1),
                   'max_features': trial.suggest_categorical('max_features', ['sqrt','log2',None])}
        input_params_ = {**base_params_, **params_}
        rf_ = RandomForestRegressor(**input_params_, random_state=random_states)
        score_ = cross_val_score(rf_, X,y, cv=cv_, scoring='neg_mean_squared_error')
        rsme_ = np.sqrt(-score_).mean()
        return rsme_

    stage1_ = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    stage1_.optimize(rf_params_validation1, n_trials=trials)

    stage2_ = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    obj_params2 = lambda trial: rf_params_validation2(trial, stage1_.best_params)
    stage2_.optimize(obj_params2, n_trials=trials)

    best_params_, best_scores = {**stage1_.best_params, **stage2_.best_params}, stage2_.best_value

    return best_params_, best_scores

#检验RF中feature的P值
def permuta_feature(model_, X, y, n_repeats=5):
    result_ = permutation_importance(model_, X, y,n_repeats=n_repeats, random_state=42)
    important_mean_, important_std_ = result_.importances_mean, result_.importances_std
    #print(important_mean_, important_std_)
    p_l = []
    for i in range(len(important_std_)):
        if important_std_[i] > 0:
            z_ = important_mean_[i] / (important_std_[i] / np.sqrt(n_repeats))
            p_ = 2 * (1 - stats.norm.cdf(abs(z_)))
        else:
            p_ = 1
        p_l.append(p_)
    return p_l, important_mean_, important_std_
# 最优模型的偏差-方差分解----暂不需要
def analyze_optimal_model(rf, X_test, y_test):
    all_preds = np.array([tree.predict(X_test) for tree in rf.estimators_])
    mean_preds = np.mean(all_preds, axis=0)

    # 偏差²
    bias_squared = np.mean((mean_preds - y_test) ** 2)

    # 方差
    variance = np.mean(np.var(all_preds, axis=0))

    # 总误差
    total_error = np.mean((mean_preds - y_test) ** 2)

    return bias_squared, variance, total_error


from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from collections import defaultdict


# 在RF中处理相关要素
def hierarchical_feature_clustering(X, threshold=1.0):
    """
    通过层次聚类处理相关特征
    """
    # 1. 计算特征间的Spearman相关系数（捕捉线性+非线性相关）
    corr = spearmanr(X).correlation
    corr = (corr + corr.T) / 2  # 确保对称
    np.fill_diagonal(corr, 1)  # 对角线设为1

    # 2. 将相关系数转换为距离矩阵
    distance_matrix = 1 - np.abs(corr)  # 相关性强 → 距离小

    # 3. 使用Ward方法进行层次聚类
    dist_linkage = hierarchy.ward(squareform(distance_matrix))

    # 4. 根据阈值切割聚类树，得到特征簇
    cluster_ids = hierarchy.fcluster(dist_linkage, threshold, criterion="distance")

    # 5. 从每个簇中选择一个代表性特征
    cluster_id_to_feature_ids = defaultdict(list)
    for idx, cluster_id in enumerate(cluster_ids):
        cluster_id_to_feature_ids[cluster_id].append(idx)

    # 选择每个簇的第一个特征作为代表
    selected_features = [v[0] for v in cluster_id_to_feature_ids.values()]
    selected_features_names = X.columns[selected_features]

    return selected_features_names, dist_linkage, cluster_ids
