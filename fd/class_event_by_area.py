# -*- coding: utf-8 -*-
import numpy as np
import json
import pandas as pd
import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
from drought_circular_ananlysis_1 import cal_pentad_to_date
from func_of_variable_relation import check_onset_point
import xarray as xr

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']

def cal_eventdate_arr_(la_, df, num1, num2, **kwargs):   #num1日或候，num2爆发阶段或全阶段
    if num1 == 0:
        date_arr_ = np.zeros((45,183))
        for lai in la_:
            rowi = df[df['label'] == lai]
            start_ = rowi['start_'].values[0]
            if num2 == 0:
                length_ = rowi['length'].values[0]
            if num2 == 1:
                sm_, num = kwargs.get('sm_ds'), kwargs.get('dought_type')
                length_ = check_onset_point(sm_, rowi, num) + 1
            event_pentad_l = [start_ + i for i in range(0, length_)]
            event_date_l = []
            for pentadi in event_pentad_l:
                event_datei = cal_pentad_to_date(pentadi)
                event_date_l1 = [event_datei + datetime.timedelta(days=di) for di in range(0, 5)]  ##此处仅考虑4-9月份，不需考虑闰年2月29
                event_date_l.extend(event_date_l1)
            for di in event_date_l:
                yri = di.year
                if datetime.datetime(yri,4,1) <= di <= datetime.datetime(yri,9,30):
                    delta_di_ = di - datetime.datetime(yri,4,1)
                    if date_arr_[yri-1979, delta_di_.days] == 0:
                        date_arr_[yri - 1979, delta_di_.days] = 1
                    elif date_arr_[yri-1979, delta_di_.days] == 1:
                        continue
        return date_arr_
    elif num1 == 1:
        pentad_arr_ = np.zeros((45, 37))
        for lai in la_:
            rowi = df[df['label'] == lai]
            start_ = rowi['start_'].values[0]
            length_ = rowi['length'].values[0]
            event_pentad_l = [start_ + i for i in range(0, length_)]
            for pentadi in event_pentad_l:
                yri, delta_pentad = pentadi // 73, pentadi % 73
                if 18 <= delta_pentad <= 54:
                    if pentad_arr_[yri, delta_pentad-18] == 0:
                        pentad_arr_[yri, delta_pentad - 18] = 1
                    elif pentad_arr_[yri, delta_pentad-18] == 1:
                        continue
        return pentad_arr_

def calss_event_by_area(la_, df, diff_num):
    la_l1, la_l2, la_l3 = [], [], []
    for lai in la_:
        rowi = df[df['label'] == lai]
        area_ = rowi['total_grid'].values
        area_average, area_max = np.mean(area_), np.max(area_)
        if diff_num == 0:
            if 4<= area_average < 16:
                la_l1.append(lai)
            # elif 8 <= area_average < 16:
            #     la_l2.append(lai)
            elif 16 <= area_average:
                la_l3.append(lai)
        elif diff_num == 1:
            if 4<= area_max < 16:
                la_l1.append(lai)
            # elif 8 <= area_max < 16:
            #     la_l2.append(lai)
            elif 16 <= area_max:
                la_l3.append(lai)
    dic_ = {'fd_type1_area1':la_l1, 'fd_type1_area2':la_l2, 'fd_type1_area3':la_l3}

    return dic_


def draw_eventdate_distribution(arr_, ax, num1, num2):
    if num2 == 0:
        colors =['white','k']
        cmap_ = matplotlib.colors.ListedColormap(colors)
    elif num2 == 1:
        colors = ['white', 'tab:red']
        cmap_ = matplotlib.colors.ListedColormap(colors)

    ax.imshow(arr_[:,::-1].T, cmap=cmap_, aspect='auto', alpha=0.6)

    ax.set_xticks([i for i in range(1, 42, 5)])
    ax.set_xticklabels([i for i in range(1980,2021,5)], fontsize=16)
    if num1 == 0:
        ax.set_yticks([0,30,61,91,122,153,182])
        ax.set_yticklabels(['Sep30','Sep1','Aug1','Jul1','Jun1','May1','Apr1'], fontsize=16)
    elif num1 == 1:
        ax.set_yticks([0, 6, 12, 18, 24, 30])
        ax.set_yticklabels(['Sep', 'Aug', 'Jul', 'Jun', 'May', 'Apr'], fontsize=16)

    return ax

if __name__ == '__main__':
    fd_df = pd.read_csv(r'D:\yilw\FD\fd_3d改仅用长江上游shp内的格点_0115_补充时间.csv')
    sd_df = pd.read_csv(r'D:\yilw\FD\sd_3d改仅用长江上游shp内的格点_0115_补充时间.csv')

    ds = xr.open_dataset(r'D:\yilw\FD\data_\1979_per_alltime.nc')
    sm_ = ds['sm'].values

    with open(r'D:\yilw\FD\pic\水文气象要素pic\result_ET_perpentad_0115.json','r') as f:
        label_ = json.load(f)
    fd_label1, fd_label2 = label_['fd_type1'], label_['fd_type2']
    sd_label1, sd_label2 = label_['sd_type1'], label_['sd_type2']

    fd_1_dic_, sd_1_dic_ = calss_event_by_area(fd_label1, fd_df, 1), calss_event_by_area(sd_label1, sd_df, 1)

    # with open(r'D:\yilw\FD\pic\水文气象要素pic\fd_type1_classeventbymxaarea_0309面积分两类.json', 'w') as f:
    #     json.dump(fd_1_dic_, f)
    # with open(r'D:\yilw\FD\pic\水文气象要素pic\sd_type1_classeventbymxaarea_0309面积分两类.json', 'w') as f:
    #     json.dump(sd_1_dic_, f)


    with open(r'D:\yilw\FD\pic\水文气象要素pic\fd_type1_classeventbymxaarea_0309面积分两类.json','r') as f:
        fd_type1_label_ = json.load(f)
    fd_type1_label_1, fd_type1_label_2, fd_type1_label_3 = fd_type1_label_['fd_type1_area1'], fd_type1_label_['fd_type1_area2'], fd_type1_label_['fd_type1_area3']
    with open(r'D:\yilw\FD\pic\水文气象要素pic\sd_type1_classeventbymxaarea_0309面积分两类.json','r') as f:
        sd_type1_label_ = json.load(f)
    sd_type1_label_1, sd_type1_label_2, sd_type1_label_3 = sd_type1_label_['fd_type1_area1'], sd_type1_label_['fd_type1_area2'], sd_type1_label_['fd_type1_area3']

    fd_date_arr1, sd_date_arr1 = cal_eventdate_arr_(fd_label1, fd_df,0,0), cal_eventdate_arr_(sd_label1, sd_df,0,0)
    fd_onsetdate_arr1, sd_onsetdate_arr1 = cal_eventdate_arr_(fd_label1, fd_df, 0, 1, sm_ds=sm_, dought_type=1), cal_eventdate_arr_(sd_label1, sd_df, 0, 1, sm_ds=sm_, dought_type=0)

    fig1, ax1 = plt.subplots(1,2, figsize=(15,8))
    fd_ax, sd_ax = draw_eventdate_distribution(fd_date_arr1, ax1[0],0,0), draw_eventdate_distribution(sd_date_arr1, ax1[1],0,0)
    fd_ax1, sd_ax1 = draw_eventdate_distribution(fd_onsetdate_arr1, ax1[0], 0,1), draw_eventdate_distribution(sd_onsetdate_arr1,ax1[1], 0,1)
    fd_ax.set_title('(a) 骤旱', loc='left', fontsize=18), sd_ax.set_title('(b) 缓旱', loc='left', fontsize=18)

    plt.tight_layout()
    fig1.savefig(r'D:\yilw\FD\pic\环流系统\一些时间面积特征\fsd_type1_date_distribution_0317面积不分类_maxarea.jpg', dpi=300)
    plt.show()
