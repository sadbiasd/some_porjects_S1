# -*- coding:utf-8 -*-
from cmath import nan
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import json
import ast
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib
matplotlib.use('TkAgg')
from func_of_variable_relation import distinguish_event_con1, event_var, cal_var_evolution, draw_var_evo_boxplot, select_k_cluster_, cal_grid_event_freq, time_con1, time_con1_1, time_con2, time_con3, deter_has_recoverstage, check_onset_point
from func_to_process_droughtcharacter0816 import draw_var_importance, draw_var_importance_upgrade #draw_var_importance需返回原函数调整图例
from drought_circular_ananlysis_1 import cal_pentad_to_date, gather_event_date_bymn

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']


# #计算CTP-HI
# def calc_ctp_hi():

#calc两步走sm-LE-LCL
def calc_lcl(tem_arr, tdm_arr):

    lcl1 = 125 * (tem_arr - (tdm_arr - 273.15))
    # if lcl1 < 0:# t2m和t2dm有问题。。。
    #     lcl1 = nan
    lcl11 = np.where(lcl1<0, np.nan, lcl1)
    # elif method == 1:
    #     #先计算dewpoint by rhum, 再计算lcl, 1000hPa都离地好远。。。
    return lcl11

def calc_le(e_arr):
    nanboda = 2.45 * 1e6 #J/kg
    e_rate_arr = e_arr / 86400 # m/s
    e_flux_arr = e_rate_arr * 1000 #kg/m**2/s, 1000为水的密度
    le_arr = nanboda * e_flux_arr

    return le_arr

def calc_h_hp(ssr_arr, e_arr, pev_arr):
    le_arr1, lep_arr1 = calc_le(e_arr), calc_le(pev_arr)
    h_arr, hp_arr = -(ssr_arr - le_arr1), -(pev_arr - lep_arr1)

    return h_arr, hp_arr

def boostrap_laindex(l1, l2, l3, method_num, n_bootstrap=50000, ci_percent=95):
    np.random.seed(123)
    cor1, p1 = pearsonr(l1, l2)
    cor2, p2 = pearsonr(l2, l3)

    if method_num == 0:
        cor_1 = cor1 * cor2
    elif method_num == 1:
        cor_1 = cor1 - cor2
    elif method_num == 2:
        cor_1 = cor1

    n_ = len(l1)
    resample_l = []

    for i in range(n_bootstrap):
        idx1 = np.random.choice(n_, size=n_, replace=True)
        l11, l21 = [l1[j] for j in idx1], [l2[j] for j in idx1]
        cor1_resmple, _ = pearsonr(l11, l21)

        idx2 = np.random.choice(n_, size=n_, replace=True)
        l22, l32 = [l2[j] for j in idx2], [l3[j] for j in idx2]
        cor2_resmple, _ = pearsonr(l22, l32)

        if method_num == 0:
            cor_1_resample = cor1_resmple * cor2_resmple
            resample_l.append(cor_1_resample)
        elif method_num == 1:
            cor_1_resample = cor1_resmple - cor2_resmple
            resample_l.append(cor_1_resample)
    #print(resample_l)
    #计算置信区间
    ci_lowwer = np.percentile(np.array(resample_l), (100-ci_percent) /2)
    ci_upper = np.percentile(np.array(resample_l), 100 - (100-ci_percent) /2)
    p_ = 2* min(np.mean(np.array(resample_l)<=0), np.mean(np.array(resample_l)>=0))

    return cor_1, p_, resample_l


def calc_la1(sm_arr, le_arr, lcl_arr, lcl_std, retunr_val=0):
    #计算lcl及t2m标准差及pearson: 标准差以参与进来的每个格点的平均， pearson照旧
    #fd和sd，做一个全部事件的，再做一个不同范围的，每个指数都可以这样算
    lcl_std_mean = np.nanmean(lcl_std)
    # cor1_,p1_ = pearsonr(sm_arr, le_arr)
    # cor2_, p2_ = pearsonr(le_arr, lcl_arr)
    cor_, p_, l = boostrap_laindex(sm_arr, le_arr, lcl_arr, 0)
    la1 = lcl_std_mean * cor_

    if retunr_val == 0:
        return la1, p_
    elif retunr_val == 1:
        return la1, p_, l

#计算pai
def cal_pai(h_l, hp_l, tem_l, return_val=0):#输入距平项
    # cor_, p_ = pearsonr(h_l, tem_l)
    # corp_, pp_ = pearsonr(hp_l, tem_l)
    # pai = cor_ - corp_
    cor_, p_, l = boostrap_laindex(h_l, tem_l, hp_l, 1)

    if return_val == 0:
        return cor_, p_
    elif return_val == 1:
        return cor_, p_, l

#计算蒸发和温度相关系数
def calc_corr_e_tem(e_l, tem_l):
    cor_, p_ = pearsonr(e_l, tem_l)
    return cor_, p_

#还有一种类似一步走的，暂时不想用


def boostrap_delta_laindex(l1, l2, l3, l4, l1_1, l2_2, l3_3, l4_4, method_num, n_bootstrap=50000, ci_percent=95):
    np.random.seed(123)
    if method_num == 0:
        cor1, _ = calc_la1(l1, l2, l3, l4)
        cor1_1, _ = calc_la1(l1_1, l2_2, l3_3, l4_4)
    elif method_num == 1:
        cor1, _ = cal_pai(l1, l2, l3)
        cor1_1, _ = cal_pai(l1_1, l2_2, l3_3)
    elif method_num == 2:
        cor1, _ = calc_corr_e_tem(l1, l2)
        cor1_1, _ = calc_corr_e_tem(l1_1, l2_2)
    cor_1 = cor1_1 - cor1

    n_, n_1 = len(l1), len(l1_1)
    resample_l, resample_l1 = [], []

    if method_num == 0:
        _, _, resample_l = calc_la1(l1, l2, l3, l4, retunr_val=1)
    elif method_num == 1:
        _, _, resample_l = cal_pai(l1, l2, l3, return_val=1)
    elif method_num == 2:
        for i in range(n_bootstrap):
            idx1 = np.random.choice(n_, size=n_, replace=True)
            l11, l21 = [l1[j] for j in idx1], [l2[j] for j in idx1]
            cor1, _ = calc_corr_e_tem(l11, l21)
            resample_l.append(cor1)

    if method_num == 0:
        _, _, resample_l1 = calc_la1(l1_1, l2_2, l3_3, l4_4, retunr_val=1)
    elif method_num == 1:
        _, _, resample_l1 = cal_pai(l1_1, l2_2, l3_3, return_val=1)
    elif method_num == 2:
        for i in range(n_bootstrap):
            idx2 = np.random.choice(n_1, size=n_1, replace=True)
            l1_11, l2_21 = [l1_1[j] for j in idx2], [l2_2[j] for j in idx2]
            cor1, _ = calc_corr_e_tem(l1_11, l2_21)
            resample_l1.append(cor1)

    delta_l = np.array(resample_l1) - np.array(resample_l)
    #print(resample_l)
    #计算置信区间
    # ci_lowwer = np.percentile(np.array(resample_l), (100-ci_percent) /2)
    # ci_upper = np.percentile(np.array(resample_l), 100 - (100-ci_percent) /2)
    p_ = 2* min(np.mean(np.array(delta_l)<=0), np.mean(np.array(delta_l)>=0))

    return cor_1, p_

def event_date_grids_bymn(la_, df, stage_num, mn1, mn2, **kwargs):
    early_grid_dic, onset_grid_dic, recover_grid_dic = {}, {}, {}
    early_panted_dic, onset_panted_dic, recover_panted_dic = {}, {}, {}
    early_label_inmn, onset_label_inmn, recover_label_inmn = [], [], []
    sm_, drought_type = kwargs['sm_ds'], kwargs['dought_type']
    for lai in la_:
        rowi = df[df['label'] == lai]
        # dai_mn = rowi['月'].values
        if rowi['月'].isin(range(mn1, mn2 + 1)).any():
            inten_ = rowi['intensity'].values
            start_end_posi_ = check_onset_point(sm_, rowi, drought_type)#start_end_posi_ = np.argmax(inten_)
            start_ = rowi['start_'].values[0]
            length_ = rowi['length'].values[0]
            if stage_num == 1:  # 前期阶段
                g_l, g_l1 = [], []
                for indi in range(3):
                    grid_2 = rowi['grid1'].values[indi].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
                    grid_1 = grid_2.replace(', ', ',')
                    grid_ = ast.literal_eval(grid_1)
                    for gi in grid_:
                        for gi2 in gi:
                            if isinstance(gi2, list):
                                g_l.append(gi2)
                            else:
                                g_l.append(gi)
                    for g_li in g_l:
                        if g_li not in g_l1:
                            g_l1.append(g_li)
                early_grid_dic[lai] = g_l1
                early_panted_dic[lai] = [start_ + i for i in range(-3,0)]
                early_label_inmn.append(lai)

            if stage_num == 2:  # 爆发阶段
                g_l, g_l1 = [], []
                for indi in range(start_end_posi_ + 1):
                    grid_2 = rowi['grid1'].values[indi].replace('[  ', '[ ').replace('[ ', '[').replace('   ','  ').replace('  ', ' ')
                    grid_1 = grid_2.replace(', ', ',')
                    grid_ = ast.literal_eval(grid_1)
                    for gi in grid_:
                        for gi2 in gi:
                            if isinstance(gi2, list):
                                g_l.append(gi2)
                            else:
                                g_l.append(gi)
                    for g_li in g_l:
                        if g_li not in g_l1:
                            g_l1.append(g_li)
                onset_grid_dic[lai] = g_l1
                onset_panted_dic[lai] = [start_ + i for i in range(0, start_end_posi_+1)]
                onset_label_inmn.append(lai)

            elif stage_num == 3:  # 恢复阶段
                if length_ > start_end_posi_ + 1:  # 判断是否有恢复阶段
                    g_l, g_l1 = [], []
                    for indi in range(start_end_posi_+1, length_):
                        grid_2 = rowi['grid1'].values[indi].replace('[  ', '[ ').replace('[ ', '[').replace('   ','  ').replace('  ', ' ')
                        grid_1 = grid_2.replace(', ', ',')
                        grid_ = ast.literal_eval(grid_1)
                        for gi in grid_:
                            for gi2 in gi:
                                if isinstance(gi2, list):
                                    g_l.append(gi2)
                                else:
                                    g_l.append(gi)
                        for g_li in g_l:
                            if g_li not in g_l1:
                                g_l1.append(g_li)
                    recover_grid_dic[lai] = g_l1
                    recover_panted_dic[lai] = [start_ + start_end_posi_  + i for i in range(1, length_ - start_end_posi_)]
                    recover_label_inmn.append(lai)

    if stage_num == 1:
        print(early_panted_dic)
        print(early_grid_dic)
        return early_grid_dic, early_panted_dic, early_label_inmn
    elif stage_num == 2:
        print(onset_panted_dic)
        print(onset_grid_dic)
        return onset_grid_dic, onset_panted_dic, onset_label_inmn
    elif stage_num == 3:
        print(recover_panted_dic)
        print(recover_grid_dic)
        return recover_grid_dic, recover_panted_dic, recover_label_inmn

def gather_peryr_date_grid(arr, la_, pentad_dic, grid_dic):
    event_l, yr_l = [], []
    for lai in la_:
        pentadi_, grid_ = pentad_dic[lai], grid_dic[lai]
        arr_1 = arr.reshape((81,121,73,45))
        for pentadi2 in pentadi_:
            pentadi3, yri = pentadi2 % 73, pentadi2 // 73
            print(lai, grid_)
            var_yr = arr_1[np.array(grid_)[:,0], np.array(grid_)[:,1], pentadi3, :]
            var_yr_mean_ = np.mean(var_yr)#一个事件一个候下的所有格点暂定全部平均
            var_event = arr_1[np.array(grid_)[:,0], np.array(grid_)[:,1], pentadi3,yri]
            var_event_mean_ = np.mean(var_event)
            event_l.append(var_event_mean_), yr_l.append(var_yr_mean_)

    return event_l, yr_l

if __name__ == '__main__':
    ds = xr.open_dataset(r'D:\yilw\FD\data_\1979_per_alltime.nc')
    sm_per = ds['sm'].values

    fd_df = pd.read_csv(r'D:\yilw\FD\fd_3d改仅用长江上游shp内的格点_0115_补充时间.csv', index_col=0)
    sd_df = pd.read_csv(r'D:\yilw\FD\sd_3d改仅用长江上游shp内的格点_0115_补充时间.csv', index_col=0)

    # with open(r'D:\yilw\FD\pic\水文气象要素pic\fd_type1_classeventbymxaarea_0309面积分两类.json') as f1:
    #     label_ = json.load(f1)
    # fd_label1, fd_label2, fd_label3 = label_['fd_type1_area1'], label_['fd_type1_area2'], label_['fd_type1_area3']
    #
    # with open(r'D:\yilw\FD\pic\水文气象要素pic\sd_type1_classeventbymxaarea_0309面积分两类.json') as f2:
    #     label_2 = json.load(f2)
    # sd_label1, sd_label2, sd_label3 = label_2['fd_type1_area1'], label_2['fd_type1_area2'], label_2['fd_type1_area3']
    with open(r'D:\yilw\FD\pic\水文气象要素pic\result_ET_perpentad_0115.json','r') as f:
        label_ = json.load(f)
    fd_label1, fd_label2 = label_['fd_type1'], label_['fd_type2']
    sd_label1, sd_label2 = label_['sd_type1'], label_['sd_type2']

    sm_ = xr.open_dataset(r'D:\yilw\FD\data_\sm_3285.nc')  # 画evolve得用percent   sm_3285  1979_per_alltime  sm_scaler_3285
    smvl1_ = xr.open_dataset(r'D:\yilw\FD\data_\swvl1_3285_0126.nc')
    w10_ = xr.open_dataset(r'D:\yilw\FD\data_\wind10_speed_3285.nc')
    pev_ = xr.open_dataset(r'D:\yilw\FD\data_\pev_new_3285.nc')
    e_ = xr.open_dataset(r'D:\yilw\FD\data_\e_new_3285.nc')
    ssr_ = xr.open_dataset(r'D:\yilw\FD\data_\ssr_3285.nc')
    q_ = xr.open_dataset(r'D:\yilw\FD\data_\q_3285.nc')
    lats, lons = sm_.coords['lat'].values, sm_.coords['lon'].values
    pre_ = xr.open_dataset(r'D:\yilw\FD\data_\tp_3285_0107.nc')
    tem_ = xr.open_dataset(r'D:\yilw\FD\data_\t2m_3285.nc')
    wp_ = xr.open_dataset(r'D:\yilw\FD\data_\wp_3285.nc')
    dem_ = xr.open_dataset(r'D:\yilw\FD\data_\d2m_3285_0124.nc')
    # L_ = [sm_['sm'].values * 1000, pre_['tp'].values * 1000, tem_['t2m'].values, w10_['wind10_speed'].values,pev_['pev_new'].values * (-1) * 1000, e_['e_new'].values * (-1) * 1000, ssr_['ssr'].values / (86400),q_['q'].values, wp_['wp'].values]
    # L_1 = [sm_, pre_, tem_, w10_, pev_, e_, ssr_, q_, wp_]

    lcl_ = calc_lcl(tem_['t2m'].values, dem_['d2m'].values)
    lcl_std = np.std(lcl_.reshape(-1,45),axis=1).reshape(-1,1)
    lcl_std_reshape = np.repeat(lcl_std.reshape(81,121,73), 45, axis=2)
    le_ = calc_le(e_['e_new'].values* (-1))
    h_, hp_ = calc_h_hp(ssr_['ssr'].values / (86400), e_['e_new'].values, pev_['pev_new'].values)

    #以候为尺度计算fd和sd的指数差并绘图，同时绘图，一类面积一张图
    fig1, ax1 = plt.subplots(1, 3, figsize=(15, 5))  # , constrained_layout=True
    #ax31[1, 1].axis('off'), ax31[1, 0].axis('off')
    #ax31_3 = fig31.add_axes([0.27, 0.08, 0.45, 0.42])
    ax_l = [ax1[0], ax1[1], ax1[2]]
    title_l = ['(a) pre stage', '(b) onset stage', '(c) recover stage']
    for axi, fi, ti, ti2 in zip(ax_l, [1,0,0], [time_con3, time_con1, time_con2], title_l):
        #for (fd_lai, sd_lai) in zip([fd_label1, fd_label2, fd_label3], [sd_label1, sd_label2, sd_label3]):
        sm_fd1, le_fd1, lcl_fd1, lcl_std_fd1, h_fd1, hp_fd1, e_fd1, tem_fd1, _ = event_var(fd_df, fd_label1,[sm_['sm'].values * 1000, le_, lcl_,lcl_std_reshape,
                                                        h_,hp_, e_['e_new'].values* (-1), tem_['t2m'].values,e_['e_new'].values* (-1)], flag=2,flag1=fi,time_func=ti, sm_ds=sm_per, dought_type=1)
        LA1_fd1, p_fd1 = calc_la1(sm_fd1, le_fd1, lcl_fd1, np.nanmean(lcl_std_fd1))
        pai_fd1, p_fd2 = cal_pai(h_fd1, hp_fd1, tem_fd1)
        cor_et_fd1, p_fd3 = calc_corr_e_tem(e_fd1, tem_fd1)

        sm_sd1, le_sd1, lcl_sd1, lcl_std_sd1, h_sd1, hp_sd1, e_sd1, tem_sd1, _ = event_var(sd_df, sd_label1,[sm_['sm'].values * 1000, le_, lcl_,lcl_std_reshape,
                                                        h_,hp_, e_['e_new'].values* (-1), tem_['t2m'].values,e_['e_new'].values* (-1)], flag=2,flag1=fi,time_func=ti, sm_ds=sm_per, dought_type=0)
        LA1_sd1, p_sd1 = calc_la1(sm_sd1, le_sd1, lcl_sd1, np.nanmean(lcl_std_sd1))
        pai_sd1, p_sd2 = cal_pai(h_sd1, hp_sd1, tem_sd1)
        cor_et_sd1, p_sd3 = calc_corr_e_tem(e_sd1, tem_sd1)

        #指数与土壤湿度相关，以每年来试试

        print(LA1_sd1, [p_fd1, p_fd2, p_fd3],[p_sd1, p_sd2, p_sd3])
        draw_var_importance([r'$I_{\text{SM_LCL}}$', r'$\pi$', r'$\rho(E, T)$' ], [LA1_fd1/100, pai_fd1, cor_et_fd1], [LA1_sd1/100, pai_sd1, cor_et_sd1], axi,
        ['lightpink', 'lightskyblue'],0.5, '陆气耦合指数',' ','干旱','flash drought','slow drought', model_=2, **{'p_l1':[p_fd1, p_fd2, p_fd3],'p_l2':[p_sd1, p_sd2, p_sd3],'name4':' '})
        axi.set_xticklabels(axi.get_xticklabels(), fontsize=12)#ha='right',
        axi.set_ylim(-0.3,0.9)
        axi.set_yticks(np.arange(-0.2,0.81,0.2))
        axi.set_yticklabels([-0.2, 0 ,0.2, 0.4,0.6, 0.8], fontsize=12)
        axi.tick_params(axis='both', labelsize=16, direction='in')
        axi.set_xlabel(' ', fontsize=16)
        axi.set_title(ti2, loc='left', fontsize=16)
        #axi.legend(loc='upper left',fontsize=14)

    han1 = [Patch(facecolor='lightpink', edgecolor='black'), Patch(facecolor='lightskyblue', edgecolor='black')]
    la1 = ['flash drought', 'slow drought']
    fig1.legend(han1, la1, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1), fontsize=14)
    plt.tight_layout(rect=[0.02,0.02,0.95,0.95])
    fig1.savefig(r'D:\yilw\FD\pic_fdessay\高能量型fsd_la0601.jpg', dpi=300)
    plt.show()


    # #做各阶段之间指数差
    # #for ni, fd_lai, sd_lai in zip(['一', '二', '三'], [fd_label1, fd_label2, fd_label3], [sd_label1, sd_label2, sd_label3]):
    # fig1, ax1 = plt.subplots(1, 2, figsize=(10, 5))  # , constrained_layout=True
    # #ax31[1, 1].axis('off'), ax31[1, 0].axis('off')
    # #ax31_3 = fig31.add_axes([0.27, 0.08, 0.45, 0.42])
    # ax_l = [ax1[0], ax1[1]]
    # title_l = ['(e) onset — pre', '(f) recover — onset']
    # for axi, fi, ti, ti2 in zip(ax_l, [[1,0],[0,0]], [[time_con3, time_con1], [time_con1,time_con2]], title_l):
    #     sm_fd1, le_fd1, lcl_fd1, lcl_std_fd1, h_fd1, hp_fd1, e_fd1, tem_fd1, _ = event_var(fd_df, fd_label1,[sm_['sm'].values * 1000, le_, lcl_,lcl_std_reshape,
    #                                                     h_,hp_, e_['e_new'].values* (-1), tem_['t2m'].values,e_['e_new'].values* (-1)], flag=2,flag1=fi[0],time_func=ti[0], sm_ds=sm_per, dought_type=1)
    #
    #     sm_fd2, le_fd2, lcl_fd2, lcl_std_fd2, h_fd2, hp_fd2, e_fd2, tem_fd2, _ = event_var(fd_df, fd_label1,[sm_['sm'].values * 1000,le_, lcl_, lcl_std_reshape,
    #                                                     h_, hp_,e_['e_new'].values * (-1),tem_['t2m'].values,e_['e_new'].values * (-1)],flag=2, flag1=fi[1],time_func=ti[1], sm_ds=sm_per, dought_type=1)
    #
    #     LA1_fd1, p_fd1 = boostrap_delta_laindex(sm_fd1, le_fd1, lcl_fd1, lcl_std_fd1,sm_fd2, le_fd2, lcl_fd2, lcl_std_fd2,0)
    #     pai_fd1, p_fd2 = boostrap_delta_laindex(h_fd1, hp_fd1, tem_fd1, tem_fd1,h_fd2, hp_fd2, tem_fd2, tem_fd2,1)
    #     cor_et_fd1, p_fd3 = boostrap_delta_laindex(e_fd1, tem_fd1,e_fd1, tem_fd1,e_fd2, tem_fd2,e_fd2, tem_fd2,2)
    #
    #     sm_sd1, le_sd1, lcl_sd1, lcl_std_sd1, h_sd1, hp_sd1, e_sd1, tem_sd1, _ = event_var(sd_df, sd_label1,[sm_['sm'].values * 1000, le_, lcl_,lcl_std_reshape,
    #                                                     h_,hp_, e_['e_new'].values* (-1), tem_['t2m'].values,e_['e_new'].values* (-1)], flag=2,flag1=fi[0],time_func=ti[0], sm_ds=sm_per, dought_type=0)
    #
    #     sm_sd2, le_sd2, lcl_sd2, lcl_std_sd2, h_sd2, hp_sd2, e_sd2, tem_sd2, _ = event_var(sd_df, sd_label1,[sm_['sm'].values * 1000, le_, lcl_,lcl_std_reshape,
    #                                                     h_,hp_, e_['e_new'].values* (-1), tem_['t2m'].values,e_['e_new'].values* (-1)], flag=2,flag1=fi[1],time_func=ti[1], sm_ds=sm_per, dought_type=0)
    #
    #     LA1_sd1, p_sd1 = boostrap_delta_laindex(sm_sd1, le_sd1, lcl_sd1, lcl_std_sd1, sm_sd2, le_sd2, lcl_sd2, lcl_std_sd2, 0)
    #     pai_sd1, p_sd2 = boostrap_delta_laindex(h_sd1, hp_sd1, tem_sd1, tem_sd1, h_sd2, hp_sd2, tem_sd2, tem_sd2, 1)
    #     cor_et_sd1, p_sd3 = boostrap_delta_laindex(e_sd1, tem_sd1, e_sd1, tem_sd1, e_sd2, tem_sd2, e_sd2, tem_sd2, 2)
    #
    #     print(LA1_sd1, [p_fd1, p_fd2, p_fd3],[p_sd1, p_sd2, p_sd3])
    #     draw_var_importance([r'$I_{\text{SM_LCL}}$', r'$\pi$', r'$\rho(E, T)$' ], [LA1_fd1/100, pai_fd1, cor_et_fd1], [LA1_sd1/100, pai_sd1, cor_et_sd1], axi,
    #     ['lightpink', 'lightskyblue'],0.5, '陆气耦合指数',' ','干旱','flash drought','slow drought', model_=2, **{'p_l1':[p_fd1, p_fd2, p_fd3],'p_l2':[p_sd1, p_sd2, p_sd3],'name4':' '})
    #     axi.set_xticklabels(axi.get_xticklabels(), fontsize=12)#ha='right',
    #     # axi.set_ylim(-1,1.5)
    #     # axi.set_yticks(np.arange(-0.8,1.41,0.4))
    #     # axi.set_yticklabels([-0.8, -0.4, 0 ,0.4, 0.8, 1.2], fontsize=12)
    #     axi.set_ylim(-0.2, 0.4)
    #     axi.set_yticks(np.arange(-0.2, 0.31, 0.1))
    #     axi.set_yticklabels([-0.2, -0.1, 0, 0.1, 0.2, 0.3], fontsize=12)
    #     axi.tick_params(axis='both', labelsize=16, direction='in')
    #     axi.set_xlabel(' ', fontsize=16)
    #     axi.set_title(ti2, loc='left', fontsize=16)
    #     #axi.legend(loc='upper left',fontsize=14)
    #
    # plt.tight_layout()
    # fig1.savefig(r'D:\yilw\FD\pic_fdessay\高能量型fsd_la_delta_0601.jpg', dpi=300)
    # plt.show()



    # #与气候态
    # for mni in range(9,10):
    #     fig2, ax2 = plt.subplots(1, 3, figsize=(15, 7.5))  # , constrained_layout=True
    #     ax_l = [ax2[0], ax2[1], ax2[2]]
    #     title_l = ['(a) 前期', '(b) 爆发', '(c) 恢复']
    #     for axi, ti, ti2 in zip(ax_l, [1, 2, 3], title_l):
    #         print(ti)
    #         grid_dic, pentad_dic, la_l = event_date_grids_bymn(fd_label1, fd_df, ti, mni, mni+1)
    #
    #         sm_event, sm_yr = gather_peryr_date_grid(sm_['sm'].values, la_l, pentad_dic, grid_dic)
    #         le_event, le_yr = gather_peryr_date_grid(le_, la_l, pentad_dic, grid_dic)
    #         lcl_event, lcl_yr = gather_peryr_date_grid(lcl_, la_l, pentad_dic, grid_dic)
    #         lcl_std_event, lcl_std_yr = gather_peryr_date_grid(lcl_std_reshape, la_l, pentad_dic, grid_dic)
    #         h_event, h_yr = gather_peryr_date_grid(h_, la_l, pentad_dic, grid_dic)
    #         hp_event, hp_yr = gather_peryr_date_grid(hp_, la_l, pentad_dic, grid_dic)
    #         e_event, e_yr = gather_peryr_date_grid(e_['e_new'].values* (-1), la_l, pentad_dic, grid_dic)
    #         tem_event, tem_yr = gather_peryr_date_grid(tem_['t2m'].values, la_l, pentad_dic, grid_dic)
    #
    #         LA1_event1, p_event1 = calc_la1(sm_event, le_event, lcl_event, np.nanmean(lcl_std_event))
    #         pai_event1, p_event2 = cal_pai(h_event, hp_event, tem_event)
    #         cor_et_event1, p_event3 = calc_corr_e_tem(e_event, tem_event)
    #
    #         LA1_yr1, p_yr1 = calc_la1(sm_yr, le_yr, lcl_yr, np.nanmean(lcl_std_yr))
    #         pai_yr1, p_yr2 = cal_pai(h_yr, hp_yr, tem_yr)
    #         cor_et_yr1, p_yr3 = calc_corr_e_tem(e_yr, tem_yr)
    #
    #         draw_var_importance([r'$I_{\text{SM_LCL}}$', r'$\pi$', r'$\rho(E, T)$'],
    #                             [LA1_event1 / 100, pai_event1, cor_et_event1], [LA1_yr1 / 100, pai_yr1, cor_et_yr1], axi,
    #                             ['tab:orange', 'tab:green'], 0.5, '陆气耦合指数', ' ', '干旱', '骤旱', '气候态',
    #                             model_=2, **{'p_l1': [p_event1, p_event2, p_event3], 'p_l2': [p_yr1, p_yr2, p_yr3], 'name4': ' '})
    #         axi.set_xticklabels(axi.get_xticklabels(), fontsize=12)  # ha='right',
    #         axi.set_ylim(-0.8, 1)
    #         axi.set_yticks(np.arange(-0.6, 0.81, 0.2))
    #         axi.set_yticklabels([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8], fontsize=12)
    #         axi.tick_params(axis='both', labelsize=12, direction='in')
    #         axi.set_title(ti2, loc='left', fontsize=12)
    #         axi.legend(loc='upper left')
    #
    #     plt.tight_layout()
    #     fig2.savefig(r'D:\yilw\FD\pic\L-A\一类fd与气候态差值_LA_浅层sm_%d月.jpg'%(mni), dpi=300)
    #     #plt.show()

    # # 以候为尺度计算fd和sd的爆发阶段各候指数并绘图，两种干旱各一张图
    # fd_onsetl = []
    # for li in fd_label1:
    #     rowi = fd_df[fd_df['label'] == li]
    #     onset_point = check_onset_point(sm_per, rowi, dought_type=1)
    #     fd_onsetl.append(onset_point)
    # fd_label1_1, fd_label1_2, fd_label1_3, fd_label1_4 = [fd_label1[idi] for idi, i in enumerate(fd_onsetl) if i == 0], [fd_label1[idi] for idi, i in enumerate(fd_onsetl) if i == 1],\
    #                                 [fd_label1[idi] for idi, i in enumerate(fd_onsetl) if i == 2], [fd_label1[idi] for idi, i in enumerate(fd_onsetl) if i >= 3]
    # fd_label1_2rever, fd_label1_3rever, fd_label1_4rever = ([li for li in fd_label1 if li not in fd_label1_1], [li for li in fd_label1 if (li not in fd_label1_1) and (li not in fd_label1_2)],
    #                                                                           [li for li in fd_label1 if (li not in fd_label1_1) and (li not in fd_label1_2) and (li not in fd_label1_3)])
    #
    # sd_onsetl = []
    # for li in sd_label1:
    #     rowi = sd_df[sd_df['label'] == li]
    #     onset_point = check_onset_point(sm_per, rowi, dought_type=0)
    #     sd_onsetl.append(onset_point)
    # sd_label1_1, sd_label1_2, sd_label1_3, sd_label1_4, sd_label1_5 = [sd_label1[idi] for idi, i in enumerate(sd_onsetl) if i == 2 or i == 3], [sd_label1[idi] for idi, i in enumerate(sd_onsetl) if i == 4 or i == 5], \
    #     [sd_label1[idi] for idi, i in enumerate(sd_onsetl) if i == 6 or i == 7], [sd_label1[idi] for idi, i in enumerate(sd_onsetl) if i == 8 or i == 9], [sd_label1[idi] for idi, i in enumerate(sd_onsetl) if i > 9]
    # sd_label1_2rever, sd_label1_3rever, sd_label1_4rever, sd_label1_5rever = ([li for li in sd_label1 if li not in sd_label1_1],[li for li in sd_label1 if (li not in sd_label1_1) and (li not in sd_label1_2)],
    #                                                                           [li for li in sd_label1 if (li not in sd_label1_1) and (li not in sd_label1_2) and (li not in sd_label1_3)], [li for li in sd_label1 if (li not in sd_label1_1) and (li not in sd_label1_2) and (li not in sd_label1_3) and (li not in sd_label1_4)])
    #
    # fig1, ax1 = plt.subplots(1, 2, figsize=(15, 7.5))  # , constrained_layout=True
    # # ax31[1, 1].axis('off'), ax31[1, 0].axis('off')
    # # ax31_3 = fig31.add_axes([0.27, 0.08, 0.45, 0.42])
    # ax_l = [ax1[0], ax1[1]]
    # title_l = ['(a) 骤旱', '(b) 缓旱']
    # LA1_fdl, p_fd1l, pai_fdl, p_fd2l, coret_fdl, p_fd3l = [], [], [], [], [], []
    # # for li in ([fd_label1, fd_label1_2rever, fd_label1_3rever, fd_label1_4rever]):
    # #     # for (fd_lai, sd_lai) in zip([fd_label1, fd_label2, fd_label3], [sd_label1, sd_label2, sd_label3]):
    # #
    # #     sm_fd1, le_fd1, lcl_fd1, lcl_std_fd1, h_fd1, hp_fd1, e_fd1, tem_fd1, _ = event_var(fd_df, li,[sm_['sm'].values * 1000,le_, lcl_, lcl_std_reshape,h_, hp_,
    # #                         e_['e_new'].values * (-1),tem_['t2m'].values,e_['e_new'].values * (-1)],flag=2, flag1=0,time_func=time_con1, sm_ds=sm_per,dought_type=1)
    # #     LA1_fd1, p_fd1 = calc_la1(sm_fd1, le_fd1, lcl_fd1, np.nanmean(lcl_std_fd1))
    # #     pai_fd1, p_fd2 = cal_pai(h_fd1, hp_fd1, tem_fd1)
    # #     cor_et_fd1, p_fd3 = calc_corr_e_tem(e_fd1, tem_fd1)
    # #     LA1_fdl.append(LA1_fd1), p_fd1l.append(p_fd1), pai_fdl.append(pai_fd1), p_fd2l.append(p_fd2), coret_fdl.append(cor_et_fd1), p_fd3l.append(p_fd3)
    # # print(LA1_fdl, p_fd1l, pai_fdl, p_fd2l, coret_fdl, p_fd3l)
    # #
    # # LA1_sdl, p_sd1l, pai_sdl, p_sd2l, coret_sdl, p_sd3l = [], [], [], [], [], []
    # # for li2 in ([sd_label1_1, sd_label1_2, sd_label1_3, sd_label1_4, sd_label1_5]):
    # #     sm_sd1, le_sd1, lcl_sd1, lcl_std_sd1, h_sd1, hp_sd1, e_sd1, tem_sd1, _ = event_var(sd_df, li2,[sm_['sm'].values * 1000,le_, lcl_, lcl_std_reshape,
    # #                 h_, hp_,e_['e_new'].values * (-1),tem_['t2m'].values,e_['e_new'].values * (-1)],flag=2, flag1=0,time_func=time_con1, sm_ds=sm_per,dought_type=0)
    # #     LA1_sd1, p_sd1 = calc_la1(sm_sd1, le_sd1, lcl_sd1, np.nanmean(lcl_std_sd1))
    # #     pai_sd1, p_sd2 = cal_pai(h_sd1, hp_sd1, tem_sd1)
    # #     cor_et_sd1, p_sd3 = calc_corr_e_tem(e_sd1, tem_sd1)
    # #     LA1_sdl.append(LA1_sd1), p_sd1l.append(p_sd1), pai_sdl.append(pai_sd1), p_sd2l.append(p_sd2), coret_sdl.append(cor_et_sd1), p_sd3l.append(p_sd3)
    #
    # print(sd_label1_4rever, sd_label1_5rever)
    # #取爆发阶段中每一候
    # for ind, (li, ti) in enumerate(zip([fd_label1, fd_label1_2rever, fd_label1_3rever, fd_label1_4rever], [time_con1_1,time_con1_1,time_con1_1,time_con1])):
    #     sm_fd1, le_fd1, lcl_fd1, lcl_std_fd1, h_fd1, hp_fd1, e_fd1, tem_fd1, _ = event_var(fd_df, li,[sm_['sm'].values * 1000,le_, lcl_, lcl_std_reshape,h_, hp_,
    #                         e_['e_new'].values * (-1),tem_['t2m'].values,e_['e_new'].values * (-1)],flag=1, flag2=1,time_func=ti, sm_ds=sm_per,dought_type=1, point_ind=ind)
    #     LA1_fd1, p_fd1 = calc_la1(sm_fd1, le_fd1, lcl_fd1, np.nanmean(lcl_std_fd1))
    #     pai_fd1, p_fd2 = cal_pai(h_fd1, hp_fd1, tem_fd1)
    #     cor_et_fd1, p_fd3 = calc_corr_e_tem(e_fd1, tem_fd1)
    #     LA1_fdl.append(LA1_fd1), p_fd1l.append(p_fd1), pai_fdl.append(pai_fd1), p_fd2l.append(p_fd2), coret_fdl.append(cor_et_fd1), p_fd3l.append(p_fd3)
    # print(LA1_fdl, p_fd1l, pai_fdl, p_fd2l, coret_fdl, p_fd3l)
    #
    # LA1_sdl, p_sd1l, pai_sdl, p_sd2l, coret_sdl, p_sd3l = [], [], [], [], [], []
    # for ind2, (li2, ti2) in enumerate(zip([sd_label1, sd_label1_2rever, sd_label1_3rever], [time_con1_1,time_con1_1,time_con1_1, time_con1_1,time_con1])):
    #     print(ind2)
    #     sm_sd1, le_sd1, lcl_sd1, lcl_std_sd1, h_sd1, hp_sd1, e_sd1, tem_sd1, _ = event_var(sd_df, li2,[sm_['sm'].values * 1000,le_, lcl_, lcl_std_reshape,
    #                 h_, hp_,e_['e_new'].values * (-1),tem_['t2m'].values,e_['e_new'].values * (-1)],flag=1, flag2=1,time_func=ti2, sm_ds=sm_per,dought_type=0, point_ind=ind2)
    #     LA1_sd1, p_sd1 = calc_la1(sm_sd1, le_sd1, lcl_sd1, np.nanmean(lcl_std_sd1))
    #     pai_sd1, p_sd2 = cal_pai(h_sd1, hp_sd1, tem_sd1)
    #     cor_et_sd1, p_sd3 = calc_corr_e_tem(e_sd1, tem_sd1)
    #     LA1_sdl.append(LA1_sd1), p_sd1l.append(p_sd1), pai_sdl.append(pai_sd1), p_sd2l.append(p_sd2), coret_sdl.append(cor_et_sd1), p_sd3l.append(p_sd3)
    # # LA1_sdl.append(np.nan), p_sd1l.append(1), pai_sdl.append(np.nan), p_sd2l.append(1), coret_sdl.append(np.nan), p_sd3l.append(1)
    # # LA1_sdl.append(np.nan), p_sd1l.append(1), pai_sdl.append(np.nan), p_sd2l.append(1), coret_sdl.append(np.nan), p_sd3l.append(1)
    #
    #
    # draw_var_importance_upgrade(['1候', '2候', '3候', '4候及以上'], [[LA1_fdi/100 for LA1_fdi in LA1_fdl], pai_fdl, coret_fdl],ax1[0],
    #                     ['#1f77b4', '#ff7f0e', '#2ca02c'], 0.75, '爆发阶段时长/候', ' ', '陆气耦合指数', [r'$I_{\text{SM_LCL}}$', r'$\pi$', r'$\rho(E, T)$'], 2,
    #                     **{'p_l': [p_fd1l, p_fd2l, p_fd3l], 'name4': ' '})
    # ax1[0].set_xticklabels(ax1[0].get_xticklabels(), fontsize=12)  # ha='right',
    # ax1[0].set_ylim(-2.2, 1.1)
    # ax1[0].set_yticks(np.arange(-2, 1.1, 0.5))
    # ax1[0].set_yticklabels([-2, -1.5, -1, -0.5, 0, 0.5, 1], fontsize=12)
    # # ax1[0].set_ylim(-0.3, 1)
    # # ax1[0].set_yticks(np.arange(-0.2, 0.81, 0.2))
    # # ax1[0].set_yticklabels([-0.2, 0, 0.2, 0.4, 0.6, 0.8], fontsize=12)
    # ax1[0].tick_params(axis='both', labelsize=16, direction='in')
    # ax1[0].set_xlabel('爆发阶段时长/候', fontsize=16)
    # ax1[0].set_ylabel('陆气耦合指数', fontsize=16)
    # ax1[0].set_title(title_l[0], loc='left', fontsize=16)
    # ax1[0].legend(loc='upper left', fontsize=14)
    # draw_var_importance_upgrade(['3-4候', '5-6候', '7-8候'],
    #                             [[LA1_sdi / 100 for LA1_sdi in LA1_sdl], pai_sdl, coret_sdl], ax1[1],
    #                             ['#1f77b4', '#ff7f0e', '#2ca02c'], 0.6, '爆发阶段时长/候', ' ', '陆气耦合指数',
    #                             [r'$I_{\text{SM_LCL}}$', r'$\pi$', r'$\rho(E, T)$'], 2,
    #                             **{'p_l': [p_sd1l, p_sd2l, p_sd3l], 'name4': ' '})#,'9-10候', '11候及以上'
    # ax1[1].set_xticklabels(ax1[1].get_xticklabels(), fontsize=12)  # ha='right',
    # ax1[1].set_ylim(-2.2, 1.1)
    # ax1[1].set_yticks(np.arange(-2, 1.1, 0.5))
    # ax1[1].set_yticklabels([-2, -1.5, -1, -0.5, 0, 0.5, 1], fontsize=12)
    # # ax1[1].set_ylim(-0.3, 1)
    # # ax1[1].set_yticks(np.arange(-0.2, 0.81, 0.2))
    # # ax1[1].set_yticklabels([-0.2, 0, 0.2, 0.4, 0.6, 0.8], fontsize=12)
    # ax1[1].tick_params(axis='both', labelsize=16, direction='in')
    # ax1[1].set_xlabel('爆发阶段时长/候', fontsize=16)
    # ax1[1].set_ylabel('陆气耦合指数', fontsize=16)
    # ax1[1].set_title(title_l[1], loc='left', fontsize=16)
    # ax1[1].legend(loc='upper left', fontsize=14)
    # handle = [Patch(facecolor='#1f77b4', edgecolor='black'), Patch(facecolor='#ff7f0e', edgecolor='black'), Patch(facecolor='#2ca02c', edgecolor='black')]
    # fig_la1 = [r'$I_{\text{SM_LCL}}$', r'$\pi$', r'$\rho(E, T)$']
    # ax1[1].legend(handle, fig_la1, loc='right', ncol=1, bbox_to_anchor=(0.97, 0.93), fontsize=12)
    # ax1[0].legend(handle, fig_la1, loc='right', ncol=1, bbox_to_anchor=(0.97, 0.93), fontsize=12)
    #
    # plt.tight_layout()
    # fig1.savefig(r'D:\yilw\FD\pic\L-A\0311两类面积\缺水型fsd_onsetperpentad_la_改onset节点0405_1.jpg', dpi=300)
    # plt.show()

