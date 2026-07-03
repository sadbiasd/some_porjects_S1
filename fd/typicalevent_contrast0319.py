# -*-conding: utf-8 -*-
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from func_of_variable_relation import check_onset_point, event_var, time_con1_1, time_con1, time_con2, time_con3


def draw_event_varevolution(df, la, var, ax, colori, titlei, threshold=0, **kwargs):
    sm_, drought_num = kwargs['sm_ds'], kwargs['dought_type']
    rowi = df[df['label'] == la]
    start_, length_ = rowi['start_'].values[0], rowi['length'].values[0]
    onset_pont = check_onset_point(sm_, rowi, dought_type=drought_num)

    ax.plot(np.arange(0, length_+3, 1), var, color=colori, alpha=0.85)
    ax.set_xticks([0,3, onset_pont+3, length_+2])
    ax.set_xticklabels(["T-3", "T", "T+%d"%(onset_pont), "T+%d"%(length_-1)], fontsize=16)
    if threshold == 1:
        ax.set_ylim([0,70])
        ax.set_yticks(np.arange(0, 71, 10))
        ax.set_yticklabels([0,10,20,30,40,50,60,70], fontsize=18)
        ax.axhline(y=20, color='red')
        ax.axhline(y=40, color='orange')
    elif threshold == 0:
        ax.set_ylim([0, 100])
        ax.set_yticks(np.arange(0, 101, 10))
        ax.set_yticklabels([0, 10, 20, 30, 40, 50, 60,70,80,90,100], fontsize=18)

    ax.axvline(x=0, color='black', linewidth=0.5, linestyle='--')
    ax.axvline(x=3, color='black', linewidth=0.5, linestyle='--')
    ax.axvline(x=onset_pont+3, color='black', linewidth=0.5, linestyle='--')
    ax.axvline(x=length_+2, color='black', linewidth=0.5, linestyle='--')
    ax.annotate('', xy=(3, 5), xytext=(0, 5), arrowprops=dict(facecolor='black', arrowstyle='<|-|>'))
    ax.text(1.5, 5.5, '事件前', ha='center', fontsize=16)
    ax.annotate('', xy=(onset_pont+3, 5), xytext=(3, 5), arrowprops=dict(facecolor='black', arrowstyle='<|-|>'))
    ax.text(onset_pont/2+3, 5.5, '爆发阶段', ha='center', fontsize=16)
    ax.annotate('', xy=(length_+2, 5), xytext=(onset_pont+3, 5), arrowprops=dict(facecolor='black', arrowstyle='<|-|>'))
    ax.text((onset_pont+length_)/2+2.5, 5.5, '恢复阶段', ha='center', fontsize=16)

    #ax.set_xlabel('时间/（月 日）', fontsize=12)
    ax.set_ylabel('相对百分位数/%', fontsize=20)
    ax.tick_params(axis='both', direction='in', labelsize=20)
    ax.set_title(titlei, fontsize=20, loc='left')

    return ax

if __name__ == '__main__':
    plt.rcParams['font.sans-serif'] = ['SimSun']
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    plt.rcParams['font.serif'] = ['Times New Roman']


    fd_event = pd.read_csv(r'D:\yilw\FD\fd_3d改仅用长江上游shp内的格点_0115_补充时间.csv',index_col=0)
    sd_event = pd.read_csv(r'D:\yilw\FD\sd_3d改仅用长江上游shp内的格点_0115_补充时间.csv',index_col=0)

    sm_per = xr.open_dataset(r'D:\yilw\FD\data_\1979_per_alltime.nc')
    w10_per = xr.open_dataset(r'D:\yilw\FD\data_\wind10_speed_per_3285.nc')
    pev_per = xr.open_dataset(r'D:\yilw\FD\data_\pev_new_per_3285.nc')
    e_per = xr.open_dataset(r'D:\yilw\FD\data_\minus_e_new_per_3285.nc')
    ssr_per = xr.open_dataset(r'D:\yilw\FD\data_\ssr_per_3285.nc')
    q_per = xr.open_dataset(r'D:\yilw\FD\data_\q_per_3285.nc')
    pre_per = xr.open_dataset(r'D:\yilw\FD\data_\tp_per_3285_0107.nc')
    tem_per = xr.open_dataset(r'D:\yilw\FD\data_\t2m_per_3285.nc')
    wp_per = xr.open_dataset(r'D:\yilw\FD\data_\wp_per_3285.nc')
    L_per = [sm_per['sm'].values, pre_per['tp'].values, tem_per['t2m'].values, w10_per['wind10_speed'].values, pev_per['pev_new'].values, e_per['e_new'].values, ssr_per['ssr'].values, q_per['q'].values,wp_per['wp'].values]

    fd_typicalabel, sd_typicalabel = 23275,12336
    sm_prefdl, pre_prefdl, tem_prefdl, w10_prefdl,_, e_prefdl, ssr_prefdl,_,_ = event_var(fd_event, [fd_typicalabel], L_per,flag=1, flag1=1, time_func=time_con3, sm_ds=sm_per['sm'].values, dought_type=1)
    sm_onsetfdl, pre_onsetfdl, tem_onsetfdl, w10_onsetfdl, _, e_onsetfdl, ssr_onsetfdl, _, _ = event_var(fd_event, [fd_typicalabel], L_per, flag=1, flag1=0, time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=1)
    sm_recoverfdl, pre_recoverfdl, tem_recoverfdl, w10_recoverfdl, _, e_recoverfdl, ssr_recoverfdl, _, _ = event_var(fd_event, [fd_typicalabel],
                                                                                             L_per, flag=1, flag1=0, time_func=time_con2, sm_ds=sm_per['sm'].values, dought_type=1)
    sm_fdl = sm_prefdl + sm_onsetfdl + sm_recoverfdl
    pre_fdl = pre_prefdl + pre_onsetfdl + pre_recoverfdl
    tem_fdl = tem_prefdl + tem_onsetfdl + tem_recoverfdl
    wsp_fdl = w10_prefdl + w10_onsetfdl + w10_recoverfdl
    e_fdl = e_prefdl + e_onsetfdl + e_recoverfdl
    ssr_fdl = ssr_prefdl + ssr_onsetfdl+ ssr_recoverfdl

    sm_presdl, pre_presdl, tem_presdl, w10_presdl, _, e_presdl, ssr_presdl, _, _ = event_var(sd_event, [sd_typicalabel],L_per, flag=1, flag1=1,
                                                                                             time_func=time_con3, sm_ds=sm_per['sm'].values, dought_type=0)
    sm_onsetsdl, pre_onsetsdl, tem_onsetsdl, w10_onsetsdl, _, e_onsetsdl, ssr_onsetsdl, _, _ = event_var(sd_event,[sd_typicalabel], L_per, flag=1,
                                                                                            flag1=0, time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=0)
    sm_recoversdl, pre_recoversdl, tem_recoversdl, w10_recoversdl, _, e_recoversdl, ssr_recoversdl, _, _ = event_var(sd_event, [sd_typicalabel],L_per, flag=1,
                                                                                            flag1=0, time_func=time_con2, sm_ds=sm_per['sm'].values, dought_type=0)
    sm_sdl = sm_presdl + sm_onsetsdl + sm_recoversdl
    pre_sdl = pre_presdl + pre_onsetsdl + pre_recoversdl
    tem_sdl = tem_presdl + tem_onsetsdl + tem_recoversdl
    wsp_sdl = w10_presdl + w10_onsetsdl + w10_recoversdl
    e_sdl = e_presdl + e_onsetsdl + e_recoversdl
    ssr_sdl = ssr_presdl + ssr_onsetsdl + ssr_recoversdl

    fig1, ax1 = plt.subplots(2,2, figsize=(24, 16))
    for i in range(4):
        ci, ri = i % 2, i // 2
        if ri == 0 and ci == 0:
            draw_event_varevolution(fd_event, fd_typicalabel, sm_fdl, ax1[ri,ci], 'k', '(a)骤旱—土壤湿度',threshold=1, sm_ds=sm_per['sm'].values, dought_type=1)
        elif ri == 0 and ci == 1:
            draw_event_varevolution(sd_event, sd_typicalabel, sm_sdl, ax1[ri, ci], 'k', '(b)缓旱—土壤湿度',threshold=1, sm_ds=sm_per['sm'].values, dought_type=0)
        elif ri == 1 and ci == 0:
            draw_event_varevolution(fd_event, fd_typicalabel, pre_fdl, ax1[ri, ci], '#1f77b4', '(c)骤旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=1)
            draw_event_varevolution(fd_event, fd_typicalabel, tem_fdl, ax1[ri, ci], '#ff7f0e', '(c)骤旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=1)
            draw_event_varevolution(fd_event, fd_typicalabel, wsp_fdl, ax1[ri, ci], '#2ca02c', '(c)骤旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=1)
            draw_event_varevolution(fd_event, fd_typicalabel, e_fdl, ax1[ri, ci], '#d62728', '(c)骤旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=1)
            draw_event_varevolution(fd_event, fd_typicalabel, ssr_fdl, ax1[ri, ci], '#9467bd', '(c)骤旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=1)
        elif ri == 1 and ci == 1:
            draw_event_varevolution(sd_event, sd_typicalabel, pre_sdl, ax1[ri, ci], '#1f77b4', '(d)缓旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=0)
            draw_event_varevolution(sd_event, sd_typicalabel, tem_sdl, ax1[ri, ci], '#ff7f0e', '(d)缓旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=0)
            draw_event_varevolution(sd_event, sd_typicalabel, wsp_sdl, ax1[ri, ci], '#2ca02c', '(d)缓旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=0)
            draw_event_varevolution(sd_event, sd_typicalabel, e_sdl, ax1[ri, ci], '#d62728', '(d)缓旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=0)
            draw_event_varevolution(sd_event, sd_typicalabel, ssr_sdl, ax1[ri, ci], '#9467bd', '(d)缓旱—水文气象要素',threshold=0,
                                    sm_ds=sm_per['sm'].values, dought_type=0)

    han1 = [Patch(facecolor='#1f77b4', edgecolor='black'), Patch(facecolor='#ff7f0e', edgecolor='black'),
            Patch(facecolor='#2ca02c', edgecolor='black'), Patch(facecolor='#d62728', edgecolor='black'),
            Patch(facecolor='#9467bd', edgecolor='black')]
    la1 = ['降水', '温度', '风速', '蒸发', '太阳辐射']
    ax1[1,0].legend(han1, la1, loc='upper center', ncol=3, bbox_to_anchor=(0.82, 0.98), fontsize=12)
    ax1[1,1].legend(han1, la1, loc='upper center', ncol=3, bbox_to_anchor=(0.82, 0.98), fontsize=12)

    plt.tight_layout()
    fig1.savefig(r'D:\yilw\FD\pic\典型事件\缺水型\sm_var_evo_23275&12336.jpg', dpi=300)
    plt.show()

