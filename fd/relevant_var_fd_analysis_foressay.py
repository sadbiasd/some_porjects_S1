# -*- coding:utf-8 -*-
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
import pingouin as pg
import numpy as np
from scipy.stats import pearsonr, linregress, spearmanr, kendalltau
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import shap
import statsmodels.api as sm
import json
import toad
from matplotlib.patches import Patch
import matplotlib
matplotlib.use('TkAgg')
from func_of_variable_relation import distinguish_event_con1, event_var, cal_var_evolution, draw_var_evo_boxplot, select_k_cluster_, cal_grid_event_freq, time_con1, time_con2, time_con3, deter_has_recoverstage,deter_onset_length_over_one
from func_to_process_droughtcharacter0816 import draw_var_importance, rf_params_, permuta_feature, calc_accumalative_, cal_character

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']



def cal_val_anomalies(ds_, key_):
    da_ = np.array(ds_[key_].values).reshape(-1,45)
    da_ano = da_ - np.mean(da_, axis=1).reshape(-1,1)
    da_ano_reshape = da_ano.reshape(81,121,3285)
    return da_ano_reshape




#files
fd_event = pd.read_csv(r'D:\yilw\FD\fd_3d改仅用长江上游shp内的格点_0115_补充时间.csv',index_col=0)
sd_event = pd.read_csv(r'D:\yilw\FD\sd_3d改仅用长江上游shp内的格点_0115_补充时间.csv',index_col=0)

sm_ = xr.open_dataset(r'D:\yilw\FD\data_\sm_3285.nc')#画evolve得用percent   sm_3285  1979_per_alltime  sm_scaler_3285
w10_ = xr.open_dataset(r'D:\yilw\FD\data_\wind10_speed_3285.nc')
pev_ = xr.open_dataset(r'D:\yilw\FD\data_\pev_new_3285.nc')
e_ = xr.open_dataset(r'D:\yilw\FD\data_\e_new_3285.nc')
ssr_ = xr.open_dataset(r'D:\yilw\FD\data_\ssr_3285.nc')
q_ = xr.open_dataset(r'D:\yilw\FD\data_\q_3285.nc')
lats, lons = sm_.coords['lat'].values, sm_.coords['lon'].values
pre_ = xr.open_dataset(r'D:\yilw\FD\data_\tp_3285_0107.nc')
tem_ = xr.open_dataset(r'D:\yilw\FD\data_\t2m_3285.nc')
wp_ = xr.open_dataset(r'D:\yilw\FD\data_\wp_3285.nc')



sm_ano, w10_ano, pev_ano, e_ano, ssr_ano, q_ano, pre_ano, tem_ano, wp_ano = cal_val_anomalies(sm_, 'sm'), cal_val_anomalies(w10_, 'wind10_speed'), cal_val_anomalies(pev_, 'pev_new'), cal_val_anomalies(e_, 'e_new'),\
                                                                            cal_val_anomalies(ssr_, 'ssr'), cal_val_anomalies(q_, 'q'), cal_val_anomalies(pre_, 'tp'), cal_val_anomalies(tem_, 't2m'), cal_val_anomalies(wp_, 'wp')
L_ano = [sm_ano*1000, pre_ano*1000, tem_ano, w10_ano, pev_ano*(-1)*1000, e_ano*(-1)*1000, ssr_ano/86400, q_ano, wp_ano]

#L_ = [sm_,pre_,tem_,w10_,pev_,e_,ssr_,q_, wp_]
L_ = [sm_['sm'].values*(1000),pre_['tp'].values*1000,tem_['t2m'].values,w10_['wind10_speed'].values,pev_['pev_new'].values*(-1)*1000,e_['e_new'].values*(-1)*1000,ssr_['ssr'].values/(86400),q_['q'].values, wp_['wp'].values]
L_1 = [sm_, pre_, tem_, w10_, pev_, e_, ssr_, q_, wp_]


sm_per = xr.open_dataset(r'D:\yilw\FD\data_\1979_per_alltime.nc')#画evolve得用percent   sm_3285  1979_per_alltime  sm_scaler_3285
w10_per = xr.open_dataset(r'D:\yilw\FD\data_\wind10_speed_per_3285.nc')
pev_per = xr.open_dataset(r'D:\yilw\FD\data_\pev_new_per_3285.nc')
e_per = xr.open_dataset(r'D:\yilw\FD\data_\minus_e_new_per_3285.nc')
ssr_per = xr.open_dataset(r'D:\yilw\FD\data_\ssr_per_3285.nc')
q_per = xr.open_dataset(r'D:\yilw\FD\data_\q_per_3285.nc')
pre_per = xr.open_dataset(r'D:\yilw\FD\data_\tp_per_3285_0107.nc')
tem_per = xr.open_dataset(r'D:\yilw\FD\data_\t2m_per_3285.nc')
wp_per = xr.open_dataset(r'D:\yilw\FD\data_\wp_per_3285.nc')
L_per = [sm_per['sm'].values,pre_per['tp'].values,tem_per['t2m'].values,w10_per['wind10_speed'].values,pev_per['pev_new'].values,e_per['e_new'].values,ssr_per['ssr'].values,q_per['q'].values, wp_per['wp'].values]
L_per1 = [sm_per,pre_per,tem_per,w10_per,pev_per,e_per,ssr_per,q_per, wp_per]



# delta_e = np.array(e_['e_new'].values*(-1)*1000) - np.array(pev_['pev_new'].values*(-1)*1000)
# L_ano1 = [sm_ano*1000, pre_ano*1000, tem_ano, w10_ano, delta_e,e_['e_new'].values*(-1)*1000, ssr_ano/86400, q_ano, wp_ano]
#L_ = [sm_['sm'].values,pre_['tp'].values*1000,tem_['t2m'].values,w10_['wind10_speed'].values,pev_['pev_new'].values*(-1)*1000,e_['e_new'].values*(-1)*1000,ssr_['ssr'].values/(86400),q_['q'].values, wp_['wp'].values]


ytz_ = gpd.read_file(r'D:\yilw\FD\data_\Ytz_upper\Ytz_up.shp')
ytz_ = ytz_.to_crs(epsg=4326)
mideast_ = gpd.read_file(r'D:\yilw\FD\data_\Ytz_upper\mideast.shp')
df_, df_sd = pd.DataFrame(), pd.DataFrame()

#for ri in [0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,1]:
la_f, la_s = np.unique(fd_event['label'].values), np.unique(sd_event['label'].values)
la_f1, la_s1 = distinguish_event_con1(la_f, fd_event, mideast_,0), distinguish_event_con1(la_s, sd_event, mideast_,0)

sm_fdl, pre_fdl, tem_fdl, w10_fdl, pev_fdl, e_fdl, ssr_fdl, q_fdl, wp_fdl = event_var(fd_event, la_f1, L_, flag=2,time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=1)
sm_sdl, pre_sdl, tem_sdl, w10_sdl, pev_sdl, e_sdl, ssr_sdl, q_sdl, wp_sdl = event_var(sd_event, la_s1, L_, flag=2, time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=0)
sd_var_df = pd.DataFrame({'sm':sm_sdl, 'pre':pre_sdl, 'tem':tem_sdl, 'w10':w10_sdl,'e':e_sdl, 'ssr':ssr_sdl,'q':q_sdl, 'wp':wp_sdl})#'pev':pev_sdl,  'q':q_sdl, 'wp':wp_sdl, 'tem':tem_sdl, 'w10':w10_sdl, 'e':e_sdl,
fd_var_df = pd.DataFrame({'sm':sm_fdl, 'pre':pre_fdl,'tem':tem_fdl,'w10':w10_fdl,'e':e_fdl,'ssr':ssr_fdl,'q':q_fdl,'wp':wp_fdl})#'pev':pev_fdl,  'q':q_fdl, 'wp':wp_fdl  'pre':pre_fdl,'tem':tem_fdl, 'w10':w10_fdl, 'e':e_fdl,
col_indies = list(range(1,4)) + list(range(5,9))
sd_var_arr_, fd_var_arr_ = np.column_stack([np.array(e_sdl),np.array(pre_sdl)]), \
                           np.column_stack([np.array(e_fdl),np.array(pre_fdl)])  #np.array(w10_sdl),np.array(e_sdl), np.array(ssr_sdl), np.array(q_sdl), np.array(wp_sdl)  , np.array(w10_fdl),np.array(e_fdl), np.array(ssr_fdl), np.array(q_fdl)np.array(wp_fdl)

# sd_var_arr1, fd_var_arr1 = np.column_stack([np.array(tem_sdl), np.array(e_sdl), np.array(ssr_sdl), np.array(q_sdl)]), \
#                            np.column_stack([np.array(pre_fdl), np.array(tem_fdl),np.array(w10_fdl), np.array(e_fdl), np.array(ssr_fdl), np.array(q_fdl), np.array(wp_fdl)])

def calc_diff(L):
    l1 = []
    for l in L:
        diff_arr = np.diff(np.array(l))
        diff_mean_ = np.mean(diff_arr)
        l1.append(diff_mean_)
    return l1

# sm_fdl1, pre_fdl1, tem_fdl1, w10_fdl1, e_fdl1, ssr_fdl1, q_fdl1, wp_fdl1 = calc_diff(sm_fdl), calc_diff(pre_fdl), calc_diff(tem_fdl), calc_diff(w10_fdl), \
#                                                                            calc_diff(e_fdl),calc_diff(ssr_fdl),calc_diff(q_fdl),calc_diff(wp_fdl)
# sm_sdl1, pre_sdl1, tem_sdl1, w10_sdl1, e_sdl1, ssr_sdl1, q_sdl1, wp_sdl1 = calc_diff(sm_sdl), calc_diff(pre_sdl), calc_diff(tem_sdl), calc_diff(w10_sdl), \
#                                                                            calc_diff(e_sdl),calc_diff(ssr_sdl),calc_diff(q_sdl),calc_diff(wp_sdl)
# sd_var_arr_, fd_var_arr_ = np.column_stack([np.array(pre_sdl1), np.array(tem_sdl1), np.array(w10_sdl1),np.array(e_sdl1), np.array(ssr_sdl1), np.array(q_sdl1), np.array(wp_sdl1)]), \
#                             np.column_stack([np.array(pre_fdl1), np.array(tem_fdl1), np.array(w10_fdl1),np.array(e_fdl1), np.array(ssr_fdl1), np.array(q_fdl1), np.array(wp_fdl1)])
#聚类
#select_k_cluster_(sd_var_arr_,'457_sd_k值_仅蒸发和降水原值.jpg'), select_k_cluster_(fd_var_arr_, '790_fd_k值_仅蒸发和降水原值.jpg')
s_ = StandardScaler()
fd_var_arr_scaled, sd_var_arr_scaled = s_.fit_transform(fd_var_arr_), s_.fit_transform(sd_var_arr_)
kmeans_fd_ = KMeans(n_clusters=3, random_state=42)
fd_label2_ = kmeans_fd_.fit_predict(fd_var_arr_scaled)
kmeans_sd_ = KMeans(n_clusters=3, random_state=42)
sd_label2_ = kmeans_sd_.fit_predict(sd_var_arr_scaled)
# #有Kmeans结果导向label
# la_s2_0, la_f2_0 = [la_s1[i] for i in range(len(sd_label2_)) if sd_label2_[i] == 0], [la_f1[i] for i in range(len(fd_label2_)) if fd_label2_[i] == 0]
# la_s2_1, la_f2_1 = [la_s1[i] for i in range(len(sd_label2_)) if sd_label2_[i] == 1], [la_f1[i] for i in range(len(fd_label2_)) if fd_label2_[i] == 1]
# la_s2_2, la_f2_2 = [la_s1[i] for i in range(len(sd_label2_)) if sd_label2_[i] == 2], [la_f1[i] for i in range(len(fd_label2_)) if fd_label2_[i] == 2]
# result_ = {'fd_type1':[int(i) for i in la_f2_0],'fd_type2':[int(i) for i in la_f2_1],'sd_type1':[int(i) for i in la_s2_0],'sd_type2':[int(i) for i in la_s2_1]}
# with open(r'E:\FD\pic\水文气象要素pic\result_pre_et_kmeans.json','w') as f:
#     json.dump(result_,f)

#由阈值分类导向label
with open(r'D:\yilw\FD\pic\水文气象要素pic\result_ET_perpentad_0115.json','r') as f:
    data_ = json.load(f)
la_s2_0, la_f2_0 = data_['sd_type1'],data_['fd_type1']
la_s2_1, la_f2_1 = data_['sd_type2'],data_['fd_type2']

t_fd_2_0, i_fd_2_0, a_fd_2_0, imax_fd_2_0 = cal_character(la_f2_0, fd_event)
t_fd_2_1, i_fd_2_1, a_fd_2_1, imax_fd_2_1 = cal_character(la_f2_1, fd_event)
#t_fd_2_2, i_fd_2_2, a_fd_2_2, imax_fd_2_2 = cal_character(la_f2_2, fd_event)
t_sd_2_0, i_sd_2_0, a_sd_2_0, imax_sd_2_0 = cal_character(la_s2_0, sd_event)
t_sd_2_1, i_sd_2_1, a_sd_2_1, imax_sd_2_1 = cal_character(la_s2_1, sd_event)
#t_sd_2_2, i_sd_2_2, a_sd_2_2, imax_sd_2_2 = cal_character(la_s2_2, sd_event)

def form_diff_arr(L1, diff_mean):
    def calc_event_diff(L, diff_mean=0):
        l1 = []
        if any(isinstance(item,list) for item in L):
            for l in L:
                if len(l) > 1:
                    if diff_mean == 1:
                        diff_mean_l = np.mean(np.diff(np.array(l)))
                        l1.append(diff_mean_l)
                    elif diff_mean == 0:
                        diff_l = np.diff(np.array(l))
                        # if any(diff_l > 50):
                        #     print(diff_l)
                        for diff_li in diff_l:
                            l1.append(diff_li)
            return l1
        else:
            if diff_mean == 1:
                diff_mean_l = np.mean(np.diff(np.array(L)))
                return diff_mean_l
            elif diff_mean == 0:
                diff_l = np.diff(np.array(L))
                return diff_l
    for i in range(len(L1)):
        l1 = calc_event_diff(L1[i], diff_mean=diff_mean)
        if i == 0:
            arr_ = np.array(l1)
        elif i > 0:
            arr_ = np.column_stack((arr_, np.array(l1)))
    return arr_


sm_early_fdl2_0_1, pre_early_fdl2_0_1, tem_early_fdl2_0_1, w10_early_fdl2_0_1, pev_early_fdl2_0_1, e_early_fdl2_0_1, ssr_early_fdl2_0_1, q_early_fdl2_0_1, wp_early_fdl2_0_1 = event_var(fd_event, la_f2_0, L_per, flag=2,flag1=1,time_func=time_con3, sm_ds=sm_per['sm'].values, dought_type=1)
sm_early_sdl2_0_1, pre_early_sdl2_0_1, tem_early_sdl2_0_1, w10_early_sdl2_0_1, pev_early_sdl2_0_1, e_early_sdl2_0_1, ssr_early_sdl2_0_1, q_early_sdl2_0_1, wp_early_sdl2_0_1 = event_var(sd_event, la_s2_0, L_per, flag=2,flag1=1, time_func=time_con3, sm_ds=sm_per['sm'].values, dought_type=0)
sd_early_var_arr2_0_1, fd_early_var_arr2_0_1 = np.column_stack([np.array(pre_early_sdl2_0_1), np.array(tem_early_sdl2_0_1), np.array(w10_early_sdl2_0_1),np.array(pev_early_sdl2_0_1),np.array(e_early_sdl2_0_1), np.array(ssr_early_sdl2_0_1), np.array(q_early_sdl2_0_1), np.array(wp_early_sdl2_0_1)]), \
                           np.column_stack([np.array(pre_early_fdl2_0_1), np.array(tem_early_fdl2_0_1), np.array(w10_early_fdl2_0_1),np.array(pev_early_fdl2_0_1),np.array(e_early_fdl2_0_1), np.array(ssr_early_fdl2_0_1), np.array(q_early_fdl2_0_1), np.array(wp_early_fdl2_0_1)])

sm_early_fdl2_1_1, pre_early_fdl2_1_1, tem_early_fdl2_1_1, w10_early_fdl2_1_1, pev_early_fdl2_1_1, e_early_fdl2_1_1, ssr_early_fdl2_1_1, q_early_fdl2_1_1, wp_early_fdl2_1_1 = event_var(fd_event, la_f2_1, L_per, flag=2,flag1=1,time_func=time_con3, sm_ds=sm_per['sm'].values, dought_type=1)
sm_early_sdl2_1_1, pre_early_sdl2_1_1, tem_early_sdl2_1_1, w10_early_sdl2_1_1, pev_early_sdl2_1_1, e_early_sdl2_1_1, ssr_early_sdl2_1_1, q_early_sdl2_1_1, wp_early_sdl2_1_1 = event_var(sd_event, la_s2_1, L_per, flag=2,flag1=1, time_func=time_con3, sm_ds=sm_per['sm'].values, dought_type=0)
sd_early_var_arr2_1_1, fd_early_var_arr2_1_1 = np.column_stack([np.array(pre_early_sdl2_1_1), np.array(tem_early_sdl2_1_1), np.array(w10_early_sdl2_1_1),np.array(pev_early_sdl2_1_1),np.array(e_early_sdl2_1_1), np.array(ssr_early_sdl2_1_1), np.array(q_early_sdl2_1_1), np.array(wp_early_sdl2_1_1)]), \
                           np.column_stack([np.array(pre_early_fdl2_1_1), np.array(tem_early_fdl2_1_1), np.array(w10_early_fdl2_1_1),np.array(pev_early_fdl2_1_1),np.array(e_early_fdl2_1_1), np.array(ssr_early_fdl2_1_1), np.array(q_early_fdl2_1_1), np.array(wp_early_fdl2_1_1)])

# sm_early_fdl2_1_2, pre_early_fdl2_1_2, tem_early_fdl2_1_2, w10_early_fdl2_1_2, pev_early_fdl2_1_2, e_early_fdl2_1_2, ssr_early_fdl2_1_2, q_early_fdl2_1_2, wp_early_fdl2_1_2 = event_var(fd_event, la_f2_2, L_ano, flag=2,flag1=1,time_func=time_con3)
# sm_early_sdl2_1_2, pre_early_sdl2_1_2, tem_early_sdl2_1_2, w10_early_sdl2_1_2, pev_early_sdl2_1_2, e_early_sdl2_1_2, ssr_early_sdl2_1_2, q_early_sdl2_1_2, wp_early_sdl2_1_2 = event_var(sd_event, la_s2_2, L_ano, flag=2,flag1=1, time_func=time_con3)
# sd_early_var_arr2_1_2, fd_early_var_arr2_1_2 = np.column_stack([np.array(pre_early_sdl2_1_2), np.array(tem_early_sdl2_1_2), np.array(w10_early_sdl2_1_2),np.array(pev_early_sdl2_1_2),np.array(e_early_sdl2_1_2), np.array(ssr_early_sdl2_1_2), np.array(q_early_sdl2_1_2), np.array(wp_early_sdl2_1_2)]), \
#                            np.column_stack([np.array(pre_early_fdl2_1_2), np.array(tem_early_fdl2_1_2), np.array(w10_early_fdl2_1_2),np.array(pev_early_fdl2_1_2),np.array(e_early_fdl2_1_2), np.array(ssr_early_fdl2_1_2), np.array(q_early_fdl2_1_2), np.array(wp_early_fdl2_1_2)])

# fd_early_var_diff_arr2_0 = form_diff_arr([sm_early_fdl2_0_1,pre_early_fdl2_0_1, tem_early_fdl2_0_1, w10_early_fdl2_0_1, e_early_fdl2_0_1, ssr_early_fdl2_0_1, q_early_fdl2_0_1, wp_early_fdl2_0_1],0)
# fd_early_var_diff_arr2_1 = form_diff_arr([sm_early_fdl2_1_1,pre_early_fdl2_1_1, tem_early_fdl2_1_1, w10_early_fdl2_1_1, e_early_fdl2_1_1, ssr_early_fdl2_1_1, q_early_fdl2_1_1, wp_early_fdl2_1_1],0)
# #print(fd_early_var_diff_arr2_0.shape, fd_early_var_diff_arr2_1.shape)
# sd_early_var_diff_arr2_0 = form_diff_arr([sm_early_sdl2_0_1,pre_early_sdl2_0_1, tem_early_sdl2_0_1, w10_early_sdl2_0_1,  e_early_sdl2_0_1, ssr_early_sdl2_0_1, q_early_sdl2_0_1, wp_early_sdl2_0_1],0)
# sd_early_var_diff_arr2_1 = form_diff_arr([sm_early_sdl2_1_1,pre_early_sdl2_1_1, tem_early_sdl2_1_1, w10_early_sdl2_1_1,  e_early_sdl2_1_1, ssr_early_sdl2_1_1, q_early_sdl2_1_1, wp_early_sdl2_1_1],0)


sm_recover_fdl2_0_1, pre_recover_fdl2_0_1, tem_recover_fdl2_0_1, w10_recover_fdl2_0_1, pev_recover_fdl2_0_1, e_recover_fdl2_0_1, ssr_recover_fdl2_0_1, q_recover_fdl2_0_1, wp_recover_fdl2_0_1 = event_var(fd_event, la_f2_0, L_per, flag=2,time_func=time_con2, sm_ds=sm_per['sm'].values, dought_type=1)
sm_recover_sdl2_0_1, pre_recover_sdl2_0_1, tem_recover_sdl2_0_1, w10_recover_sdl2_0_1, pev_recover_sdl2_0_1, e_recover_sdl2_0_1, ssr_recover_sdl2_0_1, q_recover_sdl2_0_1, wp_recover_sdl2_0_1 = event_var(sd_event, la_s2_0, L_per, flag=2, time_func=time_con2, sm_ds=sm_per['sm'].values, dought_type=0)
sd_recover_var_arr2_0_1, fd_recover_var_arr2_0_1 = np.column_stack([np.array(pre_recover_sdl2_0_1), np.array(tem_recover_sdl2_0_1), np.array(w10_recover_sdl2_0_1),np.array(pev_recover_sdl2_0_1),np.array(e_recover_sdl2_0_1), np.array(ssr_recover_sdl2_0_1), np.array(q_recover_sdl2_0_1), np.array(wp_recover_sdl2_0_1)]), \
                           np.column_stack([np.array(pre_recover_fdl2_0_1), np.array(tem_recover_fdl2_0_1), np.array(w10_recover_fdl2_0_1),np.array(pev_recover_fdl2_0_1),np.array(e_recover_fdl2_0_1), np.array(ssr_recover_fdl2_0_1), np.array(q_recover_fdl2_0_1), np.array(wp_recover_fdl2_0_1)])
sm_recover_fdl2_1_1, pre_recover_fdl2_1_1, tem_recover_fdl2_1_1, w10_recover_fdl2_1_1, pev_recover_fdl2_1_1, e_recover_fdl2_1_1, ssr_recover_fdl2_1_1, q_recover_fdl2_1_1, wp_recover_fdl2_1_1 = event_var(fd_event, la_f2_1, L_per, flag=2,time_func=time_con2, sm_ds=sm_per['sm'].values, dought_type=1)
sm_recover_sdl2_1_1, pre_recover_sdl2_1_1, tem_recover_sdl2_1_1, w10_recover_sdl2_1_1, pev_recover_sdl2_1_1, e_recover_sdl2_1_1, ssr_recover_sdl2_1_1, q_recover_sdl2_1_1, wp_recover_sdl2_1_1 = event_var(sd_event, la_s2_1, L_per, flag=2, time_func=time_con2, sm_ds=sm_per['sm'].values, dought_type=0)
sd_recover_var_arr2_1_1, fd_recover_var_arr2_1_1 = np.column_stack([np.array(pre_recover_sdl2_1_1), np.array(tem_recover_sdl2_1_1), np.array(w10_recover_sdl2_1_1),np.array(pev_recover_sdl2_1_1),np.array(e_recover_sdl2_1_1), np.array(ssr_recover_sdl2_1_1), np.array(q_recover_sdl2_1_1), np.array(wp_recover_sdl2_1_1)]), \
                           np.column_stack([np.array(pre_recover_fdl2_1_1), np.array(tem_recover_fdl2_1_1), np.array(w10_recover_fdl2_1_1),np.array(pev_recover_fdl2_1_1),np.array(e_recover_fdl2_1_1), np.array(ssr_recover_fdl2_1_1), np.array(q_recover_fdl2_1_1), np.array(wp_recover_fdl2_1_1)])

# sm_recover_fdl2_1_2, pre_recover_fdl2_1_2, tem_recover_fdl2_1_2, w10_recover_fdl2_1_2, pev_recover_fdl2_1_2, e_recover_fdl2_1_2, ssr_recover_fdl2_1_2, q_recover_fdl2_1_2, wp_recover_fdl2_1_2 = event_var(fd_event, la_f2_2, L_ano, flag=2,time_func=time_con2)
# sm_recover_sdl2_1_2, pre_recover_sdl2_1_2, tem_recover_sdl2_1_2, w10_recover_sdl2_1_2, pev_recover_sdl2_1_2, e_recover_sdl2_1_2, ssr_recover_sdl2_1_2, q_recover_sdl2_1_2, wp_recover_sdl2_1_2 = event_var(sd_event, la_s2_2, L_ano, flag=2, time_func=time_con2)
# sd_recover_var_arr2_1_2, fd_recover_var_arr2_1_2 = np.column_stack([np.array(pre_recover_sdl2_1_2), np.array(tem_recover_sdl2_1_2), np.array(w10_recover_sdl2_1_2),np.array(pev_recover_sdl2_1_2),np.array(e_recover_sdl2_1_2), np.array(ssr_recover_sdl2_1_2), np.array(q_recover_sdl2_1_2), np.array(wp_recover_sdl2_1_2)]), \
#                            np.column_stack([np.array(pre_recover_fdl2_1_2), np.array(tem_recover_fdl2_1_2), np.array(w10_recover_fdl2_1_2),np.array(pev_recover_fdl2_1_2),np.array(e_recover_fdl2_1_2), np.array(ssr_recover_fdl2_1_2), np.array(q_recover_fdl2_1_2), np.array(wp_recover_fdl2_1_2)])

# fd_recover_var_diff_arr2_0 = form_diff_arr([sm_recover_fdl2_0_1,pre_recover_fdl2_0_1, tem_recover_fdl2_0_1, w10_recover_fdl2_0_1, e_recover_fdl2_0_1, ssr_recover_fdl2_0_1, q_recover_fdl2_0_1, wp_recover_fdl2_0_1],0)
# # if (any(fd_recover_var_diff_arr2_0[:,0:1]) >= 40) or (any(fd_recover_var_diff_arr2_0[:,0:1]) <= -40):
# #     print(fd_recover_var_diff_arr2_0[:,0:1])
# fd_recover_var_diff_arr2_1 = form_diff_arr([sm_recover_fdl2_1_1,pre_recover_fdl2_1_1, tem_recover_fdl2_1_1, w10_recover_fdl2_1_1, e_recover_fdl2_1_1, ssr_recover_fdl2_1_1, q_recover_fdl2_1_1, wp_recover_fdl2_1_1],0)
# #fd_recover_var_diff_arr2_2 = form_diff_arr([sm_recover_fdl2_1_2,pre_recover_fdl2_1_2, tem_recover_fdl2_1_2, w10_recover_fdl2_1_2, e_recover_fdl2_1_2, ssr_recover_fdl2_1_2, q_recover_fdl2_1_2, wp_recover_fdl2_1_2],0)
# sd_recover_var_diff_arr2_0 = form_diff_arr([sm_recover_sdl2_0_1,pre_recover_sdl2_0_1, tem_recover_sdl2_0_1, w10_recover_sdl2_0_1, e_recover_sdl2_0_1, ssr_recover_sdl2_0_1, q_recover_sdl2_0_1, wp_recover_sdl2_0_1],0)
# sd_recover_var_diff_arr2_1 = form_diff_arr([sm_recover_sdl2_1_1,pre_recover_sdl2_1_1, tem_recover_sdl2_1_1, w10_recover_sdl2_1_1, e_recover_sdl2_1_1, ssr_recover_sdl2_1_1, q_recover_sdl2_1_1, wp_recover_sdl2_1_1],0)
# #sd_recover_var_diff_arr2_2 = form_diff_arr([sm_recover_sdl2_1_2,pre_recover_sdl2_1_2, tem_recover_sdl2_1_2, w10_recover_sdl2_1_2, e_recover_sdl2_1_2, ssr_recover_sdl2_1_2, q_recover_sdl2_1_2, wp_recover_sdl2_1_2],0)
# print(sd_recover_var_diff_arr2_1.shape)

sm_onset_fdl2_0_1, pre_onset_fdl2_0_1, tem_onset_fdl2_0_1, w10_onset_fdl2_0_1, pev_onset_fdl2_0_1, e_onset_fdl2_0_1, ssr_onset_fdl2_0_1, q_onset_fdl2_0_1, wp_onset_fdl2_0_1 = event_var(fd_event, la_f2_0, L_per, flag=2,time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=1)
sm_onset_sdl2_0_1, pre_onset_sdl2_0_1, tem_onset_sdl2_0_1, w10_onset_sdl2_0_1, pev_onset_sdl2_0_1, e_onset_sdl2_0_1, ssr_onset_sdl2_0_1, q_onset_sdl2_0_1, wp_onset_sdl2_0_1 = event_var(sd_event, la_s2_0, L_per, flag=2, time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=0)
sd_onset_var_arr2_0_1, fd_onset_var_arr2_0_1 = np.column_stack([np.array(pre_onset_sdl2_0_1), np.array(tem_onset_sdl2_0_1), np.array(w10_onset_sdl2_0_1),np.array(pev_onset_sdl2_0_1),np.array(e_onset_sdl2_0_1), np.array(ssr_onset_sdl2_0_1), np.array(q_onset_sdl2_0_1), np.array(wp_onset_sdl2_0_1)]), \
                           np.column_stack([np.array(pre_onset_fdl2_0_1), np.array(tem_onset_fdl2_0_1), np.array(w10_onset_fdl2_0_1),np.array(pev_onset_fdl2_0_1),np.array(e_onset_fdl2_0_1), np.array(ssr_onset_fdl2_0_1), np.array(q_onset_fdl2_0_1), np.array(wp_onset_fdl2_0_1)])
sm_onset_fdl2_1_1, pre_onset_fdl2_1_1, tem_onset_fdl2_1_1, w10_onset_fdl2_1_1, pev_onset_fdl2_1_1, e_onset_fdl2_1_1, ssr_onset_fdl2_1_1, q_onset_fdl2_1_1, wp_onset_fdl2_1_1 = event_var(fd_event, la_f2_1, L_per, flag=2,time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=1)
sm_onset_sdl2_1_1, pre_onset_sdl2_1_1, tem_onset_sdl2_1_1, w10_onset_sdl2_1_1, pev_onset_sdl2_1_1, e_onset_sdl2_1_1, ssr_onset_sdl2_1_1, q_onset_sdl2_1_1, wp_onset_sdl2_1_1 = event_var(sd_event, la_s2_1, L_per, flag=2, time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=0)
sd_onset_var_arr2_1_1, fd_onset_var_arr2_1_1 = np.column_stack([np.array(pre_onset_sdl2_1_1), np.array(tem_onset_sdl2_1_1), np.array(w10_onset_sdl2_1_1),np.array(pev_onset_sdl2_1_1),np.array(e_onset_sdl2_1_1), np.array(ssr_onset_sdl2_1_1), np.array(q_onset_sdl2_1_1), np.array(wp_onset_sdl2_1_1)]), \
                           np.column_stack([np.array(pre_onset_fdl2_1_1), np.array(tem_onset_fdl2_1_1), np.array(w10_onset_fdl2_1_1),np.array(pev_onset_fdl2_1_1),np.array(e_onset_fdl2_1_1), np.array(ssr_onset_fdl2_1_1), np.array(q_onset_fdl2_1_1), np.array(wp_onset_fdl2_1_1)])

# sm_onset_fdl2_1_2, pre_onset_fdl2_1_2, tem_onset_fdl2_1_2, w10_onset_fdl2_1_2, pev_onset_fdl2_1_2, e_onset_fdl2_1_2, ssr_onset_fdl2_1_2, q_onset_fdl2_1_2, wp_onset_fdl2_1_2 = event_var(fd_event, la_f2_2, L_ano, flag=2,time_func=time_con1)
# sm_onset_sdl2_1_2, pre_onset_sdl2_1_2, tem_onset_sdl2_1_2, w10_onset_sdl2_1_2, pev_onset_sdl2_1_2, e_onset_sdl2_1_2, ssr_onset_sdl2_1_2, q_onset_sdl2_1_2, wp_onset_sdl2_1_2 = event_var(sd_event, la_s2_2, L_ano, flag=2, time_func=time_con1)
# sd_onset_var_arr2_1_2, fd_onset_var_arr2_1_2 = np.column_stack([np.array(pre_onset_sdl2_1_2), np.array(tem_onset_sdl2_1_2), np.array(w10_onset_sdl2_1_2),np.array(pev_onset_sdl2_1_2),np.array(e_onset_sdl2_1_2), np.array(ssr_onset_sdl2_1_2), np.array(q_onset_sdl2_1_2), np.array(wp_onset_sdl2_1_2)]), \
#                            np.column_stack([np.array(pre_onset_fdl2_1_2), np.array(tem_onset_fdl2_1_2), np.array(w10_onset_fdl2_1_2),np.array(pev_onset_fdl2_1_2),np.array(e_onset_fdl2_1_2), np.array(ssr_onset_fdl2_1_2), np.array(q_onset_fdl2_1_2), np.array(wp_onset_fdl2_1_2)])

# fd_onset_var_diff_arr2_0 = form_diff_arr([sm_onset_fdl2_0_1,pre_onset_fdl2_0_1, tem_onset_fdl2_0_1, w10_onset_fdl2_0_1, e_onset_fdl2_0_1, ssr_onset_fdl2_0_1, q_onset_fdl2_0_1, wp_onset_fdl2_0_1],1)
# # if (any(fd_recover_var_diff_arr2_0[:,0:1]) >= 40) or (any(fd_recover_var_diff_arr2_0[:,0:1]) <= -40):
# #     print(fd_recover_var_diff_arr2_0[:,0:1])
# fd_onset_var_diff_arr2_1 = form_diff_arr([sm_onset_fdl2_1_1,pre_onset_fdl2_1_1, tem_onset_fdl2_1_1, w10_onset_fdl2_1_1, e_onset_fdl2_1_1, ssr_onset_fdl2_1_1, q_onset_fdl2_1_1, wp_onset_fdl2_1_1],1)
# sd_onset_var_diff_arr2_0 = form_diff_arr([sm_onset_sdl2_0_1,pre_onset_sdl2_0_1, tem_onset_sdl2_0_1, w10_onset_sdl2_0_1, e_onset_sdl2_0_1, ssr_onset_sdl2_0_1, q_onset_sdl2_0_1, wp_onset_sdl2_0_1],1)
# sd_onset_var_diff_arr2_1 = form_diff_arr([sm_onset_sdl2_1_1,pre_onset_sdl2_1_1, tem_onset_sdl2_1_1, w10_onset_sdl2_1_1, e_onset_sdl2_1_1, ssr_onset_sdl2_1_1, q_onset_sdl2_1_1, wp_onset_sdl2_1_1],1)



def draw_simple_boxplot(arr_l,color_l,pos_l, fig5_name,use_realval=0):
    fig5, ax5 = plt.subplots(1,1,figsize=(10,6))
    var_namel = ['降水','温度','风速','蒸发','太阳辐射','可降水量','水汽通量散度']#'降水','温度','风速','蒸发','太阳辐射','可降水量','水汽通量散度'
    right_axes_dic_, left_axes_dic_ = {},{}
    for indi, arri in enumerate(arr_l):
        if use_realval == 0:
            ax5.boxplot(arri, patch_artist=True, boxprops=dict(facecolor=color_l[indi]), positions=pos_l[indi], widths=0.15)#np.arange(1,8,1)-0.15
        elif use_realval == 1:
            for ind2 in range(7):
                if indi == 0:

                    # 初始隐藏刻度，等有数据后再显示
                    #ax5y.tick_params(axis='y', which='both', length=0)  # 隐藏刻度线
                    if ind2 == 0:
                        ax5.boxplot(arri[:,ind2], patch_artist=True, boxprops=dict(facecolor=color_l[indi]), positions=[pos_l[indi][ind2]],widths=0.15)
                        ax5.set_ylabel(var_namel[ind2])
                    elif ind2 == 1:
                        ax5y = ax5.twinx()
                        ax5y.boxplot(arri[:,ind2], patch_artist=True, boxprops=dict(facecolor=color_l[indi]), positions=[pos_l[indi][ind2]],widths=0.15)
                        #ax5y.spines['right'].set_position(('outward', 0))
                        ax5y.set_ylabel(var_namel[ind2])
                        # ax5y.set_yticks([-20,-10,0,10,20,30])
                        # ax5y.set_yticklabels([-20, -10, 0, 10, 20, 30])
                        right_axes_dic_[ind2] = ax5y
                    elif 2 <= ind2 <=3:
                        ax5y = ax5.twinx()
                        ax5y.boxplot(arri[:,ind2], patch_artist=True, boxprops=dict(facecolor=color_l[indi]),positions=[pos_l[indi][ind2]], widths=0.15)
                        ax5y.spines['left'].set_position(('outward',40+40*(ind2-2)))
                        ax5y.set_ylabel(var_namel[ind2])
                        ax5y.yaxis.set_label_position('left')
                        ax5y.yaxis.set_ticks_position('left')
                        left_axes_dic_[ind2] = ax5y
                    elif ind2 > 3:
                        ax5y = ax5.twinx()
                        ax5y.boxplot(arri[:,ind2], patch_artist=True, boxprops=dict(facecolor=color_l[indi]),positions=[pos_l[indi][ind2]], widths=0.15)
                        ax5y.spines['right'].set_position(('outward',40+40*(ind2-4)))
                        ax5y.set_ylabel(var_namel[ind2])
                        right_axes_dic_[ind2] = ax5y
                elif indi != 0:
                    if ind2 == 0:
                        ax5.boxplot(arri[:, ind2], patch_artist=True, boxprops=dict(facecolor=color_l[indi]),positions=[pos_l[indi][ind2]], widths=0.15)
                        #ax5.set_ylabel('降水')
                    elif ind2 == 1:
                        #ax5y = ax5.twinx()
                        right_axes_dic_[ind2].boxplot(arri[:, ind2], patch_artist=True, boxprops=dict(facecolor=color_l[indi]),positions=[pos_l[indi][ind2]], widths=0.15)
                        # ax5y.set_ylabel('')
                        # ax5y.tick_params(axis='y', labelright=False)
                    elif 2 <= ind2 <= 3:
                        #ax5y = ax5.twinx()
                        left_axes_dic_[ind2].boxplot(arri[:, ind2], patch_artist=True, boxprops=dict(facecolor=color_l[indi]),positions=[pos_l[indi][ind2]], widths=0.15)
                        # ax5y.spines['left'].set_position(('outward', 40 + 40 * (ind2 - 2)))
                        # ax5y.set_ylabel('')
                        # ax5y.tick_params(axis='y', labelleft=False, labelright=False)
                    elif ind2 > 3:
                        # ax5y = ax5.twinx()
                        # ax5y.spines['right'].set_position(('outward', 50 + 50 * (ind2 - 4)))
                        right_axes_dic_[ind2].boxplot(arri[:, ind2], patch_artist=True, boxprops=dict(facecolor=color_l[indi]),positions=[pos_l[indi][ind2]], widths=0.15)
                        # ax5y.set_ylabel('')
                        # ax5y.tick_params(axis='y', right=False)
    print(right_axes_dic_)
    #ax5.boxplot(arr2, patch_artist=True, boxprops=dict(facecolor=color_l[1]), positions=np.arange(1,8,1)+0.15, widths=0.3)
    ax5.set_xticks(np.arange(1,8,1))
    ax5.set_xticklabels(['降水','温度','风速','蒸发','太阳辐射','可降水量','水汽通量散度'])# '降水','温度','风速','蒸发','太阳辐射','可降水量','水汽通量散度'
    if use_realval == 0:
        ax5.set_ylabel('相对百分位数/%')
    plt.tight_layout()
    fig5.savefig(r'D:\yilw\FD\pic\水文气象要素pic\%s'%(fig5_name), dpi=300)
    plt.show()

# draw_simple_boxplot([fd_early_var_arr2_0_1[:,[0,1,2,4,5,6,7]], fd_early_var_arr2_1_1[:,[0,1,2,4,5,6,7]]],['tab:red','lightpink','hotpink'],[list(np.arange(1,8,1)-0.15),list(np.arange(1,8,1)),list(np.arange(1,8,1)+0.15)], '790_fd_var_percentile_以蒸发异常和分类_earlystage_0107.jpg',use_realval=1)
# draw_simple_boxplot([sd_early_var_arr2_0_1[:,[0,1,2,4,5,6,7]], sd_early_var_arr2_1_1[:,[0,1,2,4,5,6,7]]],['tab:blue','lightskyblue','deepskyblue'],[list(np.arange(1,8,1)-0.15),list(np.arange(1,8,1)),list(np.arange(1,8,1)+0.15)], '457_sd_var_percentile_以蒸发异常分类_earlystage_0107.jpg',use_realval=1)
# draw_simple_boxplot([fd_recover_var_arr2_0_1[:,[0,1,2,4,5,6,7]], fd_recover_var_arr2_1_1[:,[0,1,2,4,5,6,7]]],['tab:red','lightpink','hotpink'],[list(np.arange(1,8,1)-0.15),list(np.arange(1,8,1)),list(np.arange(1,8,1)+0.15)], '790_fd_var_percentile_以蒸发异常分类_recoverstage_0107.jpg',use_realval=1)
# draw_simple_boxplot([sd_recover_var_arr2_0_1[:,[0,1,2,4,5,6,7]], sd_recover_var_arr2_1_1[:,[0,1,2,4,5,6,7]]],['tab:blue','lightskyblue','deepskyblue'],[list(np.arange(1,8,1)-0.15),list(np.arange(1,8,1)),list(np.arange(1,8,1)+0.15)], '457_sd_var_percentile_以蒸发异常分类_recoverstage_0107.jpg',use_realval=1)
# draw_simple_boxplot([fd_onset_var_arr2_0_1[:,[0,1,2,4,5,6,7]], fd_onset_var_arr2_1_1[:,[0,1,2,4,5,6,7]]],['tab:red','lightpink','hotpink'],[list(np.arange(1,8,1)-0.15),list(np.arange(1,8,1)),list(np.arange(1,8,1)+0.15)], '790_fd_var_percentile_以蒸发异常分类_onsetstage_0107.jpg',use_realval=1)
# draw_simple_boxplot([sd_onset_var_arr2_0_1[:,[0,1,2,4,5,6,7]], sd_onset_var_arr2_1_1[:,[0,1,2,4,5,6,7]]],['tab:blue','lightskyblue','deepskyblue'],[list(np.arange(1,8,1)-0.15),list(np.arange(1,8,1)),list(np.arange(1,8,1)+0.15)], '457_sd_var_percentile_以蒸发异常分类_onsetstage_0107.jpg',use_realval=1)
#三类箱线图颜色：['tab:red','lightpink','hotpink']&['tab:blue','lightskyblue','deepskyblue']

# fig5, ax5 = plt.subplots(1,1,figsize=(10,6))
# ax5.boxplot([np.array(sm_early_fdl2_0_1),np.array(sm_early_fdl2_1_1),np.array(sm_early_sdl2_0_1),np.array(sm_early_sdl2_1_1)], positions=np.arange(1,5,1), widths=0.3)#patch_artist=True,
# ax5.set_xticks(np.arange(1,5,1))
# ax5.set_xticklabels(['一类骤旱','二类骤旱','一类缓旱','二类缓旱'])# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
# ax5.set_ylabel('土壤湿度百分位数/%')#土壤湿度/$m^3m^{-3}$
# fig5.savefig(r'E:\FD\pic\水文气象要素pic\前期土壤湿度百分位数.jpg', dpi=300)
# plt.show()
# fig51, ax51 = plt.subplots(1,1,figsize=(10,6))
# ax51.boxplot([np.array(sm_onset_fdl2_0_1),np.array(sm_onset_fdl2_1_1),np.array(sm_onset_sdl2_0_1),np.array(sm_onset_sdl2_1_1)], positions=np.arange(1,5,1), widths=0.3)#patch_artist=True,
# ax51.set_xticks(np.arange(1,5,1))
# ax51.set_xticklabels(['一类骤旱','二类骤旱','一类缓旱','二类缓旱'])# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
# ax51.set_ylabel('土壤湿度百分位数/%')#土壤湿度/$m^3m^{-3}$
# fig51.savefig(r'E:\FD\pic\水文气象要素pic\爆发阶段土壤湿度百分位数.jpg', dpi=300)
# plt.show()
# fig52, ax52 = plt.subplots(1,1,figsize=(10,6))
# ax52.boxplot([np.array(sm_recover_fdl2_0_1),np.array(sm_recover_fdl2_1_1),np.array(sm_recover_sdl2_0_1),np.array(sm_recover_sdl2_1_1)], positions=np.arange(1,5,1), widths=0.3)#patch_artist=True,
# ax52.set_xticks(np.arange(1,5,1))
# ax52.set_xticklabels(['一类骤旱','二类骤旱','一类缓旱','二类缓旱'])# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
# ax52.set_ylabel('土壤湿度百分位数/%')#土壤湿度/$m^3m^{-3}$
# fig52.savefig(r'E:\FD\pic\水文气象要素pic\恢复阶段土壤湿度百分位数.jpg', dpi=300)
# plt.show()

def pearson_corr(l, df, diff=0, corr_method=0,whether_df=0):
    cor_l, p_l = [], []
    if whether_df == 0:
        if diff == 0:
            for ci in df.columns[1:]:
                if corr_method == 0:
                    cor_, p_ = pearsonr(l, df.loc[:,ci])
                elif corr_method == 1:
                    cor_, p_ = kendalltau(l, df.loc[:, ci])
                cor_l.append(cor_), p_l.append(p_)
        elif diff == 1:
            for ci in df.columns[1:]:
                if corr_method == 0:
                    cor_, p_ = pearsonr(np.diff(np.array(l)), np.diff(np.array(df.loc[:,ci])))
                elif corr_method == 1:
                    cor_, p_ = kendalltau(np.diff(np.array(l)), np.diff(np.array(df.loc[:,ci])))
                cor_l.append(cor_), p_l.append(p_)
    elif whether_df == 1:#指array
        if diff == 0:
            for ci in range(df.shape[1]):
                if corr_method == 0:
                    cor_, p_ = pearsonr(l, df[:,ci])
                elif corr_method == 1:
                    cor_, p_ = kendalltau(l, df[:, ci])
                cor_l.append(cor_), p_l.append(p_)
        elif diff == 1:
            for ci in range(df.shape[1]):
                if corr_method == 0:
                    cor_, p_ = pearsonr(np.diff(np.array(l)), np.diff(np.array(df[:,ci])))
                elif corr_method == 1:
                    cor_, p_ = kendalltau(np.diff(np.array(l)), np.diff(np.array(df[:,ci])))
                cor_l.append(cor_), p_l.append(p_)
    return cor_l, p_l

def linear_regression(l, df, diff=0,whether_df=0):
    param_l, p_l = [], []
    if whether_df==0:
        if diff == 0:
            for ci in df.columns[1:]:
                param_, _, _, p_, _ = linregress(df.loc[:,ci], l)
                param_l.append(param_), p_l.append(p_)
        elif diff == 1:
            for ci in df.columns[1:]:
                param_, _, _, p_, _ = linregress(np.diff(np.array(df.loc[:,ci])), np.diff(np.array(l)))
                param_l.append(param_), p_l.append(p_)
    elif whether_df == 1:
        if diff == 0:
            for ci in range(df.shape[1]):
                param_, _, _, p_, _ = linregress(df[:, ci], l)
                param_l.append(param_), p_l.append(p_)
        elif diff == 1:
            for ci in range(df.shape[1]):
                param_, _, _, p_, _ = linregress(df[:, ci], l)
                param_l.append(param_), p_l.append(p_)
    return param_l, p_l


def multi_regression(l, arr_, whether_df=0):
    if whether_df == 1:
        arr_1 = sm.add_constant(arr_)
        ols_ = sm.OLS(l, arr_1).fit()
        print(ols_.params, ols_.pvalues)
        return ols_.params, ols_.pvalues


def get_val_into_xls(param_L, p_L, aplbet_l):
    import openpyxl
    from openpyxl.styles import Font

    wb = openpyxl.Workbook()
    ws = wb.active

    def write_val(li, pi, apl_l ):
        #aplbet_l1, aplbet_l2 = ['B','C','D','E','F','G','H'],  ['B','C','D','E','F','G','H']
        #score_range = [(0,0.1,'tab:blue')]
        for ind_, val in enumerate(li):
            cell = ws[apl_l[ind_]]
            cell.value = val
            if 0 <= pi[ind_] <= 0.1:
                cell.font = Font(color='0000FF')

    for param_l, p_l, ap_l in zip(param_L, p_L, aplbet_l):
        write_val(param_l, p_l, ap_l)
    return wb

def var_toad(df):
    final_var_ = toad.selection.stepwise(df,target='sm',estimator='ols',direction='both',criterion='aic')
    return final_var_

# sm_eaarly_fdl2_0, pre_eaarly_fdl2_0, tem_eaarly_fdl2_0, w10_eaarly_fdl2_0, pev_eaarly_fdl2_0, e_eaarly_fdl2_0, ssr_eaarly_fdl2_0, q_eaarly_fdl2_0, wp_eaarly_fdl2_0 = event_var(fd_event, la_f2_0, L_per, flag=1, flag1=1, time_func=time_con3)
# sm_eaarly_sdl2_0, pre_eaarly_sdl2_0, tem_eaarly_sdl2_0, w10_eaarly_sdl2_0, pev_eaarly_sdl2_0, e_eaarly_sdl2_0, ssr_eaarly_sdl2_0, q_eaarly_sdl2_0, wp_eaarly_sdl2_0 = event_var(sd_event, la_s2_0, L_per, flag=1, flag1=1, time_func=time_con3)
# sm_eaarly_fdl2_1, pre_eaarly_fdl2_1, tem_eaarly_fdl2_1, w10_eaarly_fdl2_1, pev_eaarly_fdl2_1, e_eaarly_fdl2_1, ssr_eaarly_fdl2_1, q_eaarly_fdl2_1, wp_eaarly_fdl2_1 = event_var(fd_event, la_f2_1, L_per, flag=1, flag1=1, time_func=time_con3)
# sm_eaarly_sdl2_1, pre_eaarly_sdl2_1, tem_eaarly_sdl2_1, w10_eaarly_sdl2_1, pev_eaarly_sdl2_1, e_eaarly_sdl2_1, ssr_eaarly_sdl2_1, q_eaarly_sdl2_1, wp_eaarly_sdl2_1 = event_var(sd_event, la_s2_1, L_per, flag=1, flag1=1, time_func=time_con3)
# # sm_eaarly_fdl2_2, pre_eaarly_fdl2_2, tem_eaarly_fdl2_2, w10_eaarly_fdl2_2, pev_eaarly_fdl2_2, e_eaarly_fdl2_2, ssr_eaarly_fdl2_2, q_eaarly_fdl2_2, wp_eaarly_fdl2_2 = event_var(fd_event, la_f2_2, L_, flag=1, flag1=1, time_func=time_con3)
# # sm_eaarly_sdl2_2, pre_eaarly_sdl2_2, tem_eaarly_sdl2_2, w10_eaarly_sdl2_2, pev_eaarly_sdl2_2, e_eaarly_sdl2_2, ssr_eaarly_sdl2_2, q_eaarly_sdl2_2, wp_eaarly_sdl2_2 = event_var(sd_event, la_s2_2, L_, flag=1, flag1=1, time_func=time_con3)
# sd_early_var_df2_0 = pd.DataFrame({'sm':sm_eaarly_sdl2_0, 'pre':pre_eaarly_sdl2_0, 'tem':tem_eaarly_sdl2_0, 'w10':w10_eaarly_sdl2_0,'e':e_eaarly_sdl2_0, 'ssr':ssr_eaarly_sdl2_0,'q':q_eaarly_sdl2_0, 'wp':wp_eaarly_sdl2_0})
# fd_early_var_df2_0 = pd.DataFrame({'sm':sm_eaarly_fdl2_0, 'pre':pre_eaarly_fdl2_0,'tem':tem_eaarly_fdl2_0,'w10':w10_eaarly_fdl2_0,'e':e_eaarly_fdl2_0,'ssr':ssr_eaarly_fdl2_0,'q':q_eaarly_fdl2_0,'wp':wp_eaarly_fdl2_0})
# sd_early_var_df2_1 = pd.DataFrame({'sm':sm_eaarly_sdl2_1, 'pre':pre_eaarly_sdl2_1, 'tem':tem_eaarly_sdl2_1, 'w10':w10_eaarly_sdl2_1,'e':e_eaarly_sdl2_1, 'ssr':ssr_eaarly_sdl2_1,'q':q_eaarly_sdl2_1, 'wp':wp_eaarly_sdl2_1})
# fd_early_var_df2_1 = pd.DataFrame({'sm':sm_eaarly_fdl2_1, 'pre':pre_eaarly_fdl2_1,'tem':tem_eaarly_fdl2_1,'w10':w10_eaarly_fdl2_1,'e':e_eaarly_fdl2_1,'ssr':ssr_eaarly_fdl2_1,'q':q_eaarly_fdl2_1,'wp':wp_eaarly_fdl2_1})
# # sd_early_var_df2_2 = pd.DataFrame({'sm':sm_eaarly_sdl2_2, 'pre':pre_eaarly_sdl2_2, 'tem':tem_eaarly_sdl2_2, 'w10':w10_eaarly_sdl2_2,'e':e_eaarly_sdl2_2, 'ssr':ssr_eaarly_sdl2_2,'q':q_eaarly_sdl2_2, 'wp':wp_eaarly_sdl2_2})
# # fd_early_var_df2_2 = pd.DataFrame({'sm':sm_eaarly_fdl2_2, 'pre':pre_eaarly_fdl2_2,'tem':tem_eaarly_fdl2_2,'w10':w10_eaarly_fdl2_2,'e':e_eaarly_fdl2_2,'ssr':ssr_eaarly_fdl2_2,'q':q_eaarly_fdl2_2,'wp':wp_eaarly_fdl2_2})
# fd_early_cor_2_0, fd_early_p_2_0 = pearson_corr(fd_early_var_diff_arr2_0[:,0], fd_early_var_diff_arr2_0[:,1:], diff=0,whether_df=1)
# fd_early_cor_2_1, fd_early_p_2_1 = pearson_corr(fd_early_var_diff_arr2_1[:,0], fd_early_var_diff_arr2_1[:,1:], diff=0,whether_df=1)
# #fd_early_cor_2_2, fd_early_p_2_2 = pearson_corr(sm_eaarly_fdl2_2, fd_early_var_df2_2, diff=0)
# sd_early_cor_2_0, sd_early_p_2_0 = pearson_corr(sd_early_var_diff_arr2_0[:,0], sd_early_var_diff_arr2_0[:,1:], diff=0,whether_df=1)
# sd_early_cor_2_1, sd_early_p_2_1 = pearson_corr(sd_early_var_diff_arr2_1[:,0], sd_early_var_diff_arr2_1[:,1:], diff=0,whether_df=1)
# #sd_early_cor_2_2, sd_early_p_2_2 = pearson_corr(sm_eaarly_sdl2_2, sd_early_var_df2_2, diff=0)
# wb_early = get_val_into_xls([fd_early_cor_2_0, fd_early_cor_2_1, sd_early_cor_2_0, sd_early_cor_2_1],[fd_early_p_2_0, fd_early_p_2_1, sd_early_p_2_0, sd_early_p_2_1],[['B1','C1','D1','E1','F1','G1','H1'], ['B2','C2','D2','E2','F2','G2','H2'],['B3','C3','D3','E3','F3','G3','H3'],['B4','C4','D4','E4','F4','G4','H4']])
# wb_early.save(r'E:\FD\pic\水文气象要素pic\fsd_early_param_percentile_delta_线性回归_土壤湿度百分位数和各要素百分位数.xlsx')
#fd_early_var_sel_20, fd_early_var_sel_21, fd_early_var_sel_22 = var_toad(fd_early_var_df2_0), var_toad(fd_early_var_df2_1), var_toad(fd_early_var_df2_2)
# sd_early_var_sel_20, sd_early_var_sel_21, sd_early_var_sel_22 = var_toad(sd_early_var_df2_0), var_toad(sd_early_var_df2_1), var_toad(sd_early_var_df2_2)
# # fd_early_var_sel_coef_20, fd_early_var_sel_coef_21, fd_early_var_sel_coef_22 = toad.selection.get_coef(fd_early_var_sel_20, target='sm'),toad.selection.get_coef(fd_early_var_sel_21, target='sm'),toad.selection.get_coef(fd_early_var_sel_22, target='sm')
# # sd_early_var_sel_coef_20, sd_early_var_sel_coef_21, sd_early_var_sel_coef_22 = toad.selection.get_coef(sd_early_var_sel_20, target='sm'),toad.selection.get_coef(sd_early_var_sel_21, target='sm'),toad.selection.get_coef(sd_early_var_sel_22, target='sm')
# print(fd_early_var_sel_20.columns)
# print(fd_early_var_sel_21.columns)
# print(fd_early_var_sel_22.columns)
# print(sd_early_var_sel_20.columns)
# print(sd_early_var_sel_21.columns)
# print(sd_early_var_sel_22.columns)

#df_early_param_df = pd.DataFrame({'fd_type1':fd_early_cor_2_0,'fd_type2': fd_early_cor_2_1, 'sd_type1':sd_early_cor_2_0, 'sd_type2':sd_early_cor_2_1})
#df_early_p_df = pd.DataFrame({'fd_type1':fd_early_p_2_0,'fd_type2': fd_early_p_2_1, 'sd_type1':sd_early_p_2_0, 'sd_type2':sd_early_p_2_1})
#df_early_param_df.to_csv(r'D:\FD\pic\水文气象要素pic\early_param.csv'), df_early_p_df.to_csv(r'D:\FD\pic\水文气象要素pic\early_param_p.csv')
# with open(r'D:\FD\pic\水文气象要素pic\fsd_early_param_var_1_3_flag1.txt', 'w') as f:
#     f.write('fd_type1'+'\n')
#     f.write(str(fd_early_cor_2_0) + '\n')
#     f.write(str(fd_early_p_2_0) + '\n')
#     f.write('================'+'\n')
#     f.write('fd_type2' + '\n')
#     f.write(str(fd_early_cor_2_1) + '\n')
#     f.write(str(fd_early_p_2_1) + '\n')
#     f.write('================'+'\n')
#     f.write('sd_type1' + '\n')
#     f.write(str(sd_early_cor_2_0) + '\n')
#     f.write(str(sd_early_p_2_0) + '\n')
#     f.write('================'+'\n')
#     f.write('sd_type2' + '\n')
#     f.write(str(sd_early_cor_2_1) + '\n')
#     f.write(str(sd_early_p_2_1) + '\n')
# with open(r'D:\FD\pic\水文气象要素pic\sd_early_type1_cor_var.txt','w') as f:
#     f.write(sd_early_var_df2_0.corr().to_string())
# with open(r'D:\FD\pic\水文气象要素pic\fd_early_type1_cor_var.txt', 'w') as f:
#     f.write(fd_early_var_df2_0.corr().to_string())
# with open(r'D:\FD\pic\水文气象要素pic\sd_early_type2_cor_var.txt','w') as f:
#     f.write(sd_early_var_df2_1.corr().to_string())
# with open(r'D:\FD\pic\水文气象要素pic\fd_early_type2_cor_var.txt', 'w') as f:
#     f.write(fd_early_var_df2_1.corr().to_string())


#la_f2_0_onsetlengthover1, la_f2_1_onsetlengthover1, la_s2_0_onsetlengthover1, la_s2_1_onsetlengthover1 = deter_onset_length_over_one(la_f2_0,fd_event),deter_onset_length_over_one(la_f2_1,fd_event),deter_onset_length_over_one(la_s2_0,sd_event),deter_onset_length_over_one(la_s2_1,sd_event)
# t_fd_2_0_onsetlengthover1, i_fd_2_0_onsetlengthover1, a_fd_2_0_onsetlengthover1, imax_fd_2_0_onsetlengthover1 = cal_character(la_f2_0_onsetlengthover1, fd_event)
# t_fd_2_1_onsetlengthover1, i_fd_2_1_onsetlengthover1, a_fd_2_1_onsetlengthover1, imax_fd_2_1_onsetlengthover1 = cal_character(la_f2_1_onsetlengthover1, fd_event)
# #t_fd_2_2, i_fd_2_2, a_fd_2_2, imax_fd_2_2 = cal_character(la_f2_2, fd_event)
# t_sd_2_0_onsetlengthover1, i_sd_2_0_onsetlengthover1, a_sd_2_0_onsetlengthover1, imax_sd_2_0_onsetlengthover1 = cal_character(la_s2_0_onsetlengthover1, sd_event)
# t_sd_2_1_onsetlengthover1, i_sd_2_1_onsetlengthover1, a_sd_2_1_onsetlengthover1, imax_sd_2_1_onsetlengthover1 = cal_character(la_s2_1_onsetlengthover1, sd_event)
# print(len(la_f2_0), len(imax_fd_2_0))


# sm_onset_fdl2_0, pre_onset_fdl2_0, tem_onset_fdl2_0, w10_onset_fdl2_0, pev_onset_fdl2_0, e_onset_fdl2_0, ssr_onset_fdl2_0, q_onset_fdl2_0, wp_onset_fdl2_0 = event_var(fd_event, la_f2_0_onsetlengthover1, L_per, flag=2, flag1=0, time_func=time_con1)
# sm_onset_sdl2_0, pre_onset_sdl2_0, tem_onset_sdl2_0, w10_onset_sdl2_0, pev_onset_sdl2_0, e_onset_sdl2_0, ssr_onset_sdl2_0, q_onset_sdl2_0, wp_onset_sdl2_0 = event_var(sd_event, la_s2_0_onsetlengthover1, L_per, flag=2, flag1=0, time_func=time_con1)
# sm_onset_fdl2_1, pre_onset_fdl2_1, tem_onset_fdl2_1, w10_onset_fdl2_1, pev_onset_fdl2_1, e_onset_fdl2_1, ssr_onset_fdl2_1, q_onset_fdl2_1, wp_onset_fdl2_1 = event_var(fd_event, la_f2_1_onsetlengthover1, L_per, flag=2, flag1=0, time_func=time_con1)
# sm_onset_sdl2_1, pre_onset_sdl2_1, tem_onset_sdl2_1, w10_onset_sdl2_1, pev_onset_sdl2_1, e_onset_sdl2_1, ssr_onset_sdl2_1, q_onset_sdl2_1, wp_onset_sdl2_1 = event_var(sd_event, la_s2_1_onsetlengthover1, L_per, flag=2, flag1=0, time_func=time_con1)
# # sm_onset_fdl2_2, pre_onset_fdl2_2, tem_onset_fdl2_2, w10_onset_fdl2_2, pev_onset_fdl2_2, e_onset_fdl2_2, ssr_onset_fdl2_2, q_onset_fdl2_2, wp_onset_fdl2_2 = event_var(fd_event, la_f2_2, L_, flag=1, flag1=0, time_func=time_con1)
# # sm_onset_sdl2_2, pre_onset_sdl2_2, tem_onset_sdl2_2, w10_onset_sdl2_2, pev_onset_sdl2_2, e_onset_sdl2_2, ssr_onset_sdl2_2, q_onset_sdl2_2, wp_onset_sdl2_2 = event_var(sd_event, la_s2_2, L_, flag=1, flag1=0, time_func=time_con1)
# sd_onset_var_df2_0 = pd.DataFrame({'sm':sm_onset_sdl2_0, 'pre':pre_onset_sdl2_0, 'tem':tem_onset_sdl2_0, 'w10':w10_onset_sdl2_0,'e':e_onset_sdl2_0, 'ssr':ssr_onset_sdl2_0,'q':q_onset_sdl2_0, 'wp':wp_onset_sdl2_0})
# fd_onset_var_df2_0 = pd.DataFrame({'sm':sm_onset_fdl2_0, 'pre':pre_onset_fdl2_0,'tem':tem_onset_fdl2_0,'w10':w10_onset_fdl2_0,'e':e_onset_fdl2_0,'ssr':ssr_onset_fdl2_0,'q':q_onset_fdl2_0,'wp':wp_onset_fdl2_0})
# sd_onset_var_df2_1 = pd.DataFrame({'sm':sm_onset_sdl2_1, 'pre':pre_onset_sdl2_1, 'tem':tem_onset_sdl2_1, 'w10':w10_onset_sdl2_1,'e':e_onset_sdl2_1, 'ssr':ssr_onset_sdl2_1,'q':q_onset_sdl2_1, 'wp':wp_onset_sdl2_1})
# fd_onset_var_df2_1 = pd.DataFrame({'sm':sm_onset_fdl2_1, 'pre':pre_onset_fdl2_1,'tem':tem_onset_fdl2_1,'w10':w10_onset_fdl2_1,'e':e_onset_fdl2_1,'ssr':ssr_onset_fdl2_1,'q':q_onset_fdl2_1,'wp':wp_onset_fdl2_1})
# print(fd_onset_var_df2_0)
# # sd_onset_var_df2_2 = pd.DataFrame({'sm':sm_onset_sdl2_2, 'pre':pre_onset_sdl2_2, 'tem':tem_onset_sdl2_2, 'w10':w10_onset_sdl2_2,'e':e_onset_sdl2_2, 'ssr':ssr_onset_sdl2_2,'q':q_onset_sdl2_2, 'wp':wp_onset_sdl2_2})
# # fd_onset_var_df2_2 = pd.DataFrame({'sm':sm_onset_fdl2_2, 'pre':pre_onset_fdl2_2,'tem':tem_onset_fdl2_2,'w10':w10_onset_fdl2_2,'e':e_onset_fdl2_2,'ssr':ssr_onset_fdl2_2,'q':q_onset_fdl2_2,'wp':wp_onset_fdl2_2})
# fd_onset_cor_2_0, fd_onset_p_2_0 = pearson_corr(sm_onset_fdl2_0, fd_onset_var_df2_0.iloc[:,1:], diff=0,whether_df=0)
# fd_onset_cor_2_1, fd_onset_p_2_1 = pearson_corr(sm_onset_fdl2_1, fd_onset_var_df2_1.iloc[:,1:], diff=0,whether_df=0)
# #fd_onset_cor_2_2, fd_onset_p_2_2 = linear_regression(sm_onset_fdl2_2, fd_onset_var_df2_2, diff=0)
# sd_onset_cor_2_0, sd_onset_p_2_0 = pearson_corr(sm_onset_sdl2_0, sd_onset_var_df2_0.iloc[:,1:], diff=0,whether_df=0)
# sd_onset_cor_2_1, sd_onset_p_2_1 = pearson_corr(sm_onset_sdl2_1, sd_onset_var_df2_0.iloc[:,1:], diff=0,whether_df=0)
# #sd_onset_cor_2_2, sd_onset_p_2_2 = linear_regression(sm_onset_sdl2_2, sd_onset_var_df2_2, diff=0)
# wb_onset = get_val_into_xls([fd_onset_cor_2_0, fd_onset_cor_2_1,sd_onset_cor_2_0, sd_onset_cor_2_1],[fd_onset_p_2_0, fd_onset_p_2_1, sd_onset_p_2_0, sd_onset_p_2_1],[['B1','C1','D1','E1','F1','G1','H1'], ['B2','C2','D2','E2','F2','G2','H2'],['B3','C3','D3','E3','F3','G3','H3'],['B4','C4','D4','E4','F4','G4','H4'],['B5','C5','D5','E5','F5','G5','H5'],['B6','C6','D6','E6','F6','G6','H6']])
# wb_onset.save(r'E:\FD\pic\水文气象要素pic\fsd_onset_param_percentile_delta_线性回归_土壤湿度百分位数和各要素百分位数.xlsx')
# fd_onset_var_sel_20,fd_onset_var_sel_21,fd_onset_var_sel_22 = var_toad(fd_onset_var_df2_0),var_toad(fd_onset_var_df2_1),var_toad(fd_onset_var_df2_2)
# sd_onset_var_sel_20, sd_onset_var_sel_21,sd_onset_var_sel_22 = var_toad(sd_onset_var_df2_0), var_toad(sd_onset_var_df2_1),var_toad(sd_onset_var_df2_2)
# # fd_onset_var_sel_coef_20, fd_onset_var_sel_coef_21, fd_onset_var_sel_coef_22 = toad.selection.get_coef(fd_onset_var_sel_20, target='sm'),toad.selection.get_coef(fd_onset_var_sel_21, target='sm'),toad.selection.get_coef(fd_onset_var_sel_22, target='sm')
# # sd_onset_var_sel_coef_20, sd_onset_var_sel_coef_21, sd_onset_var_sel_coef_22 = toad.selection.get_coef(sd_onset_var_sel_20, target='sm'),toad.selection.get_coef(sd_onset_var_sel_21, target='sm'),toad.selection.get_coef(sd_onset_var_sel_22, target='sm')
# print(fd_onset_var_sel_20.columns)
# print(fd_onset_var_sel_21.columns)
# print(fd_onset_var_sel_22.columns)
# print(sd_onset_var_sel_20.columns)
# print(sd_onset_var_sel_21.columns)
# print(sd_onset_var_sel_22.columns)
#
#
#
# la_f2_0_recoverlengthover1, la_f2_1_recoverlengthover1, la_s2_0_recoverlengthover1, la_s2_1_recoverlengthover1 = deter_has_recoverstage(la_f2_0, fd_event,2), deter_has_recoverstage(la_f2_1, fd_event,2), deter_has_recoverstage(la_s2_0, sd_event,2), deter_has_recoverstage(la_s2_1, sd_event,2)
# sm_recover_fdl2_0, pre_recover_fdl2_0, tem_recover_fdl2_0, w10_recover_fdl2_0, pev_recover_fdl2_0, e_recover_fdl2_0, ssr_recover_fdl2_0, q_recover_fdl2_0, wp_recover_fdl2_0 = event_var(fd_event, la_f2_0, L_per, flag=1, flag1=0, time_func=time_con2)
# sm_recover_sdl2_0, pre_recover_sdl2_0, tem_recover_sdl2_0, w10_recover_sdl2_0, pev_recover_sdl2_0, e_recover_sdl2_0, ssr_recover_sdl2_0, q_recover_sdl2_0, wp_recover_sdl2_0 = event_var(sd_event, la_s2_0, L_per, flag=1, flag1=0, time_func=time_con2)
# sm_recover_fdl2_1, pre_recover_fdl2_1, tem_recover_fdl2_1, w10_recover_fdl2_1, pev_recover_fdl2_1, e_recover_fdl2_1, ssr_recover_fdl2_1, q_recover_fdl2_1, wp_recover_fdl2_1 = event_var(fd_event, la_f2_1, L_per, flag=1, flag1=0, time_func=time_con2)
# sm_recover_sdl2_1, pre_recover_sdl2_1, tem_recover_sdl2_1, w10_recover_sdl2_1, pev_recover_sdl2_1, e_recover_sdl2_1, ssr_recover_sdl2_1, q_recover_sdl2_1, wp_recover_sdl2_1 = event_var(sd_event, la_s2_1, L_per, flag=1, flag1=0, time_func=time_con2)
# print(len(sm_recover_sdl2_1))
# # sm_recover_fdl2_2, pre_recover_fdl2_2, tem_recover_fdl2_2, w10_recover_fdl2_2, pev_recover_fdl2_2, e_recover_fdl2_2, ssr_recover_fdl2_2, q_recover_fdl2_2, wp_recover_fdl2_2 = event_var(fd_event, la_f2_2, L_, flag=1, flag1=0, time_func=time_con2)
# # sm_recover_sdl2_2, pre_recover_sdl2_2, tem_recover_sdl2_2, w10_recover_sdl2_2, pev_recover_sdl2_2, e_recover_sdl2_2, ssr_recover_sdl2_2, q_recover_sdl2_2, wp_recover_sdl2_2 = event_var(sd_event, la_s2_2, L_, flag=1, flag1=0, time_func=time_con2)
# sd_recover_var_df2_0 = pd.DataFrame({'sm':sm_recover_sdl2_0, 'pre':pre_recover_sdl2_0, 'tem':tem_recover_sdl2_0, 'w10':w10_recover_sdl2_0,'e':e_recover_sdl2_0, 'ssr':ssr_recover_sdl2_0,'q':q_recover_sdl2_0, 'wp':wp_recover_sdl2_0})
# fd_recover_var_df2_0 = pd.DataFrame({'sm':sm_recover_fdl2_0, 'pre':pre_recover_fdl2_0,'tem':tem_recover_fdl2_0,'w10':w10_recover_fdl2_0,'e':e_recover_fdl2_0,'ssr':ssr_recover_fdl2_0,'q':q_recover_fdl2_0,'wp':wp_recover_fdl2_0})
# sd_recover_var_df2_1 = pd.DataFrame({'sm':sm_recover_sdl2_1, 'pre':pre_recover_sdl2_1, 'tem':tem_recover_sdl2_1, 'w10':w10_recover_sdl2_1,'e':e_recover_sdl2_1, 'ssr':ssr_recover_sdl2_1,'q':q_recover_sdl2_1, 'wp':wp_recover_sdl2_1})
# fd_recover_var_df2_1 = pd.DataFrame({'sm':sm_recover_fdl2_1, 'pre':pre_recover_fdl2_1,'tem':tem_recover_fdl2_1,'w10':w10_recover_fdl2_1,'e':e_recover_fdl2_1,'ssr':ssr_recover_fdl2_1,'q':q_recover_fdl2_1,'wp':wp_recover_fdl2_1})
# # sd_recover_var_df2_2 = pd.DataFrame({'sm':sm_recover_sdl2_2, 'pre':pre_recover_sdl2_2, 'tem':tem_recover_sdl2_2, 'w10':w10_recover_sdl2_2,'e':e_recover_sdl2_2, 'ssr':ssr_recover_sdl2_2,'q':q_recover_sdl2_2, 'wp':wp_recover_sdl2_2})
# # fd_recover_var_df2_2 = pd.DataFrame({'sm':sm_recover_fdl2_2, 'pre':pre_recover_fdl2_2,'tem':tem_recover_fdl2_2,'w10':w10_recover_fdl2_2,'e':e_recover_fdl2_2,'ssr':ssr_recover_fdl2_2,'q':q_recover_fdl2_2,'wp':wp_recover_fdl2_2})
# # la_f2_0_hasrecover, la_f2_1_hasrecover, la_s2_0_hasrecover, la_s2_1_hasrecover = deter_has_recoverstage(la_f2_0, fd_event), deter_has_recoverstage(la_f2_1, fd_event), deter_has_recoverstage(la_s2_0, sd_event), deter_has_recoverstage(la_s2_1, sd_event)
# # t_fd_2_0_hasrecover, i_fd_2_0_hasrecover, a_fd_2_0_hasrecover, imax_fd_2_0_hasrecover = cal_character(la_f2_0_hasrecover, fd_event)
# # t_fd_2_1_hasrecover, i_fd_2_1_hasrecover, a_fd_2_1_hasrecover, imax_fd_2_1_hasrecover = cal_character(la_f2_1_hasrecover, fd_event)
# # t_sd_2_0_hasrecover, i_sd_2_0_hasrecover, a_sd_2_0_hasrecover, imax_sd_2_0_hasrecover = cal_character(la_s2_0_hasrecover, sd_event)
# # t_sd_2_1_hasrecover, i_sd_2_1_hasrecover, a_sd_2_1_hasrecover, imax_sd_2_1_hasrecover = cal_character(la_s2_1_hasrecover, sd_event)
# fd_recover_cor_2_0, fd_recover_p_2_0 = pearson_corr(fd_recover_var_diff_arr2_0[:,0], fd_recover_var_diff_arr2_0[:,1:], diff=0,whether_df=1)
# fd_recover_cor_2_1, fd_recover_p_2_1 = pearson_corr(fd_recover_var_diff_arr2_1[:,0], fd_recover_var_diff_arr2_1[:,1:], diff=0,whether_df=1)
# #fd_recover_cor_2_2, fd_recover_p_2_2 = linear_regression(sm_recover_fdl2_2, fd_recover_var_df2_2, diff=0)
# sd_recover_cor_2_0, sd_recover_p_2_0 = pearson_corr(sd_recover_var_diff_arr2_0[:,0], sd_recover_var_diff_arr2_0[:,1:], diff=0,whether_df=1)
# sd_recover_cor_2_1, sd_recover_p_2_1 = pearson_corr(sd_recover_var_diff_arr2_1[:,0], sd_recover_var_diff_arr2_1[:,1:], diff=0,whether_df=10)
# #sd_recover_cor_2_2, sd_recover_p_2_2 = linear_regression(sm_recover_sdl2_2, sd_recover_var_df2_2, diff=0)
# wb_recover = get_val_into_xls([fd_recover_cor_2_0, fd_recover_cor_2_1, sd_recover_cor_2_0, sd_recover_cor_2_1],[fd_recover_p_2_0, fd_recover_p_2_1, sd_recover_p_2_0, sd_recover_p_2_1],[['B1','C1','D1','E1','F1','G1','H1'], ['B2','C2','D2','E2','F2','G2','H2'],['B3','C3','D3','E3','F3','G3','H3'],['B4','C4','D4','E4','F4','G4','H4'],['B5','C5','D5','E5','F5','G5','H5'],['B6','C6','D6','E6','F6','G6','H6']])
# wb_recover.save(r'E:\FD\pic\水文气象要素pic\fsd_recover_param_percentile_delta_线性回归_土壤湿度百分位数和各要素百分位数.xlsx')
# fd_recover_var_sel_20,fd_recover_var_sel_21,fd_recover_var_sel_22 = var_toad(fd_recover_var_df2_0),var_toad(fd_recover_var_df2_1),var_toad(fd_recover_var_df2_2)
# sd_recover_var_sel_20, sd_recover_var_sel_21,sd_recover_var_sel_22 = var_toad(sd_recover_var_df2_0), var_toad(sd_recover_var_df2_1),var_toad(sd_recover_var_df2_1)
# # fd_recover_var_sel_coef_20, fd_recover_var_sel_coef_21, fd_recover_var_sel_coef_22 = toad.selection.get_coef(fd_recover_var_sel_20, target='sm'),toad.selection.get_coef(fd_recover_var_sel_21, target='sm'),toad.selection.get_coef(fd_recover_var_sel_22, target='sm')
# # sd_recover_var_sel_coef_20, sd_recover_var_sel_coef_21, sd_recover_var_sel_coef_22 = toad.selection.get_coef(sd_recover_var_sel_20, target='sm'),toad.selection.get_coef(sd_recover_var_sel_21, target='sm'),toad.selection.get_coef(sd_recover_var_sel_22, target='sm')
# print(fd_recover_var_sel_20.columns)
# print(fd_recover_var_sel_21.columns)
# print(fd_recover_var_sel_22.columns)
# print(sd_recover_var_sel_20.columns)
# print(sd_recover_var_sel_21.columns)
# print(sd_recover_var_sel_22.columns)



#la_f2_0_hasrecover, la_f2_1_hasrecover,la_f2_2_hasrecover, la_s2_0_hasrecover, la_s2_1_hasrecover, la_s2_2_hasrecover = deter_has_recoverstage(la_f2_0, fd_event), deter_has_recoverstage(la_f2_1, fd_event), deter_has_recoverstage(la_f2_2, fd_event), deter_has_recoverstage(la_s2_0, sd_event), deter_has_recoverstage(la_s2_1, sd_event), deter_has_recoverstage(la_s2_2, sd_event)
la_f2_0_hasrecover, la_f2_1_hasrecover,la_s2_0_hasrecover, la_s2_1_hasrecover = deter_has_recoverstage(la_f2_0, fd_event,1, sm_ds=sm_per['sm'].values, dought_type=1), deter_has_recoverstage(la_f2_1, fd_event,1, sm_ds=sm_per['sm'].values, dought_type=1), deter_has_recoverstage(la_s2_0, sd_event,1,sm_ds=sm_per['sm'].values, dought_type=0), deter_has_recoverstage(la_s2_1, sd_event,1, sm_ds=sm_per['sm'].values, dought_type=0)
print(len(la_f2_0_hasrecover))
print(len(sm_recover_fdl2_0_1))

sm_hasrecover_onset_fdl2_0_1, pre_hasrecover_onset_fdl2_0_1, tem_hasrecover_onset_fdl2_0_1, w10_hasrecover_onset_fdl2_0_1, pev_hasrecover_onset_fdl2_0_1, e_hasrecover_onset_fdl2_0_1, ssr_hasrecover_onset_fdl2_0_1, q_hasrecover_onset_fdl2_0_1, wp_hasrecover_onset_fdl2_0_1 = event_var(fd_event, la_f2_0_hasrecover, L_per, flag=2, flag1=0, time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=1)
sm_fd_recover_onset_vardiff_20, sm_fd_onset_early_vardiff_20 = np.array(sm_recover_fdl2_0_1) - np.array(sm_hasrecover_onset_fdl2_0_1), np.array(sm_onset_fdl2_0_1) - np.array(sm_early_fdl2_0_1)
pre_fd_recover_onset_vardiff_20, pre_fd_onset_early_vardiff_20 = np.array(pre_recover_fdl2_0_1) - np.array(pre_hasrecover_onset_fdl2_0_1), np.array(pre_onset_fdl2_0_1) - np.array(pre_early_fdl2_0_1)
tem_fd_recover_onset_vardiff_20, tem_fd_onset_early_vardiff_20 = np.array(tem_recover_fdl2_0_1) - np.array(tem_hasrecover_onset_fdl2_0_1), np.array(tem_onset_fdl2_0_1) - np.array(tem_early_fdl2_0_1)
w10_fd_recover_onset_vardiff_20, w10_fd_onset_early_vardiff_20 = np.array(w10_recover_fdl2_0_1) - np.array(w10_hasrecover_onset_fdl2_0_1), np.array(w10_onset_fdl2_0_1) - np.array(w10_early_fdl2_0_1)
e_fd_recover_onset_vardiff_20, e_fd_onset_early_vardiff_20 = np.array(e_recover_fdl2_0_1) - np.array(e_hasrecover_onset_fdl2_0_1), np.array(e_onset_fdl2_0_1) - np.array(e_early_fdl2_0_1)
ssr_fd_recover_onset_vardiff_20, ssr_fd_onset_early_vardiff_20 = np.array(ssr_recover_fdl2_0_1) - np.array(ssr_hasrecover_onset_fdl2_0_1), np.array(ssr_onset_fdl2_0_1) - np.array(ssr_early_fdl2_0_1)
q_fd_recover_onset_vardiff_20, q_fd_onset_early_vardiff_20 = np.array(q_recover_fdl2_0_1) - np.array(q_hasrecover_onset_fdl2_0_1), np.array(q_onset_fdl2_0_1) - np.array(q_early_fdl2_0_1)
wp_fd_recover_onset_vardiff_20, wp_fd_onset_early_vardiff_20 = np.array(wp_recover_fdl2_0_1) - np.array(wp_hasrecover_onset_fdl2_0_1), np.array(wp_onset_fdl2_0_1) - np.array(wp_early_fdl2_0_1)
fd_recover_onset_vardiff_arr_20, fd_onset_early_vardiff_arr_20 = np.column_stack([sm_fd_recover_onset_vardiff_20,pre_fd_recover_onset_vardiff_20,tem_fd_recover_onset_vardiff_20,w10_fd_recover_onset_vardiff_20,e_fd_recover_onset_vardiff_20,ssr_fd_recover_onset_vardiff_20,q_fd_recover_onset_vardiff_20,wp_fd_recover_onset_vardiff_20]), \
                           np.column_stack([sm_fd_onset_early_vardiff_20,pre_fd_onset_early_vardiff_20,tem_fd_onset_early_vardiff_20,w10_fd_onset_early_vardiff_20,e_fd_onset_early_vardiff_20,ssr_fd_onset_early_vardiff_20,q_fd_onset_early_vardiff_20,wp_fd_onset_early_vardiff_20])


sm_hasrecover_onset_fdl2_1_1, pre_hasrecover_onset_fdl2_1_1, tem_hasrecover_onset_fdl2_1_1, w10_hasrecover_onset_fdl2_1_1, pev_hasrecover_onset_fdl2_1_1, e_hasrecover_onset_fdl2_1_1, ssr_hasrecover_onset_fdl2_1_1, q_hasrecover_onset_fdl2_1_1, wp_hasrecover_onset_fdl2_1_1 = event_var(fd_event, la_f2_1_hasrecover, L_per, flag=2, flag1=0, time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=1)
sm_fd_recover_onset_vardiff_21, sm_fd_onset_early_vardiff_21 = np.array(sm_recover_fdl2_1_1) - np.array(sm_hasrecover_onset_fdl2_1_1), np.array(sm_onset_fdl2_1_1) - np.array(sm_early_fdl2_1_1)
pre_fd_recover_onset_vardiff_21, pre_fd_onset_early_vardiff_21 = np.array(pre_recover_fdl2_1_1) - np.array(pre_hasrecover_onset_fdl2_1_1), np.array(pre_onset_fdl2_1_1) - np.array(pre_early_fdl2_1_1)
tem_fd_recover_onset_vardiff_21, tem_fd_onset_early_vardiff_21 = np.array(tem_recover_fdl2_1_1) - np.array(tem_hasrecover_onset_fdl2_1_1), np.array(tem_onset_fdl2_1_1) - np.array(tem_early_fdl2_1_1)
w10_fd_recover_onset_vardiff_21, w10_fd_onset_early_vardiff_21 = np.array(w10_recover_fdl2_1_1) - np.array(w10_hasrecover_onset_fdl2_1_1), np.array(w10_onset_fdl2_1_1) - np.array(w10_early_fdl2_1_1)
e_fd_recover_onset_vardiff_21, e_fd_onset_early_vardiff_21 = np.array(e_recover_fdl2_1_1) - np.array(e_hasrecover_onset_fdl2_1_1), np.array(e_onset_fdl2_1_1) - np.array(e_early_fdl2_1_1)
ssr_fd_recover_onset_vardiff_21, ssr_fd_onset_early_vardiff_21 = np.array(ssr_recover_fdl2_1_1) - np.array(ssr_hasrecover_onset_fdl2_1_1), np.array(ssr_onset_fdl2_1_1) - np.array(ssr_early_fdl2_1_1)
q_fd_recover_onset_vardiff_21, q_fd_onset_early_vardiff_21 = np.array(q_recover_fdl2_1_1) - np.array(q_hasrecover_onset_fdl2_1_1), np.array(q_onset_fdl2_1_1) - np.array(q_early_fdl2_1_1)
wp_fd_recover_onset_vardiff_21, wp_fd_onset_early_vardiff_21 = np.array(wp_recover_fdl2_1_1) - np.array(wp_hasrecover_onset_fdl2_1_1), np.array(wp_onset_fdl2_1_1) - np.array(wp_early_fdl2_1_1)
fd_recover_onset_vardiff_arr_21, fd_onset_early_vardiff_arr_21 = np.column_stack([sm_fd_recover_onset_vardiff_21,pre_fd_recover_onset_vardiff_21,tem_fd_recover_onset_vardiff_21,w10_fd_recover_onset_vardiff_21,e_fd_recover_onset_vardiff_21,ssr_fd_recover_onset_vardiff_21,q_fd_recover_onset_vardiff_21,wp_fd_recover_onset_vardiff_21]), \
                           np.column_stack([sm_fd_onset_early_vardiff_21,pre_fd_onset_early_vardiff_21,tem_fd_onset_early_vardiff_21,w10_fd_onset_early_vardiff_21,e_fd_onset_early_vardiff_21,ssr_fd_onset_early_vardiff_21,q_fd_onset_early_vardiff_21,wp_fd_onset_early_vardiff_21])

# sm_hasrecover_onset_fdl2_1_2, pre_hasrecover_onset_fdl2_1_2, tem_hasrecover_onset_fdl2_1_2, w10_hasrecover_onset_fdl2_1_2, pev_hasrecover_onset_fdl2_1_2, e_hasrecover_onset_fdl2_1_2, ssr_hasrecover_onset_fdl2_1_2, q_hasrecover_onset_fdl2_1_2, wp_hasrecover_onset_fdl2_1_2 = event_var(fd_event, la_f2_2_hasrecover, L_per, flag=2, flag1=0, time_func=time_con1)
# sm_fd_recover_onset_vardiff_22, sm_fd_onset_early_vardiff_22 = np.array(sm_recover_fdl2_1_2) - np.array(sm_hasrecover_onset_fdl2_1_2), np.array(sm_onset_fdl2_1_2) - np.array(sm_early_fdl2_1_2)
# pre_fd_recover_onset_vardiff_22, pre_fd_onset_early_vardiff_22 = np.array(pre_recover_fdl2_1_2) - np.array(pre_hasrecover_onset_fdl2_1_2), np.array(pre_onset_fdl2_1_2) - np.array(pre_early_fdl2_1_2)
# tem_fd_recover_onset_vardiff_22, tem_fd_onset_early_vardiff_22 = np.array(tem_recover_fdl2_1_2) - np.array(tem_hasrecover_onset_fdl2_1_2), np.array(tem_onset_fdl2_1_2) - np.array(tem_early_fdl2_1_2)
# w10_fd_recover_onset_vardiff_22, w10_fd_onset_early_vardiff_22 = np.array(w10_recover_fdl2_1_2) - np.array(w10_hasrecover_onset_fdl2_1_2), np.array(w10_onset_fdl2_1_2) - np.array(w10_early_fdl2_1_2)
# e_fd_recover_onset_vardiff_22, e_fd_onset_early_vardiff_22 = np.array(e_recover_fdl2_1_2) - np.array(e_hasrecover_onset_fdl2_1_2), np.array(e_onset_fdl2_1_2) - np.array(e_early_fdl2_1_2)
# ssr_fd_recover_onset_vardiff_22, ssr_fd_onset_early_vardiff_22 = np.array(ssr_recover_fdl2_1_2) - np.array(ssr_hasrecover_onset_fdl2_1_2), np.array(ssr_onset_fdl2_1_2) - np.array(ssr_early_fdl2_1_2)
# q_fd_recover_onset_vardiff_22, q_fd_onset_early_vardiff_22 = np.array(q_recover_fdl2_1_2) - np.array(q_hasrecover_onset_fdl2_1_2), np.array(q_onset_fdl2_1_2) - np.array(q_early_fdl2_1_2)
# wp_fd_recover_onset_vardiff_22, wp_fd_onset_early_vardiff_22 = np.array(wp_recover_fdl2_1_2) - np.array(wp_hasrecover_onset_fdl2_1_2), np.array(wp_onset_fdl2_1_2) - np.array(wp_early_fdl2_1_2)
# fd_recover_onset_vardiff_arr_22, fd_onset_early_vardiff_arr_22 = np.column_stack([sm_fd_recover_onset_vardiff_22,pre_fd_recover_onset_vardiff_22,tem_fd_recover_onset_vardiff_22,w10_fd_recover_onset_vardiff_22,e_fd_recover_onset_vardiff_22,ssr_fd_recover_onset_vardiff_22,q_fd_recover_onset_vardiff_22,wp_fd_recover_onset_vardiff_22]), \
#                            np.column_stack([sm_fd_onset_early_vardiff_22,pre_fd_onset_early_vardiff_22,tem_fd_onset_early_vardiff_22,w10_fd_onset_early_vardiff_22,e_fd_onset_early_vardiff_22,ssr_fd_onset_early_vardiff_22,q_fd_onset_early_vardiff_22,wp_fd_onset_early_vardiff_22])


sm_hasrecover_onset_sdl2_0_1, pre_hasrecover_onset_sdl2_0_1, tem_hasrecover_onset_sdl2_0_1, w10_hasrecover_onset_sdl2_0_1, pev_hasrecover_onset_sdl2_0_1, e_hasrecover_onset_sdl2_0_1, ssr_hasrecover_onset_sdl2_0_1, q_hasrecover_onset_sdl2_0_1, wp_hasrecover_onset_sdl2_0_1 = event_var(sd_event, la_s2_0_hasrecover, L_per, flag=2, flag1=0, time_func=time_con1, sm_ds=sm_per['sm'].values, dought_type=0)
sm_sd_recover_onset_vardiff_20, sm_sd_onset_early_vardiff_20 = np.array(sm_recover_sdl2_0_1) - np.array(sm_hasrecover_onset_sdl2_0_1), np.array(sm_onset_sdl2_0_1) - np.array(sm_early_sdl2_0_1)
pre_sd_recover_onset_vardiff_20, pre_sd_onset_early_vardiff_20 = np.array(pre_recover_sdl2_0_1) - np.array(pre_hasrecover_onset_sdl2_0_1), np.array(pre_onset_sdl2_0_1) - np.array(pre_early_sdl2_0_1)
tem_sd_recover_onset_vardiff_20, tem_sd_onset_early_vardiff_20 = np.array(tem_recover_sdl2_0_1) - np.array(tem_hasrecover_onset_sdl2_0_1), np.array(tem_onset_sdl2_0_1) - np.array(tem_early_sdl2_0_1)
w10_sd_recover_onset_vardiff_20, w10_sd_onset_early_vardiff_20 = np.array(w10_recover_sdl2_0_1) - np.array(w10_hasrecover_onset_sdl2_0_1), np.array(w10_onset_sdl2_0_1) - np.array(w10_early_sdl2_0_1)
e_sd_recover_onset_vardiff_20, e_sd_onset_early_vardiff_20 = np.array(e_recover_sdl2_0_1) - np.array(e_hasrecover_onset_sdl2_0_1), np.array(e_onset_sdl2_0_1) - np.array(e_early_sdl2_0_1)
ssr_sd_recover_onset_vardiff_20, ssr_sd_onset_early_vardiff_20 = np.array(ssr_recover_sdl2_0_1) - np.array(ssr_hasrecover_onset_sdl2_0_1), np.array(ssr_onset_sdl2_0_1) - np.array(ssr_early_sdl2_0_1)
q_sd_recover_onset_vardiff_20, q_sd_onset_early_vardiff_20 = np.array(q_recover_sdl2_0_1) - np.array(q_hasrecover_onset_sdl2_0_1), np.array(q_onset_sdl2_0_1) - np.array(q_early_sdl2_0_1)
wp_sd_recover_onset_vardiff_20, wp_sd_onset_early_vardiff_20 = np.array(wp_recover_sdl2_0_1) - np.array(wp_hasrecover_onset_sdl2_0_1), np.array(wp_onset_sdl2_0_1) - np.array(wp_early_sdl2_0_1)
sd_recover_onset_vardiff_arr_20, sd_onset_early_vardiff_arr_20 = np.column_stack([sm_sd_recover_onset_vardiff_20, pre_sd_recover_onset_vardiff_20, tem_sd_recover_onset_vardiff_20, w10_sd_recover_onset_vardiff_20,e_sd_recover_onset_vardiff_20, ssr_sd_recover_onset_vardiff_20, q_sd_recover_onset_vardiff_20, wp_sd_recover_onset_vardiff_20]), \
                           np.column_stack([sm_sd_onset_early_vardiff_20,pre_sd_onset_early_vardiff_20,tem_sd_onset_early_vardiff_20, w10_sd_onset_early_vardiff_20,e_sd_onset_early_vardiff_20, ssr_sd_onset_early_vardiff_20, q_sd_onset_early_vardiff_20, wp_sd_onset_early_vardiff_20])

sm_hasrecover_onset_sdl2_1_1, pre_hasrecover_onset_sdl2_1_1, tem_hasrecover_onset_sdl2_1_1, w10_hasrecover_onset_sdl2_1_1, pev_hasrecover_onset_sdl2_1_1, e_hasrecover_onset_sdl2_1_1, ssr_hasrecover_onset_sdl2_1_1, q_hasrecover_onset_sdl2_1_1, wp_hasrecover_onset_sdl2_1_1 = event_var(sd_event, la_s2_1_hasrecover, L_per, flag=2, flag1=0, time_func=time_con1,sm_ds=sm_per['sm'].values, dought_type=0)
sm_sd_recover_onset_vardiff_21, sm_sd_onset_early_vardiff_21 = np.array(sm_recover_sdl2_1_1) - np.array(sm_hasrecover_onset_sdl2_1_1), np.array(sm_onset_sdl2_1_1) - np.array(sm_early_sdl2_1_1)
pre_sd_recover_onset_vardiff_21, pre_sd_onset_early_vardiff_21 = np.array(pre_recover_sdl2_1_1) - np.array(pre_hasrecover_onset_sdl2_1_1), np.array(pre_onset_sdl2_1_1) - np.array(pre_early_sdl2_1_1)
tem_sd_recover_onset_vardiff_21, tem_sd_onset_early_vardiff_21 = np.array(tem_recover_sdl2_1_1) - np.array(tem_hasrecover_onset_sdl2_1_1), np.array(tem_onset_sdl2_1_1) - np.array(tem_early_sdl2_1_1)
w10_sd_recover_onset_vardiff_21, w10_sd_onset_early_vardiff_21 = np.array(w10_recover_sdl2_1_1) - np.array(w10_hasrecover_onset_sdl2_1_1), np.array(w10_onset_sdl2_1_1) - np.array(w10_early_sdl2_1_1)
e_sd_recover_onset_vardiff_21, e_sd_onset_early_vardiff_21 = np.array(e_recover_sdl2_1_1) - np.array(e_hasrecover_onset_sdl2_1_1), np.array(e_onset_sdl2_1_1) - np.array(e_early_sdl2_1_1)
ssr_sd_recover_onset_vardiff_21, ssr_sd_onset_early_vardiff_21 = np.array(ssr_recover_sdl2_1_1) - np.array(ssr_hasrecover_onset_sdl2_1_1), np.array(ssr_onset_sdl2_1_1) - np.array(ssr_early_sdl2_1_1)
q_sd_recover_onset_vardiff_21, q_sd_onset_early_vardiff_21 = np.array(q_recover_sdl2_1_1) - np.array(q_hasrecover_onset_sdl2_1_1), np.array(q_onset_sdl2_1_1) - np.array(q_early_sdl2_1_1)
wp_sd_recover_onset_vardiff_21, wp_sd_onset_early_vardiff_21 = np.array(wp_recover_sdl2_1_1) - np.array(wp_hasrecover_onset_sdl2_1_1), np.array(wp_onset_sdl2_1_1) - np.array(wp_early_sdl2_1_1)
sd_recover_onset_vardiff_arr_21, sd_onset_early_vardiff_arr_21 = np.column_stack([sm_sd_recover_onset_vardiff_21,pre_sd_recover_onset_vardiff_21,tem_sd_recover_onset_vardiff_21,w10_sd_recover_onset_vardiff_21,e_sd_recover_onset_vardiff_21,ssr_sd_recover_onset_vardiff_21,q_sd_recover_onset_vardiff_21,wp_sd_recover_onset_vardiff_21]), \
                           np.column_stack([sm_sd_onset_early_vardiff_21,pre_sd_onset_early_vardiff_21,tem_sd_onset_early_vardiff_21,w10_sd_onset_early_vardiff_21,e_sd_onset_early_vardiff_21,ssr_sd_onset_early_vardiff_21,q_sd_onset_early_vardiff_21,wp_sd_onset_early_vardiff_21])

# sm_hasrecover_onset_sdl2_1_2, pre_hasrecover_onset_sdl2_1_2, tem_hasrecover_onset_sdl2_1_2, w10_hasrecover_onset_sdl2_1_2, pev_hasrecover_onset_sdl2_1_2, e_hasrecover_onset_sdl2_1_2, ssr_hasrecover_onset_sdl2_1_2, q_hasrecover_onset_sdl2_1_2, wp_hasrecover_onset_sdl2_1_2 = event_var(sd_event, la_s2_2_hasrecover, L_per, flag=2, flag1=0, time_func=time_con1)
# sm_sd_recover_onset_vardiff_22, sm_sd_onset_early_vardiff_22 = np.array(sm_recover_sdl2_1_2) - np.array(sm_hasrecover_onset_sdl2_1_2), np.array(sm_onset_sdl2_1_2) - np.array(sm_early_sdl2_1_2)
# pre_sd_recover_onset_vardiff_22, pre_sd_onset_early_vardiff_22 = np.array(pre_recover_sdl2_1_2) - np.array(pre_hasrecover_onset_sdl2_1_2), np.array(pre_onset_sdl2_1_2) - np.array(pre_early_sdl2_1_2)
# tem_sd_recover_onset_vardiff_22, tem_sd_onset_early_vardiff_22 = np.array(tem_recover_sdl2_1_2) - np.array(tem_hasrecover_onset_sdl2_1_2), np.array(tem_onset_sdl2_1_2) - np.array(tem_early_sdl2_1_2)
# w10_sd_recover_onset_vardiff_22, w10_sd_onset_early_vardiff_22 = np.array(w10_recover_sdl2_1_2) - np.array(w10_hasrecover_onset_sdl2_1_2), np.array(w10_onset_sdl2_1_2) - np.array(w10_early_sdl2_1_2)
# e_sd_recover_onset_vardiff_22, e_sd_onset_early_vardiff_22 = np.array(e_recover_sdl2_1_2) - np.array(e_hasrecover_onset_sdl2_1_2), np.array(e_onset_sdl2_1_2) - np.array(e_early_sdl2_1_2)
# ssr_sd_recover_onset_vardiff_22, ssr_sd_onset_early_vardiff_22 = np.array(ssr_recover_sdl2_1_2) - np.array(ssr_hasrecover_onset_sdl2_1_2), np.array(ssr_onset_sdl2_1_2) - np.array(ssr_early_sdl2_1_2)
# q_sd_recover_onset_vardiff_22, q_sd_onset_early_vardiff_22 = np.array(q_recover_sdl2_1_2) - np.array(q_hasrecover_onset_sdl2_1_2), np.array(q_onset_sdl2_1_2) - np.array(q_early_sdl2_1_2)
# wp_sd_recover_onset_vardiff_22, wp_sd_onset_early_vardiff_22 = np.array(wp_recover_sdl2_1_2) - np.array(wp_hasrecover_onset_sdl2_1_2), np.array(wp_onset_sdl2_1_2) - np.array(wp_early_sdl2_1_2)
# sd_recover_onset_vardiff_arr_22, sd_onset_early_vardiff_arr_22 = np.column_stack([sm_sd_recover_onset_vardiff_22,pre_sd_recover_onset_vardiff_22,tem_sd_recover_onset_vardiff_22,w10_sd_recover_onset_vardiff_22,e_sd_recover_onset_vardiff_22,ssr_sd_recover_onset_vardiff_22,q_sd_recover_onset_vardiff_22,wp_sd_recover_onset_vardiff_22]), \
#                            np.column_stack([sm_sd_onset_early_vardiff_22,pre_sd_onset_early_vardiff_22,tem_sd_onset_early_vardiff_22,w10_sd_onset_early_vardiff_22,e_sd_onset_early_vardiff_22,ssr_sd_onset_early_vardiff_22,q_sd_onset_early_vardiff_22,wp_sd_onset_early_vardiff_22])



def draw_everyvar_boxplot(arr_l,color_l,pos_l,ax5,label_na,ymax_l,ymin_l,use_realval=0):
    var_namel = ['降水/mm','温度/$^\circ$C','风速/m$\cdot$s$^{-1}$','蒸发/mm','太阳辐射/W$\cdot$m$^{-2}$',]#'降水','温度','风速','蒸发','太阳辐射','可降水量','水汽通量散度'
    title_namel = ['(a)降水', '(b)温度', '(c)风速', '(d)蒸发', '(e)太阳辐射']
    #for indi, arri in enumerate(arr_l):
    if use_realval == 0:
        for ind2 in range(5):
            ri,ci = ind2 // 2, ind2 % 2
            for ind3, arri in enumerate(arr_l):
                ax5[ri, ci].boxplot(arri[:, ind2], positions=[pos_l[ind3]],patch_artist=True, boxprops=dict(facecolor=color_l[0]),widths=0.15, label=label_na)#np.arange(1,8,1)-0.15 patch_artist=True,boxprops=dict(facecolor=color_l[indi]), positions=pos_l[indi],
            ax5[ri, ci].set_title(title_namel[ind2], loc='left', fontsize=14)
            ax5[ri, ci].set_ylabel('相对百分位数/%', fontsize=12)
            ax5[ri, ci].set_yticks(np.arange(-100, 101, 25))
            ax5[ri, ci].set_yticklabels(np.arange(-100, 101, 25), fontsize=12)
            ax5[ri, ci].set_xticks(np.arange(1, 5, 1))
            ax5[ri, ci].set_xticklabels(['高能量型骤旱', '缺水型骤旱', '高能量型缓旱', '缺水型缓旱'], fontsize=12)
    elif use_realval == 1:
        for ind2 in range(5):
            ri,ci = ind2 // 2, ind2 % 2
            max_l, min_l = [], []
            for ind3, arri in enumerate(arr_l):
                ax5[ri, ci].boxplot(arri[:, ind2], positions=[pos_l[ind3]],patch_artist=True, boxprops=dict(facecolor=color_l[0]),widths=0.15)#patch_artist=True, boxprops=dict(facecolor=color_l[ind3]),widths=0.15,positions=[pos_l[indi][ind2]],
                ax5[ri, ci].set_ylabel(var_namel[ind2], fontsize=12)
                ax5[ri, ci].set_title(title_namel[ind2], loc='left', fontsize=14)
                var_max, var_min = np.nanmax(arri[:, ind2]), np.nanmin(arri[:, ind2])
                max_l.append(var_max), min_l.append(var_min)
            var_maxmax, var_minmin = np.nanmax(max_l), np.nanmin(min_l)
            y_max, y_min = int(np.ceil(var_maxmax / 10) * 10), int(np.floor(var_minmin / 10) * 10)
            if y_max >= ymax_l[ind2]:
                ymax_l[ind2] = y_max
            if y_min <= ymin_l[ind2]:
                ymin_l[ind2] = y_min
            if ymax_l[ind2] - ymin_l[ind2] <= 10:
                ax5[ri, ci].set_yticks(np.arange(ymin_l[ind2], ymax_l[ind2] + 1, 2))
                ax5[ri, ci].set_yticklabels(np.arange(ymin_l[ind2], ymax_l[ind2] + 1, 2), fontsize=12)
            elif 10 < ymax_l[ind2] - ymin_l[ind2] <= 50:
                ax5[ri, ci].set_yticks(np.arange(ymin_l[ind2], ymax_l[ind2] + 1, 5))
                ax5[ri, ci].set_yticklabels(np.arange(ymin_l[ind2], ymax_l[ind2] + 1, 5), fontsize=12)
            elif 50 < ymax_l[ind2] - ymin_l[ind2] <= 100:
                ax5[ri, ci].set_yticks(np.arange(ymin_l[ind2], ymax_l[ind2] + 1, 10))
                ax5[ri, ci].set_yticklabels(np.arange(ymin_l[ind2], ymax_l[ind2] + 1, 10), fontsize=12)
            elif 100 < ymax_l[ind2] - ymin_l[ind2]:
                ax5[ri, ci].set_yticks(np.arange(ymin_l[ind2], ymax_l[ind2] + 1, 50))
                ax5[ri, ci].set_yticklabels(np.arange(ymin_l[ind2], ymax_l[ind2] + 1, 50), fontsize=12)
            ax5[ri, ci].set_xticks(np.arange(1,5,1))
            ax5[ri, ci].set_xticklabels(['高能量型骤旱','缺水型骤旱','高能量型缓旱','缺水型缓旱'], fontsize=12)# '降水','温度','风速','蒸发','太阳辐射','可降水量','水汽通量散度'
    return ax5, ymax_l, ymin_l


# draw_simple_boxplot([fd_recover_onset_vardiff_arr_20[:,1:], fd_recover_onset_vardiff_arr_21[:,1:]],['tab:red','lightpink','hotpink'],[list(np.arange(1,8,1)-0.15),list(np.arange(1,8,1)),list(np.arange(1,8,1)+0.15)], '790_fd_var_以蒸发异常分类_recover-onset_0107.jpg',use_realval=0)
# draw_simple_boxplot([fd_onset_early_vardiff_arr_20[:,1:], fd_onset_early_vardiff_arr_21[:,1:]],['tab:red','lightpink','hotpink'],[np.arange(1,8,1)-0.15,list(np.arange(1,8,1)),np.arange(1,8,1)+0.15], '790_fd_var_以蒸发异常分类_onset-early_0107.jpg',use_realval=0)
# draw_simple_boxplot([sd_recover_onset_vardiff_arr_20[:,1:], sd_recover_onset_vardiff_arr_21[:,1:]],['tab:blue','lightskyblue','deepskyblue'],[np.arange(1,8,1)-0.15,list(np.arange(1,8,1)),np.arange(1,8,1)+0.15], '457_sd_var_以蒸发异常分类_recover-onset_0107.jpg',use_realval=0)
# draw_simple_boxplot([sd_onset_early_vardiff_arr_20[:,1:], sd_onset_early_vardiff_arr_21[:,1:]],['tab:blue','lightskyblue','deepskyblue'],[np.arange(1,8,1)-0.15,list(np.arange(1,8,1)),np.arange(1,8,1)+0.15], '457_sd_var_以蒸发异常分类_onset-early_0107.jpg',use_realval=0)

# fig5, ax5 = plt.subplots(3,2,figsize=(10,10))
# ax5[2,1].axis('off')
# ax5, ymax1, ymin1 = draw_everyvar_boxplot([fd_onset_early_vardiff_arr_20[:,1:], fd_onset_early_vardiff_arr_21[:,1:],sd_onset_early_vardiff_arr_20[:,1:], sd_onset_early_vardiff_arr_21[:,1:]],['tab:green'],list(np.arange(1,5,1) - 0.15), ax5,'爆发阶段-前期',[0,0,0,0,0], [0,0,0,0,0],use_realval=0)
# ax5, ymax2, ymin2 = draw_everyvar_boxplot([fd_recover_onset_vardiff_arr_20[:,1:], fd_recover_onset_vardiff_arr_21[:,1:],sd_recover_onset_vardiff_arr_20[:,1:],sd_recover_onset_vardiff_arr_21[:,1:]],['tab:blue'],list(np.arange(1,5,1)+0.15), ax5,'恢复阶段-爆发阶段', ymax1,ymin1,use_realval=0)
# han1 = [Patch(facecolor='tab:green',edgecolor='black'),Patch(facecolor='tab:blue',edgecolor='black')]
# la1 = ['爆发阶段-前期','恢复阶段-爆发阶段']
# fig5.legend(han1, la1, loc='upper center', ncol=3, bbox_to_anchor=(0.5,0.96), fontsize=12)#, markerscale=0.8
# plt.tight_layout(rect=[0, 0, 1, 0.92])
# fig5.savefig(r'D:\yilw\FD\pic\水文气象要素pic\3d_fsd_var_各阶段百分位数差值_0328改变爆发节点.jpg', dpi=300)
# plt.show()

#差值和阶段分布分开
# fig51, ax51 = plt.subplots(1,2,figsize=(10,6))
# ax51[0].boxplot([sm_fd_onset_early_vardiff_20,sm_fd_onset_early_vardiff_21,sm_sd_onset_early_vardiff_20,sm_sd_onset_early_vardiff_21], positions=np.arange(1,5,1), widths=0.3)#patch_artist=True,
# ax51[0].set_xticks(np.arange(1,5,1))
# ax51[0].set_xticklabels(['高能量型骤旱','缺水型骤旱','高能量型缓旱','缺水型缓旱'], fontsize=12)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
# ax51[0].set_ylabel('土壤湿度百分位数/%', fontsize=12)#土壤湿度/$m^3m^{-3}$   土壤湿度百分位数/%
# ax51[0].set_yticks(np.arange(-80, 81, 20))
# ax51[0].set_yticklabels(np.arange(-80, 81, 20), fontsize=12)
# ax51[0].set_title('(a)爆发阶段-前期', fontsize=14,loc='left')
# ax51[1].boxplot([sm_fd_recover_onset_vardiff_20,sm_fd_recover_onset_vardiff_21,sm_sd_recover_onset_vardiff_20,sm_sd_recover_onset_vardiff_21], positions=np.arange(1,5,1), widths=0.3)#patch_artist=True,
# ax51[1].set_xticks(np.arange(1,5,1))
# ax51[1].set_xticklabels(['高能量型骤旱','缺水型骤旱','高能量型缓旱','缺水型缓旱'])# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
# ax51[1].set_ylabel('土壤湿度百分位数/%')#土壤湿度/$m^3m^{-3}$   土壤湿度百分位数/%
# ax51[1].set_yticks(np.arange(-20, 21, 5))
# ax51[1].set_yticklabels(np.arange(-20, 21, 5), fontsize=12)
# ax51[1].set_title('(b)恢复阶段-爆发阶段', fontsize=14,loc='left')
# plt.tight_layout()
# fig51.savefig(r'D:\yilw\FD\pic\水文气象要素pic\各阶段土壤湿度百分位数差值_0328改变爆发节点.jpg', dpi=300)
# plt.show()

#仅高能量型的，两图合并
fig51, ax51 = plt.subplots(6,2,figsize=(16,30))
sm_early_d0 = np.concatenate((np.array(sm_early_fdl2_0_1),np.array(sm_early_sdl2_0_1)))
sm_onset_d0 = np.concatenate((np.array(sm_onset_fdl2_0_1),np.array(sm_onset_sdl2_0_1)))
sm_recover_d0 = np.concatenate((np.array(sm_recover_fdl2_0_1),np.array(sm_recover_sdl2_0_1)))
ax51[0,0].boxplot([sm_early_fdl2_0_1, sm_onset_fdl2_0_1, sm_recover_fdl2_0_1], positions=np.arange(1,4,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[0,0].boxplot([sm_early_sdl2_0_1, sm_onset_sdl2_0_1, sm_recover_sdl2_0_1], positions=np.arange(1,4,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[0,0].set_xticks(np.arange(1,4,1))
ax51[0,0].set_xticklabels(['pre stage','onset stage', 'recover stage'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[0,0].set_yticks(np.arange(0,101,20))
ax51[0,0].set_yticklabels(np.arange(0,101,20), fontsize=14)
ax51[0,0].set_ylabel('sm percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$
ax51[0,0].set_title('(a)sm of every stage', fontsize=16, loc='left')

sm_onset_eraly_d0 = np.concatenate((sm_fd_onset_early_vardiff_20,sm_sd_onset_early_vardiff_20))
sm_recover_onset_d0 = np.concatenate((sm_fd_recover_onset_vardiff_20,sm_sd_recover_onset_vardiff_20))
ax51[0,1].boxplot([sm_fd_onset_early_vardiff_20,sm_fd_recover_onset_vardiff_20], positions=np.arange(1,3,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[0,1].boxplot([sm_sd_onset_early_vardiff_20,sm_sd_recover_onset_vardiff_20], positions=np.arange(1,3,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[0,1].set_xticks(np.arange(1,3,1))
ax51[0,1].set_xticklabels(['onset - pre','recover - onset'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[0,1].set_ylabel('sm percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$   土壤湿度百分位数/%
ax51[0,1].set_yticks(np.arange(-80, 81, 20))
ax51[0,1].set_yticklabels(np.arange(-80, 81, 20), fontsize=14)
ax51[0,1].set_title('(b)sm difference between adjacent stages', fontsize=16,loc='left')

ax51[1,0].boxplot([pre_early_fdl2_0_1, pre_onset_fdl2_0_1, pre_recover_fdl2_0_1], positions=np.arange(1,4,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[1,0].boxplot([pre_early_sdl2_0_1, pre_onset_sdl2_0_1, pre_recover_sdl2_0_1], positions=np.arange(1,4,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[1,0].set_xticks(np.arange(1,4,1))
ax51[1,0].set_xticklabels(['pre stage','onset stage', 'recover stage'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[1,0].set_yticks(np.arange(0,101,20))
ax51[1,0].set_yticklabels(np.arange(0,101,20), fontsize=14)
ax51[1,0].set_ylabel('prcp percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$
ax51[1,0].set_title('(c)prcp of every stage', fontsize=16, loc='left')

ax51[1,1].boxplot([fd_onset_early_vardiff_arr_20[:,1],fd_recover_onset_vardiff_arr_20[:,1]], positions=np.arange(1,3,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[1,1].boxplot([sd_onset_early_vardiff_arr_20[:,1],sd_recover_onset_vardiff_arr_20[:,1]], positions=np.arange(1,3,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[1,1].set_xticks(np.arange(1,3,1))
ax51[1,1].set_xticklabels(['onset - pre','recover - onset'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[1,1].set_ylabel('prcp percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$   土壤湿度百分位数/%
ax51[1,1].set_yticks(np.arange(-100, 101, 20))
ax51[1,1].set_yticklabels(np.arange(-100, 101, 20), fontsize=14)
ax51[1,1].set_title('(d)prcp difference between adjacent stages', fontsize=16,loc='left')

ax51[2,0].boxplot([tem_early_fdl2_0_1, tem_onset_fdl2_0_1, tem_recover_fdl2_0_1], positions=np.arange(1,4,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[2,0].boxplot([tem_early_sdl2_0_1, tem_onset_sdl2_0_1, tem_recover_sdl2_0_1], positions=np.arange(1,4,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[2,0].set_xticks(np.arange(1,4,1))
ax51[2,0].set_xticklabels(['pre stage','onset stage', 'recover stage'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[2,0].set_yticks(np.arange(0,101,20))
ax51[2,0].set_yticklabels(np.arange(0,101,20), fontsize=14)
ax51[2,0].set_ylabel('temp percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$
ax51[2,0].set_title('(e)temp of every stage', fontsize=16, loc='left')

ax51[2,1].boxplot([fd_onset_early_vardiff_arr_20[:,2],fd_recover_onset_vardiff_arr_20[:,2]], positions=np.arange(1,3,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[2,1].boxplot([sd_onset_early_vardiff_arr_20[:,2],sd_recover_onset_vardiff_arr_20[:,2]], positions=np.arange(1,3,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[2,1].set_xticks(np.arange(1,3,1))
ax51[2,1].set_xticklabels(['onset - pre','recover - onset'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[2,1].set_ylabel('temp percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$   土壤湿度百分位数/%
ax51[2,1].set_yticks(np.arange(-100, 101, 20))
ax51[2,1].set_yticklabels(np.arange(-100, 101, 20), fontsize=14)
ax51[2,1].set_title('(f)temp difference between adjacent stages', fontsize=16,loc='left')

ax51[3,0].boxplot([w10_early_fdl2_0_1, w10_onset_fdl2_0_1, w10_recover_fdl2_0_1], positions=np.arange(1,4,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[3,0].boxplot([w10_early_sdl2_0_1, w10_onset_sdl2_0_1, w10_recover_sdl2_0_1], positions=np.arange(1,4,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[3,0].set_xticks(np.arange(1,4,1))
ax51[3,0].set_xticklabels(['pre stage','onset stage', 'recover stage'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[3,0].set_yticks(np.arange(0,101,20))
ax51[3,0].set_yticklabels(np.arange(0,101,20), fontsize=14)
ax51[3,0].set_ylabel('ws percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$
ax51[3,0].set_title('(g)ws of every stage', fontsize=16, loc='left')

ax51[3,1].boxplot([fd_onset_early_vardiff_arr_20[:,3],fd_recover_onset_vardiff_arr_20[:,3]], positions=np.arange(1,3,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[3,1].boxplot([sd_onset_early_vardiff_arr_20[:,3],sd_recover_onset_vardiff_arr_20[:,3]], positions=np.arange(1,3,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[3,1].set_xticks(np.arange(1,3,1))
ax51[3,1].set_xticklabels(['onset - pre','recover - onset'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[3,1].set_ylabel('ws percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$   土壤湿度百分位数/%
ax51[3,1].set_yticks(np.arange(-100, 101, 20))
ax51[3,1].set_yticklabels(np.arange(-100, 101, 20), fontsize=14)
ax51[3,1].set_title('(h)ws difference between adjacent stages', fontsize=16,loc='left')

ax51[4,0].boxplot([e_early_fdl2_0_1, e_onset_fdl2_0_1, e_recover_fdl2_0_1], positions=np.arange(1,4,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[4,0].boxplot([e_early_sdl2_0_1, e_onset_sdl2_0_1, e_recover_sdl2_0_1], positions=np.arange(1,4,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[4,0].set_xticks(np.arange(1,4,1))
ax51[4,0].set_xticklabels(['pre stage','onset stage', 'recover stage'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[4,0].set_yticks(np.arange(0,101,20))
ax51[4,0].set_yticklabels(np.arange(0,101,20), fontsize=14)
ax51[4,0].set_ylabel('et percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$
ax51[4,0].set_title('(i)et of every stage', fontsize=16, loc='left')

ax51[4,1].boxplot([fd_onset_early_vardiff_arr_20[:,4],fd_recover_onset_vardiff_arr_20[:,4]], positions=np.arange(1,3,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[4,1].boxplot([sd_onset_early_vardiff_arr_20[:,4],sd_recover_onset_vardiff_arr_20[:,4]], positions=np.arange(1,3,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[4,1].set_xticks(np.arange(1,3,1))
ax51[4,1].set_xticklabels(['onset - pre','recover - onset'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[4,1].set_ylabel('et percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$   土壤湿度百分位数/%
ax51[4,1].set_yticks(np.arange(-100, 101, 20))
ax51[4,1].set_yticklabels(np.arange(-100, 101, 20), fontsize=14)
ax51[4,1].set_title('(j)et difference between adjacent stages', fontsize=16,loc='left')

ax51[5,0].boxplot([ssr_early_fdl2_0_1, ssr_onset_fdl2_0_1, ssr_recover_fdl2_0_1], positions=np.arange(1,4,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[5,0].boxplot([ssr_early_sdl2_0_1, ssr_onset_sdl2_0_1, ssr_recover_sdl2_0_1], positions=np.arange(1,4,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#label=['high energy flash drought','high energy slow drought'],
ax51[5,0].set_xticks(np.arange(1,4,1))
ax51[5,0].set_xticklabels(['pre stage','onset stage', 'recover stage'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[5,0].set_yticks(np.arange(0,101,20))
ax51[5,0].set_yticklabels(np.arange(0,101,20), fontsize=14)
ax51[5,0].set_ylabel('ssr percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$
ax51[5,0].set_title('(k)ssr of every stage', fontsize=16, loc='left')

ax51[5,1].boxplot([fd_onset_early_vardiff_arr_20[:,5],fd_recover_onset_vardiff_arr_20[:,5]], positions=np.arange(1,3,1)-0.1, boxprops=dict(facecolor='tab:red'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[5,1].boxplot([sd_onset_early_vardiff_arr_20[:,5],sd_recover_onset_vardiff_arr_20[:,5]], positions=np.arange(1,3,1)+0.1, boxprops=dict(facecolor='tab:blue'), widths=0.2,patch_artist=True)#patch_artist=True,
ax51[5,1].set_xticks(np.arange(1,3,1))
ax51[5,1].set_xticklabels(['onset - pre','recover - onset'], fontsize=14)# '风速','蒸发','太阳辐射','可降水量','水汽通量散度'
ax51[5,1].set_ylabel('ssr percentile(%)', fontsize=14)#土壤湿度/$m^3m^{-3}$   土壤湿度百分位数/%
ax51[5,1].set_yticks(np.arange(-100, 101, 20))
ax51[5,1].set_yticklabels(np.arange(-100, 101, 20), fontsize=14)
ax51[5,1].set_title('(l)ssr difference between adjacent stages', fontsize=16,loc='left')

han51 = [Patch(facecolor='tab:red',edgecolor='black'),Patch(facecolor='tab:blue',edgecolor='black')]
la51 = ['flash drought','slow drought']
fig51.legend(han51, la51, loc='upper center', ncol=2, bbox_to_anchor=(0.5,0.97), fontsize=14)#, markerscale=0.8
plt.tight_layout(rect=[0.02,0.02,0.95,0.95])
fig51.savefig(r'D:\yilw\FD\pic_fdessay\土壤及要素湿度演变05312.jpg', dpi=300)
plt.show()



#差值的相关or回归
fd_onset_early_cor_2_0, fd_onset_early_p_2_0 = pearson_corr(fd_onset_early_vardiff_arr_20[:,0], fd_onset_early_vardiff_arr_20[:,1:], whether_df=1)
fd_onset_early_cor_2_1, fd_onset_early_p_2_1 = pearson_corr(fd_onset_early_vardiff_arr_21[:,0], fd_onset_early_vardiff_arr_21[:,1:], whether_df=1)
#fd_early_cor_2_2, fd_early_p_2_2 = pearson_corr(sm_eaarly_fdl2_2, fd_early_var_df2_2, diff=0)
sd_onset_early_cor_2_0, sd_onset_early_p_2_0 = pearson_corr(sd_onset_early_vardiff_arr_20[:,0], sd_onset_early_vardiff_arr_20[:,1:], whether_df=1)
sd_onset_early_cor_2_1, sd_onset_early_p_2_1 = pearson_corr(sd_onset_early_vardiff_arr_21[:,0], sd_onset_early_vardiff_arr_21[:,1:], whether_df=1)
#sd_early_cor_2_2, sd_early_p_2_2 = pearson_corr(sm_eaarly_sdl2_2, sd_early_var_df2_2, diff=0)
wb_onset_early = get_val_into_xls([fd_onset_early_cor_2_0, fd_onset_early_cor_2_1, sd_onset_early_cor_2_0, sd_onset_early_cor_2_1],[fd_onset_early_p_2_0, fd_onset_early_p_2_1, sd_onset_early_p_2_0, sd_onset_early_p_2_1],[['B1','C1','D1','E1','F1','G1','H1'], ['B2','C2','D2','E2','F2','G2','H2'],['B3','C3','D3','E3','F3','G3','H3'],['B4','C4','D4','E4','F4','G4','H4']])
#wb_onset_early.save(r'D:\yilw\FD\pic\水文气象要素pic\fsd_onset_early_percentile_delta_param_相关_土壤湿度和各要素_0328改变爆发节点.xlsx')

fd_recover_onset_cor_2_0, fd_recover_onset_p_2_0 = pearson_corr(fd_recover_onset_vardiff_arr_20[:,0], fd_recover_onset_vardiff_arr_20[:,1:], whether_df=1)
fd_recover_onset_cor_2_1, fd_recover_onset_p_2_1 = pearson_corr(fd_recover_onset_vardiff_arr_21[:,0], fd_recover_onset_vardiff_arr_21[:,1:], whether_df=1)
#fd_early_cor_2_2, fd_early_p_2_2 = pearson_corr(sm_eaarly_fdl2_2, fd_early_var_df2_2, diff=0)
sd_recover_onset_cor_2_0, sd_recover_onset_p_2_0 = pearson_corr(sd_recover_onset_vardiff_arr_20[:,0], sd_recover_onset_vardiff_arr_20[:,1:], whether_df=1)
sd_recover_onset_cor_2_1, sd_recover_onset_p_2_1 = pearson_corr(sd_recover_onset_vardiff_arr_21[:,0], sd_recover_onset_vardiff_arr_21[:,1:], whether_df=1)
#sd_early_cor_2_2, sd_early_p_2_2 = pearson_corr(sm_eaarly_sdl2_2, sd_early_var_df2_2, diff=0)
wb_recover_onset = get_val_into_xls([fd_recover_onset_cor_2_0, fd_recover_onset_cor_2_1, sd_recover_onset_cor_2_0, sd_recover_onset_cor_2_1],[fd_recover_onset_p_2_0, fd_recover_onset_p_2_1, sd_recover_onset_p_2_0, sd_recover_onset_p_2_1],[['B1','C1','D1','E1','F1','G1','H1'], ['B2','C2','D2','E2','F2','G2','H2'],['B3','C3','D3','E3','F3','G3','H3'],['B4','C4','D4','E4','F4','G4','H4']])
#wb_recover_onset.save(r'D:\yilw\FD\pic\水文气象要素pic\fsd_recover_onset_percentile_delta_param_相关_土壤湿度和各要素_0328改变爆发节点.xlsx')



# fig7, ax7 = plt.subplots(1,1,figsize=(5,5))
# #ax7.scatter(sd_onset_early_vardiff_arr_21[:,1], sd_onset_early_vardiff_arr_21[:,0])
# sns.regplot(x=fd_onset_early_vardiff_arr_21[:,5]*(-1),y=fd_onset_early_vardiff_arr_21[:,0]*(-1),ax=ax7,ci=90)
# plt.show()











# variances = np.var(sd_var_arr2_0, axis=0)
# print(variances)
# from sklearn.decomposition import PCA
#
# pca = PCA()
# pca.fit(sd_var_arr2_0)
# explained_variance = pca.explained_variance_ratio_
# print(explained_variance)
# from sklearn.tree import DecisionTreeClassifier
# simple_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
# simple_tree.fit(sd_var_arr2_0, np.array(sm_sdl2_0).reshape(-1,1))
# simple_accuracy = simple_tree.score(sd_var_arr2_0, np.array(sm_sdl2_0).reshape(-1,1))

#手动分类

# cnt1, cnt2 = 0, 0
# for i in range(len(la_f1)):
#     smi = sm_fdl[i]
#     if len(smi) == 1:
#         cnt1 += 1
# for i in range(len(la_s1)):
#     smi = sm_sdl[i]
#     if len(smi) == 1:
#         cnt2 += 1
# print(cnt1, cnt2)

# #要素演变
# ten_pentads = [i for i in range(10)]#'-5','-4','-3','-2','-1','0_0','0_1','+1','+2','+3'
# var_ = ['sm','pre','tem','w10','pev','e','ssr','precitable water','water vapor divergence']
# var_name = ['土壤湿度','降水','温度','风速','潜在蒸发','蒸发','太阳辐射','可降水量','水汽通量散度']
# fd_npi, sd_npi = cal_var_evolution(la_f2_0, fd_event, L_1), cal_var_evolution(la_s2_0, sd_event, L_1)
# print(fd_npi,sd_npi)
# npi_ds = xr.Dataset({'event_var':(['label','ten_pentads','var_'],fd_npi)},coords={'label': la_f2_0,'ten_pentads':ten_pentads,'var_':var_})
# npi_sdds = xr.Dataset({'event_var':(['label','ten_pentads','var_'],sd_npi)},coords={'label': la_s2_0,'ten_pentads':ten_pentads,'var_':var_})
#
# ten_pentad1 = ['-3','','-1','start','','','end','+1','' ,'+3']#'onset_','recover_',
# ten_num = ['(a)','(b)','(c)','(d)','(e)','(f)','(g)','(h)','(i)']
# fig2, ax2 = plt.subplots(4,2,figsize=(12,10),gridspec_kw={'hspace':0.3, 'wspace':0.15})#sharey=True,  sharex=True,
# var_1 = ['sm','pre','tem','w10','e','ssr','precitable water','water vapor divergence']
# var_name_1 = ['土壤湿度','降水','温度','风速','蒸发','太阳辐射','可降水量','水汽通量散度']
# draw_var_evo_boxplot(var_1, npi_ds, npi_sdds, ax2, ten_pentad1, var_name_1, ten_num)
# fig2.savefig(r'D:\FD\pic\水文气象要素pic\fsd_var_evo_每个事件每候一个均值_e反向_一类事件.jpg', dpi=300)
# plt.show()


#rf&partial_corr
# # sd_var_corr_, fd_var_corr_ = sd_var_df.corr(), fd_var_df.corr()
# # print(sd_var_corr_, fd_var_corr_)
# optiaml_rf_params_sd, optimal_rf_score_sd = rf_params_(sd_var_df2_0.iloc[:,1:], np.array(sm_sdl2_0).reshape(-1,1), trials=10)
# print(optiaml_rf_params_sd['n_estimators'])
# rf_sd = RandomForestRegressor(n_estimators=optiaml_rf_params_sd['n_estimators'], max_depth=optiaml_rf_params_sd['max_depth'], min_samples_split=optiaml_rf_params_sd['min_samples_split'], min_samples_leaf=optiaml_rf_params_sd['min_samples_leaf'], max_features=optiaml_rf_params_sd['max_features'], random_state=42)
# rf_sd.fit(sd_var_df2_0.iloc[:,1:], np.array(sm_sdl2_0).reshape(-1,1))
# print(rf_sd.score(sd_var_df2_0.iloc[:,1:], np.array(sm_sdl2_0).reshape(-1,1)))
# rf_sd_importance_ = rf_sd.feature_importances_
# feature_p_sd, import_mean_sd_, import_std_sd_ = permuta_feature(rf_sd, sd_var_df2_0.iloc[:,1:], np.array(sm_sdl2_0).reshape(-1,1))
# explainer_sd = shap.TreeExplainer(rf_sd)
# shap_val_sd = explainer_sd(sd_var_df2_0.iloc[:,1:])#np.mean(np.abs(shap_val_sd.values), axis=0)
# shap.summary_plot(shap_val_sd, sd_var_arr2_0)
# shap.dependence_plot('pre', explainer_sd.shap_values(sd_var_df2_0.iloc[:,1:]),sd_var_df2_0.iloc[:,1:])
# print(explainer_sd.shap_values(sd_var_df2_0.iloc[:,1:]))
#
# optiaml_rf_params_fd, optimal_rf_score_fd =  rf_params_(fd_var_df2_0.iloc[:,1:], np.array(sm_fdl2_0).reshape(-1,1), trials=10)
# print(optiaml_rf_params_fd['n_estimators'])
# rf_fd = RandomForestRegressor(n_estimators=optiaml_rf_params_fd['n_estimators'], max_depth=optiaml_rf_params_fd['max_depth'], min_samples_split=optiaml_rf_params_fd['min_samples_split'], min_samples_leaf=optiaml_rf_params_fd['min_samples_leaf'], max_features=optiaml_rf_params_fd['max_features'], random_state=42)
# rf_fd.fit(fd_var_df2_0.iloc[:,1:], np.array(sm_fdl2_0).reshape(-1,1))
# print(rf_sd.score(fd_var_df2_0.iloc[:,1:], np.array(sm_fdl2_0).reshape(-1,1)))
# rf_fd_importance_ = rf_fd.feature_importances_
# feature_p_fd, import_mean_fd_, import_std_fd_ = permuta_feature(rf_fd, fd_var_df2_0.iloc[:,1:], np.array(sm_fdl2_0).reshape(-1,1))  #计算排列重要性
# explainer_fd = shap.TreeExplainer(rf_fd)
# shap_val_fd = explainer_fd(fd_var_df2_0.iloc[:,1:])
# shap.summary_plot(shap_val_fd, fd_var_arr2_0)#np.mean(np.abs(shap_val_fd.values), axis=0)
# shap.dependence_plot('pre', explainer_fd.shap_values(fd_var_df2_0.iloc[:,1:]),fd_var_df2_0.iloc[:,1:])
# print(explainer_fd.shap_values(fd_var_df2_0.iloc[:,1:]))
#
# var_name_l = ['降水','气温','风速','蒸发', '太阳辐射','可降水量','水汽通量散度']#['降水','气温','风速','蒸发', '太阳辐射','可降水量','水汽通量散度']
# gig2, ax2 = plt.subplots(1,1, figsize=(6,6))
# draw_var_importance(var_name_l, rf_fd_importance_, rf_sd_importance_, ax2, ['lightpink', 'lightskyblue'], 0.5, '水文气象要素','要素重要性','干旱','骤旱','缓旱', model_=1)
# # rf_importance_combined_ = np.concatenate([rf_fd_importance_, rf_sd_importance_])
# # ax2.set_yticks(np.linspace(0, np.ceil(np.max(rf_importance_combined_)*10)/10, 6))
# # ax2.set_yticklabels(ax2.get_yticklabels(), fontsize=8)
# plt.tight_layout()
# #gig2.savefig(r'D:\FD\pic\水文气象要素pic\生长季其它要素相对百分位数与土壤湿度_RF_特征重要性_每个事件每候一个均值_格点全在中东部_e反向.jpg', dpi=300)#e*(-1)
# plt.show()

# fd_partial_corr_, fd_p_val_, sd_partial_corr_, sd_p_val_ = [], [], [], []
# for ci in fd_var_df.columns[1:]:
#     if ci not in  ['pev']:
#         partial_cor_ = pg.partial_corr(data=fd_var_df, x=ci, y='sm', covar=[ci2 for ci2 in fd_var_df.columns[1:] if ci2 != ci])
#         #print(partial_cor_, partial_cor_['r'].values, partial_cor_['p-val'].values)
#         fd_p_val_.append(partial_cor_['p-val'].values[0]), fd_partial_corr_.append(partial_cor_['r'].values[0])
# for ci in sd_var_df.columns[1:]:
#     if ci not in  ['pev']:
#         partial_cor_ = pg.partial_corr(data=sd_var_df, x=ci, y='sm', covar=[ci2 for ci2 in sd_var_df.columns[1:] if ci2 != ci])
#         #print(partial_cor_, partial_cor_['r'].values, partial_cor_['p-val'].values)
#         sd_p_val_.append(partial_cor_['p-val'].values[0]), sd_partial_corr_.append(partial_cor_['r'].values[0])
#
# # fd_p_var_, fd_partialcorr_var_ = [[]*7], [[]*7]
# # for indi, li in enumerate(la_f1):
# #     smi, prei, temi, w10i, pevi, ei, ssri, qi, wpi = sm_fdl[indi], pre_fdl[indi], tem_fdl[indi], w10_fdl[indi], pev_fdl[indi], e_fdl[indi], ssr_fdl[indi], q_fdl[indi], wp_fdl[indi]
# #     fd_var_dfi_ = pd.DataFrame({'sm':smi, 'pre':prei,'tem':temi,'w10':w10i,'e':ei,'ssr':ssri,'q':qi,'wp':wpi})
# #     print(fd_var_dfi_)
# #     for indi2, ci in enumerate(fd_var_dfi_.columns[1:]):
# #         print(ci)
# #         partial_cor_ = pg.partial_corr(data=fd_var_dfi_, x=ci, y='sm', covar=[ci2 for ci2 in fd_var_dfi_.columns[1:] if ci2 != ci])
# #         print(partial_cor_, partial_cor_['r'].values, partial_cor_['p-val'].values)
# #         fd_p_var_[indi2].append(partial_cor_['p-val'].values[0]), fd_partialcorr_var_[indi2].append(partial_cor_['r'].values[0])
# #
# # sd_p_var_, sd_partialcorr_var_ = [[]*7], [[]*7]
# # for indi, li in enumerate(la_s1):
# #     smi, prei, temi, w10i, pevi, ei, ssri, qi, wpi = sm_sdl[indi], pre_sdl[indi], tem_sdl[indi], w10_sdl[indi], pev_sdl[indi], e_sdl[indi], ssr_sdl[indi], q_sdl[indi], wp_sdl[indi]
# #     sd_var_dfi_ = pd.DataFrame({'sm':smi, 'pre':prei,'tem':temi,'w10':w10i,'e':ei,'ssr':ssri,'q':qi,'wp':wpi})
# #     for indi2, ci in enumerate(sd_var_dfi_.columns[1:]):
# #         partial_cor_ = pg.partial_corr(data=sd_var_dfi_, x=ci, y='sm', covar=[ci2 for ci2 in sd_var_dfi_.columns[1:] if ci2 != ci])
# #         #print(partial_cor_, partial_cor_['r'].values, partial_cor_['p-val'].values)
# #         sd_p_var_[indi2].append(partial_cor_['p-val'].values[0]), sd_partialcorr_var_[indi2].append(partial_cor_['r'].values[0])
#
# #print(fd_partial_corr_, sd_partial_corr_)
# fig1, ax1 = plt.subplots(1,1, figsize=(6,6))
# var_name_l = ['降水','气温','风速','蒸发','太阳辐射','可降水量', '水汽通量散度']#['降水','气温','风速','蒸发','太阳辐射','可降水量', '水汽通量散度']
# draw_var_importance(var_name_l, fd_partial_corr_, sd_partial_corr_, ax1, ['lightpink', 'lightskyblue'], 0.5,'水文气象要素','偏相关系数','干旱','骤旱','缓旱',model_=2, p_l1=fd_p_val_, p_l2=sd_p_val_, name4='P值')
# fig1.savefig(r'D:\FD\pic\水文气象要素pic\fsd_growing_per_vs_smpercentile偏相关_每个事件每候一个格点_格点全在中东部_e反向_仅爆发阶段.jpg', dpi=300)
# plt.show()


# #看累积结果
# fd_partialcorr_arr_, fd_p_arr_, sd_partialcorr_arr_, sd_p_arr_ = np.zeros((7,10)), np.zeros((7,10)), np.zeros((7,10)), np.zeros((7,10))
# fd_importance_arr_, sd_importance_arr_ = np.zeros((7,10)), np.zeros((7,10))
# for ti in range(1, 11):
#     sm_accu_, _, _ = calc_accumalative_(sm_, ti, 'sm', 'year',method_=1)
#     pre_accu_, _, _ = calc_accumalative_(pre_, ti, 'tp','yr', method_=1)
#     pev_accu_, _, _ = calc_accumalative_(pev_, ti, 'pev_new','yr', method_=1)
#     e_accu_, _, _ = calc_accumalative_(e_, ti, 'e_new','yr', method_=1)
#     ssr_accu_, _, _ = calc_accumalative_(ssr_, ti, 'ssr','yr', method_=1)
#     wn_accu_, _, _ = calc_accumalative_(w10_, ti, 'wind10_speed','yr', method_=1)
#     q_accu_, _, _ = calc_accumalative_(q_, ti, 'q', 'yr',method_=1)
#     tem_accu_, _, _ = calc_accumalative_(tem_, ti, 't2m','yr', method_=1)
#     wp_accu_, _, _ = calc_accumalative_(wp_, ti, 'wp','yr', method_=1)
#
#     L_accu_ = [sm_accu_['sm'].values,pre_accu_['tp'].values,tem_accu_['t2m'].values,wn_accu_['wind10_speed'].values,pev_accu_['pev_new'].values,e_accu_['e_new'].values,ssr_accu_['ssr'].values,q_accu_['q'].values, wp_accu_['wp'].values]
#
#     sm_fdl, pre_fdl, tem_fdl, w10_fdl, pev_fdl, e_fdl, ssr_fdl, q_fdl, wp_fdl = event_var(fd_event, la_f1, L_accu_, flag=1)
#     sm_sdl, pre_sdl, tem_sdl, w10_sdl, pev_sdl, e_sdl, ssr_sdl, q_sdl, wp_sdl = event_var(sd_event, la_s1, L_accu_, flag=1)
#     sd_var_df = pd.DataFrame({'sm': sm_sdl, 'pre': pre_sdl, 'tem': tem_sdl, 'w10': w10_sdl, 'e': e_sdl, 'ssr': ssr_sdl, 'q': q_sdl,'wp': wp_sdl})  # 'pev':pev_sdl,  'q':q_sdl, 'wp':wp_sdl, 'tem':tem_sdl, 'w10':w10_sdl, 'e':e_sdl,
#     fd_var_df = pd.DataFrame({'sm': sm_fdl, 'pre': pre_fdl, 'tem': tem_fdl, 'w10': w10_fdl, 'e': e_fdl, 'ssr': ssr_fdl, 'q': q_fdl,'wp': wp_fdl})
#
#     # #fd_partial_corr_, fd_p_val_, sd_partial_corr_, sd_p_val_ = [], [], [], []
#     # for indi, ci in enumerate(fd_var_df.columns[1:]):
#     #     if ci not in  ['pev']:
#     #         partial_cor_ = pg.partial_corr(data=fd_var_df, x=ci, y='sm', covar=[ci2 for ci2 in fd_var_df.columns[1:] if ci2 != ci])
#     #         #print(partial_cor_, partial_cor_['r'].values, partial_cor_['p-val'].values)
#     #         fd_partialcorr_arr_[indi, ti-1], fd_p_arr_[indi, ti-1] = partial_cor_['r'].values[0], partial_cor_['p-val'].values[0]
#     # for indi, ci in enumerate(sd_var_df.columns[1:]):
#     #     if ci not in  ['pev']:
#     #         partial_cor_ = pg.partial_corr(data=sd_var_df, x=ci, y='sm', covar=[ci2 for ci2 in sd_var_df.columns[1:] if ci2 != ci])
#     #         #print(partial_cor_, partial_cor_['r'].values, partial_cor_['p-val'].values)
#     #         sd_partialcorr_arr_[indi, ti-1], sd_p_arr_[indi, ti-1] = partial_cor_['r'].values[0], partial_cor_['p-val'].values[0]
#     # #print(fd_partial_corr_, sd_partial_corr_)
#
#     optiaml_rf_params_sd, optimal_rf_score_sd =  rf_params_(sd_var_df.iloc[:,1:], np.array(sm_sdl).reshape(-1,1), trials=10)
#     rf_sd = RandomForestRegressor(n_estimators=optiaml_rf_params_sd['n_estimators'], max_depth=optiaml_rf_params_sd['max_depth'], min_samples_split=optiaml_rf_params_sd['min_samples_split'], min_samples_leaf=optiaml_rf_params_sd['min_samples_leaf'], max_features=optiaml_rf_params_sd['max_features'], random_state=42)
#     rf_sd.fit(sd_var_df.iloc[:,1:], np.array(sm_sdl).reshape(-1,1))
#     rf_sd_importance_ = rf_sd.feature_importances_
#     sd_importance_arr_[:,ti-1] = rf_sd_importance_
#
#     optiaml_rf_params_fd, optimal_rf_score_fd =  rf_params_(fd_var_df.iloc[:,1:], np.array(sm_fdl).reshape(-1,1), trials=10)
#     rf_fd = RandomForestRegressor(n_estimators=optiaml_rf_params_fd['n_estimators'], max_depth=optiaml_rf_params_fd['max_depth'], min_samples_split=optiaml_rf_params_fd['min_samples_split'], min_samples_leaf=optiaml_rf_params_fd['min_samples_leaf'], max_features=optiaml_rf_params_fd['max_features'], random_state=42)
#     rf_fd.fit(fd_var_df.iloc[:,1:], np.array(sm_fdl).reshape(-1,1))
#     rf_fd_importance_ = rf_fd.feature_importances_
#     fd_importance_arr_[:, ti - 1] = rf_fd_importance_
#
#     print(rf_sd_importance_, rf_fd_importance_)
#
#
# fig3, ax3 = plt.subplots(4, 2, figsize=(12,10), gridspec_kw={'wspace':0.3})
# ax3[3,1].axis('off')
# var_name_l, var_num_l = ['降水','气温','风速','蒸发', '太阳辐射','可降水量','水汽通量散度'], ['(a)','(b)','(c)','(d)', '(e)','(f)','(g)']
# for i in range(7):
#     print(i, var_num_l[i], var_name_l[i])
#     # dai1, dai2 = fd_partialcorr_arr_[i,], sd_partialcorr_arr_[i,]
#     # pi1, pi2 = fd_p_arr_[i,], sd_p_arr_[i,]
#     dai1, dai2 = fd_importance_arr_[i,:], sd_importance_arr_[i,:]
#
#     rowi, coli = i // 2, i % 2
#     ax3[rowi, coli].plot([_ for _ in range(10)],dai1, color='tab:red')#, marker='o', markersize=3
#     ax3[rowi, coli].plot([_ for _ in range(10)], dai2, color='tab:blue')#, marker='o', markersize=3
#     # star_1, star_2 = ['*' if pi <= 0.1 else '' for pi in pi1], ['*' if pi <= 0.1 else '' for pi in pi2]
#     # # 添加星号标记
#     # for (xi, yi, star) in zip([_ for _ in range(10)], dai1, star_1):
#     #     if star:  # 只有当有星号时才添加文本
#     #         ax3[rowi, coli].text(xi, yi, star, ha='center', va='bottom', fontweight='bold', fontsize=8)
#     # # 添加星号标记
#     # for (xi, yi, star) in zip([_ for _ in range(10)], dai2, star_2):
#     #     if star:  # 只有当有星号时才添加文本
#     #         ax3[rowi, coli].text(xi, yi, star, ha='center', va='bottom', fontweight='bold', fontsize=8)
#     ax3[rowi, coli].set_title('%s %s'%(var_num_l[i], var_name_l[i]), fontsize=10, loc='left')
#     if coli == 0:
#         ax3[rowi, coli].set_ylabel('要素重要性', fontsize=10)
#     ax3[rowi, coli].set_xticks([_ for _ in range(10)])
#     ax3[rowi, coli].set_xticklabels(labels=[_ for _ in range(1, 11)])
#     ax3[rowi, coli].tick_params(labelsize=8)
#     if (coli == 0 and rowi == 3) or (coli == 1  and rowi == 2):
#         ax3[rowi, coli].set_xlabel('滑动累计/候', fontsize=10)
# fig3.savefig(r'D:\FD\pic\水文气象要素pic\滑动候平均各要素随机森林要素重要性_仅爆发阶段4.jpg', dpi=300)
# plt.show()

# #岭回归
# rcv_ = RidgeCV(alphas=np.logspace(-3,3,13), store_cv_results=True)
# sd_var_arr_, fd_var_arr_ = np.column_stack([pre_sdl, tem_sdl, w10_sdl, e_sdl, ssr_sdl, q_sdl, wp_sdl]), np.column_stack([pre_fdl, tem_fdl, w10_fdl, e_fdl, ssr_fdl, q_fdl, wp_fdl])
# # s_= StandardScaler()
# # sd_var_arr_s_, fd_var_arr_s_ = s_.fit_transform(sd_var_arr_), s_.fit_transform(fd_var_arr_)
# sd_aplha, fd_alpha = rcv_.fit(np.array(sd_var_arr_), np.array(sm_sdl).reshape(-1,1)).alpha_, rcv_.fit(np.array(fd_var_arr_), np.array(sm_fdl).reshape(-1,1)).alpha_
# ridge_sd, ridge_fd = Ridge(alpha=sd_aplha), Ridge(alpha=fd_alpha)
# ridge_fd.fit(np.array(fd_var_arr_), np.array(sm_fdl).reshape(-1,1)), ridge_sd.fit(np.array(sd_var_arr_), np.array(sm_sdl).reshape(-1,1))
# print(ridge_fd.coef_, ridge_sd.coef_)
# var_name_l = ['降水','气温','风速','蒸发','太阳辐射','可降水量','水汽通量散度']#['降水','气温','风速','蒸发','太阳辐射','可降水量','水汽通量散度']#['降水','气温','风速','潜在蒸散发','蒸发','太阳辐射','可降水量','水汽通量散度']
# gig1, ax1 = plt.subplots(1,1, figsize=(6,6))
# draw_var_importance(var_name_l, ridge_fd.coef_, ridge_sd.coef_, ax1, ['lightpink', 'lightskyblue'], 0.5, '水文气象要素','系数','干旱','骤旱','缓旱',model_=2)
# ax1.set_yticklabels(ax1.get_yticklabels(), fontsize=8)
# plt.tight_layout()
# #gig1.savefig(r'D:\FD\pic\水文气象要素pic\每个事件每一候网格平均要素散点1\与土壤湿度百分位数的岭回归系数(每个事件每候一个均值)(滑动2候)(无pev理论值).jpg', dpi=300)
# plt.show()


#验证极端偏相关系数
#for ci in fd_var_df.columns[1:]:
    #if ci in ['pre','tem']:
#fig2, ax2 = plt.subplots(1,1,figsize=(4,4))
#print(fd_var_df.corr())
# cor_, p_ = pearsonr(e_fdl, sm_fdl)
# print(cor_, p_)
# cor_1, p_1 = pearsonr(ssr_fdl, sm_fdl)
# print(cor_1, p_1)

# sd_var_df = pd.DataFrame({'sm':np.log([sm_sdli/100 for sm_sdli in sm_sdl]), 'pre':np.log([sm_sdli/100 for sm_sdli in pre_sdl]), 'tem':np.log([sm_sdli/100 for sm_sdli in tem_sdl]), 'w10':np.log([sm_sdli/100 for sm_sdli in w10_sdl]),'e':np.log([sm_sdli/100 for sm_sdli in e_sdl]), 'ssr':np.log([sm_sdli/100 for sm_sdli in ssr_sdl]),'q':np.log([sm_sdli/100 for sm_sdli in q_sdl]), 'wp':np.log([sm_sdli/100 for sm_sdli in wp_sdl])})
# fd_var_df = pd.DataFrame({'sm':np.log([sm_sdli/100 for sm_sdli in sm_fdl]), 'pre':np.log([sm_sdli/100 for sm_sdli in pre_fdl]),'tem':np.log([sm_sdli/100 for sm_sdli in tem_fdl]),'w10':np.log([sm_sdli/100 for sm_sdli in w10_fdl]),'e':np.log([sm_sdli/100 for sm_sdli in e_fdl]),'ssr':np.log([sm_sdli/100 for sm_sdli in ssr_fdl]),'q':np.log([sm_sdli/100 for sm_sdli in q_fdl]),'wp':np.log([sm_sdli/100 for sm_sdli in wp_fdl])})
#
#
# with open(r'D:\FD\pic\水文气象要素pic\sd_log_cor_var.txt','w') as f:
#     f.write(sd_var_df.corr().to_string())
# with open(r'D:\FD\pic\水文气象要素pic\fd_log_cor_var.txt', 'w') as f:
#     f.write(fd_var_df.corr().to_string())

# for i in range(2,8):
#     #if i != 5:
#         partial_cor_fd = pg.partial_corr(data=sd_var_df, x='ssr', y='sm', covar=list(ci for ci in sd_var_df.columns[1:i] if ci != 'ssr'))
#         print(partial_cor_fd)
# #sns.regplot(x=pre_fdl,y=ssr_fdl,ax=ax2,ci=90,scatter_kws={'s':1,'color':'k'},line_kws={'color':'tab:red','lw':2, 'alpha':0.6})
# median_ = np.median(np.array(q_fdl))
# # index_ = np.where(q_fdl > median_)[0]
# # index_0 = np.where(q_fdl < median_)[0]
# # print(index_0)
# sns.regplot(x=np.array(sm_fdl)[q_fdl>median_],y=np.array(q_fdl)[q_fdl>median_],ax=ax2,ci=90,scatter_kws={'s':1,'color':'k'},line_kws={'color':'tab:red','lw':2, 'alpha':0.6})
# sns.regplot(x=np.array(sm_fdl)[q_fdl<median_],y=np.array(q_fdl)[q_fdl<median_],ax=ax2,ci=90,scatter_kws={'s':1,'color':'k'},line_kws={'color':'tab:blue','lw':2, 'alpha':0.6})
# plt.show()
# for ci in sd_var_df.columns[1:]:
#     if ci in  ['pre','tem']:
# fig3, ax3 = plt.subplots(1,1,figsize=(4,4))
# partial_cor_sd = pg.partial_corr(data=sd_var_df, x='pre', y='sm', covar=['ssr','q'])
# print(partial_cor_sd)
# #sns.regplot(x=pre_sdl,y=ssr_sdl,ax=ax3,ci=90,scatter_kws={'s':1,'color':'k'},line_kws={'color':'tab:red','lw':2, 'alpha':0.6})
# sns.regplot(x=pre_sdl,y=q_sdl,ax=ax3,ci=90,scatter_kws={'s':1,'color':'k'},line_kws={'color':'tab:blue','lw':2, 'alpha':0.6})
# plt.show()

# # 检查要素1是否能被其他变量线性表示
# from sklearn.linear_model import LinearRegression
#
# # X = fd_var_df[['q']]
# # y = fd_var_df['pre']
#
# for i in range(1, 7):
#     for j in range(i+1,8):
#         X,y = sd_var_df.iloc[:, [i]], sd_var_df.iloc[:,j]
#         model = LinearRegression()
#         model.fit(X, y)
#         r2 = model.score(X, y)
#         print(f"要素1被[要素5,要素6,因变量]解释的R²: {r2:.6f}")

#传统分析方法


#确定每类事件的范围
# print(sm_['lon'].values, sm_['lat'].values)
# n_f2_0, fd_df2_0 = cal_grid_event_freq(la_f2_0,sm_['lon'].values, sm_['lat'].values, fd_event)
# n_f2_1, fd_df2_1 = cal_grid_event_freq(la_f2_1,sm_['lon'].values, sm_['lat'].values, fd_event)
# n_s2_0, sd_df2_0 = cal_grid_event_freq(la_s2_0,sm_['lon'].values, sm_['lat'].values, sd_event)
# n_s2_1, sd_df2_1 = cal_grid_event_freq(la_s2_1,sm_['lon'].values, sm_['lat'].values, sd_event)
# print(sd_df2_1)
# fd_df2_1.to_csv(r'D:\FD\pic\水文气象要素pic\fd二类_gridfreq.csv'), fd_df2_0.to_csv(r'D:\FD\pic\水文气象要素pic\fd一类_gridfreq.csv')
# sd_df2_1.to_csv(r'D:\FD\pic\水文气象要素pic\sd二类_gridfreq.csv'), sd_df2_0.to_csv(r'D:\FD\pic\水文气象要素pic\sd一类_gridfreq.csv')

