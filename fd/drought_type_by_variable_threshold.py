# -*- coding:utf-8 -*-
import xarray as xr
import numpy as np
from func_of_variable_relation import event_var,time_con3,time_con2,time_con1,distinguish_event_con1
import pandas as pd
import geopandas as gpd
import json


def distinguish_eventype(l1,l2,l3,l4):
    l5 = [0]*len(l1)
    for i, (i1,i2,i3,i4) in enumerate(zip(l1,l2,l3,l4)):
        if i1 < 0:
            if i3 < 40:
                l5[i] = 2
        elif i1 > 0 :
            if i2 > i4:
                l5[i] = 1
    return l5


def distinguish_eventype_perpentad(l1,l2,l3,l4):
    l5 = [0]*len(l1)
    for i, (i1,i2,i3,i4) in enumerate(zip(l1,l2,l3,l4)):
        if all(i11 < 0 for i11 in i1):
            #if i3 < 40:
                l5[i] = 2
        elif all(i11 > 0 for i11 in i1):
            #if i2 > i4:
                l5[i] = 1
    return l5



e_ds = xr.open_dataset(r'D:\yilw\FD\data_\e_new_3285.nc')
e_ = np.array(e_ds['e_new'].values*(-1)*1000).reshape(-1,45)
e_ano = e_ - np.mean(e_,axis=1).reshape(-1,1)

tem_ds = xr.open_dataset(r'D:\yilw\FD\data_\t2m_3285.nc')
tem_ = np.array(tem_ds['t2m'].values).reshape(-1,45)
tem_ano = tem_ - np.mean(tem_,axis=1).reshape(-1,1)
tem_std = np.std(tem_,axis=1).reshape(-1,1)
e_ano_reshape, tem_ano_reshape,tem_std_reshape = e_ano.reshape(81,121,3285),tem_ano.reshape(81,121,3285),tem_std.reshape(81,121,73)
tem_std_reshape1 = np.repeat(tem_std_reshape,45,axis=2)

pre_ds = xr.open_dataset(r'D:\yilw\FD\data_\tp_per_3285.nc')
pre_per = pre_ds['tp'].values

fd_event = pd.read_csv(r'D:\yilw\FD\fd_3d改仅用长江上游shp内的格点_0115_补充时间.csv',index_col=0)
sd_event = pd.read_csv(r'D:\yilw\FD\sd_3d改仅用长江上游shp内的格点_0115_补充时间.csv',index_col=0)

ytz_ = gpd.read_file(r'D:\yilw\FD\data_\Ytz_upper\Ytz_up.shp')
ytz_ = ytz_.to_crs(epsg=4326)
mideast_ = gpd.read_file(r'D:\yilw\FD\data_\Ytz_upper\mideast.shp')
df_, df_sd = pd.DataFrame(), pd.DataFrame()

#for ri in [0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,1]:
la_f, la_s = np.unique(fd_event['label'].values), np.unique(sd_event['label'].values)
la_f1, la_s1 = distinguish_event_con1(la_f, fd_event, mideast_,0), distinguish_event_con1(la_s, sd_event, mideast_,0)

e_ano_fd,tem_ano_fd,pre_per_fd,tem_std_fd,_,_,_,_,_ = event_var(fd_event,la_f1,[e_ano_reshape,tem_ano_reshape,pre_per,tem_std_reshape1,e_ano_reshape,tem_ano_reshape,pre_per,tem_std_reshape1,e_ano_reshape],flag=3,time_func=time_con1)
e_ano_sd,tem_ano_sd,pre_per_sd,tem_std_sd,_,_,_,_,_ = event_var(sd_event,la_s1,[e_ano_reshape,tem_ano_reshape,pre_per,tem_std_reshape1,e_ano_reshape,tem_ano_reshape,pre_per,tem_std_reshape1,e_ano_reshape],flag=3,time_func=time_con1)

la_f2, la_s2 = distinguish_eventype_perpentad(e_ano_fd,tem_ano_fd,pre_per_fd,tem_std_fd), distinguish_eventype_perpentad(e_ano_sd,tem_ano_sd,pre_per_sd,tem_std_sd)
la_f2_1, la_f2_2 = [la_f1[indi] for indi, i in enumerate(la_f2) if i == 1], [la_f1[indi] for indi, i in enumerate(la_f2) if i == 2]
la_s2_1, la_s2_2 = [la_s1[indi] for indi, i in enumerate(la_s2) if i == 1], [la_s1[indi] for indi, i in enumerate(la_s2) if i == 2]
print(len(la_f1), len(la_s1))
print(len(la_s2_2), len(la_s2_1))
print(len(la_f2_2), len(la_f2_1))
# result_ = {'fd_type1':[int(i) for i in la_f2_1],'fd_type2':[int(i) for i in la_f2_2],'sd_type1':[int(i) for i in la_s2_1],'sd_type2':[int(i) for i in la_s2_2]}
# with open(r'D:\yilw\FD\pic\水文气象要素pic\result_ET_perpentad_0115.json','w') as f:
#     json.dump(result_,f)