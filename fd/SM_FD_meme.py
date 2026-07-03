   # -*- coding：utf-8 -*-
import pandas as pd
import xarray as xr
import os
import numpy as np
from scipy import stats


def FD_identify(n,a):
    thresh = 40
    thresh1 = 20
    speed = 5
    dura = 4
    flag,flag1,flag2,flag3 = 0 ,0 ,0,0
    in_FD , was_FD = 0 , 0
    FD_start, FD_end, FD_length, FD_severity = 0,0,0,0
    fd_dura,time_dot = 0,0
    cnt = 0
    FD_l = []
    FD_dict = {'start': None, 'end': None, 'length': None, 'severity': None, 'onset_v': None,'freq':None}#'lat':0,'lon':0,'yr':0,

    l_start,l_end,l_severity,l_onset_v,l_length = [],[],[],[],[]
    l_40,l_20,l_sp = [], [], []
    onset_start, onset_end = 0, 0
    #fd_end = 0
    for i in range(len(a)):
        if i == 0:
            if a[i] <= thresh:
                flag, flag1 = 1, 1
                l_40.append(i)
                sp1 = float(thresh - a[i])
                if sp1 >= speed:
                    l_sp.append(sp1)
                    if flag2 == 0:  # onset start
                        flag2 = 1
                        onset_start = i
                if a[i] <= thresh1:
                    #flag3 = 1
                    #sp1 = float(thresh - a[i])
                    l_20.append(i)
        #elif i == len(a) - 1:            
        else:
            if i != len(a) - 1:
                if a[i] <= thresh:
                    flag = 1
                    l_40.append(i)
                    if i == l_40[0]:
                        flag1 = 1
                        if a[i] <= thresh1:
                            l_20.append(i)
                        sp1 = float(thresh - a[i])
                        if sp1 >= speed:
                            l_sp.append(sp1)
                            if flag2 == 0: #onset start
                                flag2 = 1
                                onset_start = i
                        # else:
                        #     continue
                    else:
                        flag1 = 0
                        sp1 = float((thresh - a[i]) / (i - l_40[0]))
                        if a[i] <= thresh1:
                            #flag3 = 1
                            l_20.append(i)
                            if a[i] <= a[i-1]:
                                if sp1 >= speed:
                                    l_sp.append(sp1)
                                    if flag2 == 0: #onset start
                                        flag2 = 1
                                        onset_start = i
                                    elif flag2 == 1:# onset continue
                                        continue
                                else:
                                    if flag2 == 1:#onset end
                                        flag2 = 0
                                        onset_end = i - 1
                                    
                            else:
                                if flag2 == 1:
                                    flag2 = 0
                                    onset_end = i-1
        
                        else:
                            #if flag3 == 1:
                            if len(l_20) != 0: 
                                if len(l_sp) != 0:
                                    if (i - l_40[0]) >= dura :
                                        was_FD = 1
                                        cnt += 1
                                    #fd_end = i-1
                                        l_start.append(l_40[0])
                                        l_end.append(i)
                                        l_length.append((i - l_40[0]))
                                        l_severity.append(min(a[x] for x in l_40))
                                        l_onset_v.append(l_sp[-1])#(a[l_40[0] - a[onset_end]]) / (onset_end - l_40[0])
                                        flag,flag2 = 0,0
                                        l_20.clear(), l_40.clear(), l_sp.clear()
                                    else:  # dont meet criteria & 之前<20,之后>20 but<40,类似[14,25,31,16],just dismiss
                                        flag,flag2 = 0,0
                                        l_20.clear(), l_40.clear(), l_sp.clear()                           
                                else:#[18,29,6,4,65]
                                    flag,flag2 = 0,0
                                    l_20.clear(), l_40.clear(), l_sp.clear() 
                            else:  
                                continue                                                                               
                        # if flag2 == 1:#onset end
                        #     flag2 = 0
                        #     onset_end = i - 1
                        # elif flag2 == 0:#FD end or dont meet criteria
                        #         if (i - l_40[0]) >= dura:
                        #             was_FD = 1
                        #             cnt += 1
                        #             l_start.append(l_40[0])
                        #             l_end.append(i)
                        #             l_length.append((i - l_40[0] + 1))
                        #             l_severity.append(min(a[x] for x in l_40))
                        #             l_onset_v.append((a[onset_end] - a[l_40[0]]) / (onset_end - l_40[0]))
                        #             flag = 0
                        #             l_20.clear(), l_40.clear(), l_sp.clear()
                        #         else:  # dont meet criteria & 之前<20,之后>20 but<40,类似[14,25,31,16],just dismiss
                        #             flag = 0
                        #             l_20.clear(), l_40.clear(), l_sp.clear()
                            # else:#<40,>20,maybe just start
                            #
                            #     continue
                else:       #<20,then a[i]>40
                    flag,flag2 = 0,0
                    if len(l_20) != 0 and len(l_sp) != 0:
                        if (i - l_40[0]) >= dura:
                            was_FD = 1
                            cnt += 1
                            #fd_end = i - 1
                            l_start.append(l_40[0])
                            l_end.append(i)
                            l_length.append((i - l_40[0]))
                            l_severity.append(min(a[x] for x in l_40))
                            l_onset_v.append(l_sp[-1])#(a[l_40[0] - a[onset_end]]) / (onset_end - l_40[0])                        
                            l_20.clear(), l_40.clear(), l_sp.clear()
                        else:  # dont meet criteria & 之前<20,之后>20 but<40,类似[14,25,31,16],just dismiss
                            l_20.clear(), l_40.clear(), l_sp.clear()
                    else:
                        l_20.clear(), l_40.clear(), l_sp.clear()
                    
            elif i == len(a) - 1:
                if a[i] <= thresh:
                    flag = 1
                    l_40.append(i)
                    if i == l_40[0]:
                        flag1 = 1
                        if a[i] <= thresh1:
                            #flag3 = 1
                            sp1 = float(thresh - a[i])
                            l_20.append(i)
                            if sp1 >= speed:
                                l_sp.append(sp1)
                                if flag2 == 0: #onset start
                                    flag2 = 1
                                    onset_start = i
                        flag, flag1 = 0, 0
                        l_20.clear(), l_40.clear(), l_sp.clear()
                    else:
                        flag1 = 0
                        sp1 = float((thresh - a[i]) / (i - l_40[0]))                    
                        if a[i] <= thresh1:
                            #flag3 = 1
                            l_20.append(i)
                            if a[i] <= a[i-1]:
                                if sp1 >= speed:
                                    l_sp.append(sp1)
                                    if flag2 == 0: #onset start
                                        flag2 = 1
                                        onset_start = i
                                else:
                                    if flag2 == 1:#onset end
                                        flag2 = 0
                                        onset_end = i - 1
                                    
                            else:
                                if flag2 == 1:
                                    flag2 = 0
                                    onset_end = i - 1
                            
                            # if len(l_20) != 0:
                            #     if len(l_sp) != 0:
                            #         if (i - l_40[0]) >= dura :
                            #             was_FD = 1
                            #             cnt += 1
                            #         #fd_end = i-1
                            #             l_start.append(l_40[0])
                            #             l_end.append(i)
                            #             l_length.append((i - l_40[0]))
                            #             l_severity.append(min(a[x] for x in l_40))
                            #             l_onset_v.append(l_sp[-1])#(a[l_40[0] - a[onset_end]]) / (onset_end - l_40[0])
                            #             flag,flag2 = 0,0
                            #             l_20.clear(), l_40.clear(), l_sp.clear()
                            #         else:  # dont meet criteria & 之前<20,之后>20 but<40,类似[14,25,31,16],just dismiss
                            #             flag,flag2 = 0,0
                            #             l_20.clear(), l_40.clear(), l_sp.clear()
                            #     else:#[18,29,6,4,65]
                            #         flag,flag2 = 0,0
                            #         l_20.clear(), l_40.clear(), l_sp.clear()
                
                        else:
                             if len(l_20) != 0: 
                                 if len(l_sp) != 0:
                                     if (i - l_40[0]) >= dura :
                                         was_FD = 1
                                         cnt += 1
                                    #fd_end = i-1
                                         l_start.append(l_40[0])
                                         l_end.append(i)
                                         l_length.append((i - l_40[0]))
                                         l_severity.append(min(a[x] for x in l_40))
                                         l_onset_v.append(l_sp[-1])#(a[l_40[0] - a[onset_end]]) / (onset_end - l_40[0])
                                         flag,flag2 = 0,0
                                         l_20.clear(), l_40.clear(), l_sp.clear()
                                     else:  # dont meet criteria & 之前<20,之后>20 but<40,类似[14,25,31,16],just dismiss
                                         flag,flag2 = 0,0
                                         l_20.clear(), l_40.clear(), l_sp.clear()                           
                                 else:#[18,29,6,4,65]
                                      flag,flag2 = 0,0
                                      l_20.clear(), l_40.clear(), l_sp.clear() 
                             else:  
                                  continue
                else:
                     if len(l_20) != 0 and len(l_sp) != 0:
                            if (i - l_40[0]) >= dura :
                                was_FD = 1
                                cnt += 1
                                #fd_end = i-1
                                l_start.append(l_40[0])
                                l_end.append(i)
                                l_length.append((i - l_40[0]))
                                l_severity.append(min(a[x] for x in l_40))
                                l_onset_v.append(l_sp[-1])#(a[l_40[0] - a[onset_end]]) / (onset_end - l_40[0])
                                flag,flag2 = 0,0
                                l_20.clear(), l_40.clear(), l_sp.clear()
                            else:  # dont meet criteria & 之前<20,之后>20 but<40,类似[14,25,31,16],just dismiss
                                flag,flag2 = 0,0
                                l_20.clear(), l_40.clear(), l_sp.clear()                           
                     else:#[18,29,6,4,65]
                         flag2 = 0
                         l_20.clear(), l_40.clear(), l_sp.clear()
    
    if cnt != 0:
        FD_dict['freq'] = cnt
        FD_dict['start'] = l_start
        FD_dict['end'] = l_end
        FD_dict['length'] = l_length
        FD_dict['severity'] = l_severity
        FD_dict['onset_v']  = l_onset_v
        return FD_dict
    else:
        return FD_dict

# a = [40,20,15,19,21,16,22,41]
# result = FD_identify(len(a),a)
# print(result)

re_dir = '/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/result_csv'
#sm_data=xr.open_dataset('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/Volumetric_soil_water_top1m/sm_1m_1960_per.nc')#swvl1
#sm_np=np.empty((len(sm_data.lat),len(sm_data.lon),len(sm_data.year)))
#l_yr = [yr for yr in range(1960,2024)]
#l_dict = []
#for i in range(len(sm_data.lat)):
    #for j in range(len(sm_data.lon)):
        #for yr_i,yr in enumerate(l_yr):
            #dic = {}
            #grid=sm_data['sm'].sel(lat=sm_data.lat[i],lon=sm_data.lon[j],year=yr,method='nearest')
            #sm_pentad=grid.values
            #FD_properties = FD_identify(len(sm_pentad),sm_pentad)
            #dic['lat'] = sm_data.lat[i].values.item()
            #dic['lon'] = sm_data.lon[j].values.item()
            #dic['yr'] = yr
            #dic['fd'] = FD_properties
            #l_dict.append(dic)
#df = pd.json_normalize(l_dict)
#print(df)
#df.to_csv(os.path.join(re_dir,'fd_1960_2.csv'))



sm_data=xr.open_dataset('/data1/data/ERA5-daily/pressure_levels/volumetric_soil_water/Volumetric_soil_water_top1m/1960_per_alltime.nc')#swvl1
sm_np=np.empty((len(sm_data.lat),len(sm_data.lon)))
#l_yr = [yr for yr in range(1960,2024)]
l_dict = []
for i in range(len(sm_data.lat)):
    for j in range(len(sm_data.lon)):
        #for yr_i,yr in enumerate(l_yr):
            dic = {}
            grid=sm_data['sm'].sel(lat=sm_data.lat[i],lon=sm_data.lon[j],method='nearest')#，
            sm_pentad=grid.values
            FD_properties = FD_identify(len(sm_pentad),sm_pentad)
            dic['lat'] = sm_data.lat[i].values.item()
            dic['lon'] = sm_data.lon[j].values.item()
            #dic['yr'] = yr
            dic['fd'] = FD_properties
            l_dict.append(dic)
df = pd.json_normalize(l_dict)
print(df)
df.to_csv(os.path.join(re_dir,'fd_1960_6.csv'))


