# -*- coding：utf-8 -*-
import pandas as pd
import numpy as np
import xarray as xr
import ast
from scipy.ndimage import label

def convert_to_list(cell):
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



#mask grid fd
fd_df = pd.read_csv(r'D:\FD\file_re\fd_1979_6.csv',index_col=0)
fd_ds = xr.open_dataset(r'D:\FD\data_\1979_per_alltime.nc')
fd_np = np.zeros((len(fd_ds.lat),len(fd_ds.lon),len(fd_ds.time)))#ds--Dimensions:      (lat: 81, lon: 121, time: 3285)
fd_df['fd.start'] = fd_df['fd.start'].apply(convert_to_list)
fd_df['fd.end'] = fd_df['fd.end'].apply(convert_to_list)

for i,lat_i in enumerate(fd_ds.lat):
    for j, lon_j in enumerate(fd_ds.lon):
        fd_target = fd_df[(fd_df['lat'] == lat_i.values) & (fd_df['lon'] == lon_j.values)]
        l1 = fd_target['fd.start'].values.item()
        l21 = fd_target['fd.end'].values.item()
        if not l1:
            continue
        else:
            fd_start1 = [i for i in l1]
            fd_end1 = [i for i in l21]
            for i1,i2 in zip(fd_start1,fd_end1):
                #print(i1,i2)
                #date = np.arange(i1,i2+1)#list(range(str(i1),str(i2+1)))
                fd_np[i,j,i1:i2+1] = 1
# fd_mask1 = xr.Dataset(fd_np,coords=fd_ds.coords)
# print(fd_mask1)


#Contiguous Drought Area  & cluster

def time_con(row1,df):
    row1_set = row1['grid']
    #print(len(row1_set))
    for _,row2 in df.iterrows():
        row2_set = row2['grid']
        l_2 = [it for it in row1_set if it in row2_set]#row1_set & row2_set:
        if not l_2:
            return row1['label']
        else:
            print(l_2,row1_set,row2_set)
            return row2['label']
structure_8 = np.ones((3,3))
n,k = 1,1
#for i,t_i in enumerate(fd_ds.time):
for i in range(1):#3
    l_i,l_1= [] , []
    fd_i = fd_np[:,:,i]
    labeled_i, num_features = label(fd_i, structure=structure_8)
    unique_label = np.unique(labeled_i)
    for label_i in unique_label:
        dic_i = {}
        if label_i == 0:
            continue
        else:

            #row_i,col_i = np.where(labeled_i == label_i)
            cords = np.argwhere(labeled_i == label_i)
            if len(cords) >= 4:
                dic_i['label'] = n#list(zip(row_i,col_i))
                dic_i['grid'] = cords
                l_i.append(dic_i)
                n += 1
    #print(l_i)
    df_i = pd.json_normalize(l_i)
    #df_i = pd.DataFrame.from_dict(dic_i)
    #print(df_i)
    #df_i.to_csv(r'D:\FD\df_%02d.csv'%(i))
    if i != 3284:
        fd_i_1 = fd_np[:, :, i+1]
        labeled_i_1, num_features1 = label(fd_i_1, structure=structure_8)
        unique_label_1 = np.unique(labeled_i_1)
        for label_i in unique_label_1:
            dic_i = {}
            if label_i == 0:
                continue
            else:
                cords = np.argwhere(labeled_i_1 == label_i)
                if len(cords) >= 4:
                    dic_i['label'] = k  # list(zip(row_i,col_i))
                    dic_i['grid'] = cords
                    l_1.append(dic_i)
                    k += 1
        # print(l_i)
        df_i_1 = pd.json_normalize(l_1)
        #print(df_i_1)
        # df_i = pd.DataFrame.from_dict(dic_i)
        #df_i_1['grid'] = df_i_1['grid'].apply(convert_to_list)
        #df_i['grid'] = df_i['grid'].apply(convert_to_list)
        df_i_1['label'] = df_i_1.apply(lambda row1 :time_con(row1,df_i) , axis=1)
        #df_i_1.to_csv(r'D:\FD\df_1_%02d.csv'%(i))
        #print(df_i_1)