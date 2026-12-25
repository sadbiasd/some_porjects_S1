# -*- coding：utf-8 -*-
import pandas as pd
import numpy as np
import xarray as xr
import ast
from scipy.ndimage import label
from collections import Counter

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
fd_df = pd.read_csv(r'D:\FD\file_re\drought_event_protype\sd_1979_5.csv',index_col=0)
fd_ds = xr.open_dataset(r'D:\FD\data_\1979_per_alltime.nc')
fd_np = np.zeros((len(fd_ds.lat),len(fd_ds.lon),len(fd_ds.time)))#ds--Dimensions:      (lat: 81, lon: 121, time: 3285)
fd_df['sd.start'] = fd_df['sd.start'].apply(convert_to_list)
fd_df['sd.end'] = fd_df['sd.end'].apply(convert_to_list)
lon,lat, sm = fd_ds['lon'].values,fd_ds['lat'].values,fd_ds['sm'].values
print(fd_ds)

for i,lat_i in enumerate(fd_ds.lat):
    for j, lon_j in enumerate(fd_ds.lon):
        fd_target = fd_df[(fd_df['lat'] == lat_i.values) & (fd_df['lon'] == lon_j.values)]
        l1 = fd_target['sd.start'].values.item()
        l21 = fd_target['sd.end'].values.item()
        if not l1:
            continue
        else:
            fd_start1 = [i for i in l1]
            fd_end1 = [i for i in l21]
            for i1,i2 in zip(fd_start1,fd_end1):
                #print(i1,i2)
                #date = np.arange(i1,i2+1)#list(range(str(i1),str(i2+1)))
                fd_np[i,j,i1:i2] = 1
# fd_mask1 = xr.Dataset(fd_np,coords=fd_ds.coords)
# print(fd_mask1)


#Contiguous Drought Area  & cluster
def time_con(row1,df):
    row1_set = set(tuple(i) for i in row1['grid'])
    L = []
    #print(row1['label'])
    for _,row2 in df.iterrows():
        row2_set = set(tuple(i) for i in row2['grid'])
        dic_l = {}
        #print(row2_set)
        # l_2 = [it for it in row1_set if it in row2_set]#row1_set & row2_set:
        # print(l_2)
        # L.append(l_2)
        # print(L)
        if row1_set & row2_set:
            l_2 = list(row1_set & row2_set)
            dic_l['l_col'] = l_2
            dic_l['val_col'] = row2['label']
            dic_l['t_col'] = row1['length'] + row2['length']
            dic_l['s_col'] = row2['start_']
            #print(row2['centroid'],row1['centroid'])
            #row2['centroid'].append(row1['centroid'][0])
            #g_l = [list(row2['grid'])] + [list(row1['grid'])]#[i5] for i5 in row1['grid']
            #print([list(row2['grid'])]+[list(row2['grid'])],[list(row2['grid'])][0]+[list(row2['grid'])][0])
            #print([list(row2['grid'])]+[list(row2['grid'])],[list(row2['grid'])][0],row2['grid'],list(row2['grid']))
            dic_l['i_col'] = row2['intensity'] + row1['intensity']
            dic_l['c_col'] = row2['centroid'] + row1['centroid']
            dic_l['g_col'] = row2['total_grid'] + row1['total_grid']#list(row2['grid'])
            #dic_l['m_col'] = [row1['label']]
            L.append(dic_l)
    #print(L)
    if L:
        if len(L) == 1:
            row1['label'] = L[0]['val_col']
            row1['length'] = L[0]['t_col']
            row1['start_'] = L[0]['s_col']
            row1['intensity'] = L[0]['i_col']
            row1['centroid'] = L[0]['c_col']
            row1['total_grid'] = L[0]['g_col']
            row1['memo_'] = []#L[0]['m_col']
            #row1['memo_self'] = L[0]['m_col']
            #print(row1)
            #row1['grid'] = L[0]['g_col']
        if len(L) > 1:
            #print(L)
            max_len = max(len(i['l_col']) for i in L)
            length_i = [i for i in L if len(i['l_col']) == max_len]
            # long = max(enumerate(L) , key=lambda  x: x[1]['l_col'])
            # long_i = long[0]
            #print(length_i)
            #long_col = long[1]
            if len(length_i) == 1:
                row1['label'] = length_i[0]['val_col']
                row1['length'] = length_i[0]['t_col']
                row1['start_'] = length_i[0]['s_col']
                row1['intensity'] = length_i[0]['i_col']
                row1['centroid'] = length_i[0]['c_col']
                row1['total_grid'] = length_i[0]['g_col']
                m_1 = [i for i in L if i not in length_i]
                row1['memo_'] = [i['val_col'] for i in m_1]#length_i[0]['m_col'] + [i['val_col'] for i in m_1]
                #row1['memo_self'] = L[0]['m_col']
                #print(m_1,row1)
            elif len(length_i) > 1:
                time_long = max(enumerate(L), key=lambda x: x[1]['t_col'])
               # print(time_long)
                row1['label'] = L[time_long[0]]['val_col']
                row1['length'] = L[time_long[0]]['t_col']
                row1['start_'] = L[time_long[0]]['s_col']
                row1['intensity'] = L[time_long[0]]['i_col']
                row1['centroid'] = L[time_long[0]]['c_col']
                row1['total_grid'] = L[time_long[0]]['g_col']
                m_1 = [i for i in L if i not in time_long]
                row1['memo_'] = [i['val_col'] for i in m_1]#L[time_long[0]]['m_col'] + [i['val_col'] for i in m_1]
                # print(row1)
        #print(l_2)
    else:
        row1['label'] = row1['label']
        row1['length'] = row1['length']
        row1['start_'] = row1['start_']
        row1['intensity'] = row1['intensity']
        row1['centroid'] = row1['centroid']
        row1['total_grid'] = row1['total_grid']
        row1['memo_'] = []
    #df_i = pd.concat([df_i,row1])
    #print(row1['label'])
    return row1['label'],row1['length'],row1['start_'],row1['intensity'],row1['centroid'],row1['total_grid'],row1['memo_']

def same_label(df):
    l_ = df['label'].values
    counts = Counter(l_)
    l_l = [i for i,c_i in counts.items() if c_i > 1]
    # print(l_l)
    memo_2 = []
    for i in l_l:
        memo_2.append(i)
        row4 = df[(df['label'] == i)]
        # print(i)
        s1 = 1
        L = []
        for i1,row_i in row4.iterrows():
            dic_i = {}
            # print(i1)
            #if set(tuple(i3) for i3 in row_i['total_grid'] [-1]) & set(tuple(i3) for i3 in row_i['total_grid'] [-2]):
            # df.loc[i1, 'label'] = round(i + s1 * 0.1, 1)
            # print(type(i))
            # if type(i) == np.int64:
            #     df.loc[i1,'label'] = round(i + s1*0.1,1)
            # elif type(i) == np.float64:
            df.loc[i1, 'label'] = str(i) + '_%d'%s1#round(i + s1 * 0.001, 3)
            #print(row_i)#,row4['total_grid'].values
            s1 += 1
            #print(row_i['grid'],row_i['total_grid'][-2])
            l_3 = [i2 for i2 in row_i['grid'] if i2 in row_i['total_grid'][-2]]
            dic_i['val_col'] = i1
            dic_i['overlap_g'] = l_3
            L.append(dic_i)
            #print([i2 for i2 in row_i['grid']])
            #print([i3 for i3 in row_i['total_grid'][-2]])
        max_len = max(len(i3['overlap_g']) for i3 in L)#
        len_i = [i4 for i4 in L if len('overlap_g') == max_len]
        if len_i:
            #print(len_i)
            #if len(len_i) == 1:
            i5 = len_i[0]['val_col']
            l_4 = [i6 for i6,row_i in row4.iterrows() if i6 != i5]
            for i7 in l_4:
                #print(df.loc[i7,'grid'])
                #print(df.loc[i7, 'total_grid'],df.loc[i7, 'total_grid'][-1])
                #print(df.loc[i7, 'centroid'][-1])
                #df.at[i7, 'label'] = [df.loc[i7, 'memo_'][0]]
                df.at[i7,'total_grid'] = [df.loc[i7,'total_grid'][-1]]#
                df.loc[i7,'start_'] = df.loc[i7,'length'] + df.loc[i7,'start_'] - 1
                df.loc[i7, 'length'] = 1
                df.at[i7, 'intensity'] = [df.loc[i7, 'intensity'][-1]]
                df.at[i7,'centroid'] = [df.loc[i7,'centroid'][-1]]
    print(df['grid'])
    return df, memo_2

# def grid_(row1,df):
#     row1_set = set(tuple(i) for i in row1['grid'])
#     L, g_l = [], []
#     for _,row2 in df.iterrows():
#         dic_l = {}
#         row2_set = set(tuple(i) for i in row2['grid'])
#         if row1_set & row2_set:
#             l_2 = list(row1_set & row2_set)
#             dic_l['l_col'] = l_2
#             L.append(dic_l)
#     if L:
#         if len(L) == 1:
#
#             g_l.append(list(row2['grid']))
#     print(g_l)

def event_(df1,df2,memo_):
    dic_i = {}
    l_1 = [i1 for i1 in df1['label']]
    l_2 = [i2 for i2 in df2['label']]
    #print(l_1,l_2)

    l_4 = [i4 for i5 in df2['memo'].values if i5 for i4 in i5 ] + [i5 for i5 in memo_ if memo_]
    # print(l_4)
    l_3 = [ i3 for i3 in [i3 for i3 in l_1 if i3 not in l_2 ] if i3 not in l_4]#and (l_2 and l_4)
    #l_3 = [i3 for i3 in l_5 if i3 not in l_4]
    # print(l_3)
    if l_3:
        # l_3 = list(l_2 - l_1)
        #print(l_3)
        for i in l_3:
            # if i in memo_:
            #     l_3.remove(i)
            #     continue
            row3 = df1[(df1['label'] == i)]
            # if row3['memo'].values:
            #if len(row3['label'].values) > 1:
                #print(row3['label'].values)
            if (row3['length'] >= 4).any():
                dic_i['label'] = row3['label'].values.item()
                dic_i['length'] = row3['length'].values.item()
                dic_i['start_'] = row3['start_'].values.item()
                dic_i['intensity'] = row3['intensity'].values.item()
                dic_i['centroid'] = row3['centroid'].values.item()
                dic_i['grid'] = row3['total_grid'].values.item()
                #dic_i['label'] = row3['new_value_col']
        #print(dic_i)
        # row_ = []
        # for c in dic_i['centroid']:
        #     # row_.append({'label': dic_i['label'],'length': dic_i['length'],'start_': dic_i['start_'],'centroid': c,'grid': g.tolist()})  # 将 NumPy 数组转换为列表
        #     print(row_)
        df_i1 = pd.DataFrame.from_dict(dic_i)
        return df_i1
        #print(df_i1)
# def time_con(row1,df):
#     row1_set = set(tuple(i) for i in row1['grid'])
#     #print(len(row1_set))
#     L = []
#     for _,row2 in df.iterrows():
#         row2_set = set(tuple(i) for i in row2['grid'])
#         # print(row1_set,row2_set)
#         # l_2 = [it for it in row1_set if it in row2_set]#
#         # L.append(l_2)
#     # print(L)
#         if row1_set & row2_set:
#             # print(row2,row2_set)
#             row1['label'] = row2['label']
#
#         else:
#             #print(l_2,row1_set,row2_set)
#             row1['label'] = row1['label']
#     return row1['label']
structure_8 = np.ones((3,3))
n,k,t = 1,0,1
df_tem2 = pd.DataFrame()
df_tem3 = pd.DataFrame()
df_i4 = pd.DataFrame()
for i,t_i in enumerate(fd_ds.time):
# for i in range(10):
    l_i,l_1= [] , []
    #if i == 0:
    fd_i = fd_np[:,:,i]
    labeled_i, num_features = label(fd_i, structure=structure_8)
    unique_label = np.unique(labeled_i)
    #print(labeled_i,unique_label)
    for label_i in unique_label:
        dic_i = {}
        cord_l, x_l, y_l, pct_l = [], [], [], []
        if label_i == 0:
            dic_i['label'] = 0  # list(zip(row_i,col_i))
            dic_i['grid'] = []
            dic_i['length'] = 0
            dic_i['start_'] = 0
            dic_i['intensity'] = []
            dic_i['centroid'] = [[]]
            # if i == 0:
            dic_i['total_grid'] = []
            l_i.append(dic_i)
            #print(l_i)
        else:
            row_i,col_i = np.where(labeled_i == label_i)
            cords = np.argwhere(labeled_i == label_i)
            if len(cords) >= 4:
                #Calculate centroid  &  intensity

                for cord_i in cords:
                    lon_i,lat_i = lon[cord_i[1]],lat[cord_i[0]]
                    sm_i= sm[cord_i[0],cord_i[1],i]
                    pct_i = (40 - sm_i)*0.01
                    # if pct_i < 0:
                    #     print(sm_i,cord_i[1],lon_i,cord_i[0],lat_i)
                    x_i, y_i = pct_i * lon_i, pct_i*lat_i
                    x_l.append(x_i),y_l.append(y_i),pct_l.append(pct_i)
                pct,q,p = sum(pct_l),sum(x_l),sum(y_l)
                cen_x,cen_y = round(q / pct,2),round(p / pct,2)
                int = round(pct / len(cords),2)

                    #cord_l.append([cen_y, cen_x])
                #print(cen_x,cen_y)

                dic_i['label'] = n#list(zip(row_i,col_i))
                dic_i['grid'] = cords
                dic_i['length'] = 1
                dic_i['start_'] = i + 1
                dic_i['intensity'] = [int]
                dic_i['centroid'] = [[cen_x,cen_y]]
                # if i == 0:
                dic_i['total_grid'] = [cords]
                l_i.append(dic_i)
                n += 1

    if len(unique_label) == 1:
        print(l_i)
    df_i = pd.json_normalize(l_i)
    #print(l_i,unique_label)
    if i == 0:
        df_tem2 = df_i
        #print(df_tem2)
        #df_i = pd.DataFrame.from_dict(dic_i)
        #print(df_tem)
    #df_i.to_csv(r'D:\FD\df_%02d.csv'%(i))
    #else:#if i != 3284:
    #print(df_tem)
    #fd_i_1 = fd_np[:, :, i]
    #labeled_i_1, num_features1 = label(fd_i_1, structure=structure_8)
    #unique_label_1 = np.unique(labeled_i_1)
    # for label_i in unique_label_1:
    #     dic_i = {}
    #     if label_i == 0:
    #         continue
    #     else:
    #         cords = np.argwhere(labeled_i_1 == label_i)
    #         if len(cords) >= 4:
    #else:
                    #dic_i['label'] = n  # list(zip(row_i,col_i))
                    #dic_i['grid'] = cords
                    #l_1.append(dic_i)
                    #n += 1
    # print(l_i)
                    #df_i_1 = pd.json_normalize(l_1)
    # print(df_i_1)
    # df_i = pd.DataFrame.from_dict(dic_i)
    if i == 1:# same_label doesn't exist between 1&2 pentad
        df_i[['label','length','start_','intensity','centroid','total_grid','memo']] = df_i.apply(lambda row1 :time_con(row1,df_tem2) , axis=1,result_type='expand')
        df_tem3 = df_i#pd.concat([df_tem3,df_i])
        #print(df_tem3)
    elif i > 1:
        df_i[['label','length','start_','intensity','centroid','total_grid','memo']] = df_i.apply(lambda row1: time_con(row1, df_tem3), axis=1,result_type='expand')
        df_i3,m_l = same_label(df_i)
        # print(df_i3)
        df_i2 = event_(df_tem3,df_i3,m_l)
        df_tem3 = df_i3  # pd.concat([df_tem3,df_i])
        #print(df_tem3)
        df_i4 = pd.concat([df_i4,df_i2])
        #print(df_i4)
df_i4.to_csv(r'D:\FD\sd30_3d2.csv')


    #print(df_tem3,df_i2)

    # if (df_i['label'] > k).any():
    #     dic_i['length'] = 1
    #     l_i.append(dic_i)
    #     df_i = pd.json_normalize(l_i)
    # elif (df_i['label'] <= k).any():
    #     t += 1
    #     dic_i['length'] = t
    #     l_i.append(dic_i)
    #     df_i = pd.json_normalize(l_i)
    # df_tem = pd.concat([df_tem1, df_i])
    # #print(df_i)
    # k += num_features
    # #df_i_1.to_csv(r'D:\FD\df_1_%02d.csv'%(i))
    # #print(df_i_1)