# -*- coding：utf-8 -*-
import pandas as pd
import numpy as np
import xarray as xr
import ast
from scipy.ndimage import label
from collections import Counter
from itertools import zip_longest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import geopandas as gpd
from shapely.geometry import Point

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

# def flatten(lst):
#     result = []
#     for item in lst:
#         if isinstance(item, list):
#             result.extend(flatten(item))  # 递归调用
#         else:
#             result.append(item)
#     return result
# def transform(lst):
#     result = []
#     for item in lst:
#         if isinstance(item, list):
#             result.append(transform(item))  # 递归处理嵌套列表
#         else:
#             result.append(item)
#     # 处理到达最内层时，创建新的列表包含非列表元素，且需要保持位置
#     return result if isinstance(lst, list) else lst
def add_elements(a, b):
    # If both are numbers, simply add them
    #print(a,b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a
    # If both are lists, apply the operation element-wise
    elif isinstance(a, list) and isinstance(b, list):
        return round(sum([x * y for x, y in zip(a, b)]) / (sum(b)), 2)
def add_element2(a, b, x):
    # If both are numbers, simply add them
    #print(a,b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and isinstance(x, (int,float)):
        return x
    # If both are lists, apply the operation element-wise
    elif isinstance(a, list) and isinstance(b, list) and isinstance(x, (list)):
        return round(sum([m * n * k for m, n, k in zip(a, b, x)]) / (sum([m * n for m, n in zip(a, b)])), 2)
# def add_element1(a):
#     # If both are numbers, simply add them
#     #print(a,b)
#     if isinstance(a, (int, float)):
#         return a
#     # If both are lists, apply the operation element-wise
#     elif isinstance(a, list):
#         return sum(a)

# def flatten_nested_lists(lst):
#     # 用于存放展开后的列表
#     flattened_list = []
#     #print(lst)
#     for element in lst:
#         if isinstance(element, list) and all(isinstance(sub_ele1, np.number) for sub_ele1 in element):
#             # 如果元素是列表，则递归展开并添加结果
#             flattened_list.append(element)
#             #print(flattened_list)
#         else:
#             # 如果不是列表，直接添加到结果中
#             # flattened_l1 = []
#             # for sub_ele1 in element:
#             #     if isinstance(sub_ele1,np.number):
#             #         flattened_l1.append(sub_ele1)
#                 #elif isinstance(sub_ele1,list):
#
#             flattened_list.append(flatten(element))
#             #print(flattened_list)
#     return flattened_list

# def flatten_to_coordinates(lst):
#     # 用于存放展开到坐标级别的列表
#     flattened_list = []
#     #print(lst)
#     for element in lst:
#         if isinstance(element, list):
#             # 判断当前元素是否是坐标（即形如 [[x, y], [x1, y1]] 的列表）
#             if (isinstance(sub_element, list)for sub_element in element) and all(isinstance(sub_ele2, np.number) for sub_element in element for sub_ele2 in sub_element):#and len(sub_element) == 2
#                 # 这是坐标形式，不展开，直接添加到结果
#                 #print(element)
#                 flattened_list.append(element)
#             else:#if all(isinstance(sub_element, list) and isinstance(sub_ele2, list) for sub_element in element for sub_ele2 in sub_element):
#                 # 否则继续递归展开，直到展开成坐标结构
#                 flattened_list.append(transform(element))
#         # else:
#         #     # 如果不是列表，直接添加到结果中
#         #     flattened_list.append(element)
#     return flattened_list
# def flatten_to_coordinates1(lst):
#     # 用于存放展开到坐标级别的列表
#     flattened_list = []
#     print(lst)
#     for element in lst:
#         if isinstance(element, list):
#             # print(f"element: {element}, type: {type(element)}")
#             # for sub_element in element:
#             #     print(f"sub_element: {sub_element}, type: {type(sub_element)}")
#             #     for sub_ele2 in sub_element:
#             #         print(f"sub_ele2: {sub_ele2}, type: {type(sub_ele2)}")
#             #         if isinstance(sub_ele2, list):
#             #             for sub_ele3 in sub_ele2:
#             #                 print(f"sub_ele3: {sub_ele3}, type: {type(sub_ele3)}")
#             # 判断当前元素是否是坐标（即形如 [[x, y], [x1, y1]] 的列表）
#             if (isinstance(sub_element, list) for sub_element in element) and (isinstance(sub_ele2, list)for sub_element in element for sub_ele2 in sub_element) and all(isinstance(sub_ele3,np.number) for sub_element in element for sub_ele2 in sub_element for sub_ele3 in sub_ele2):#and len(sub_ele2) == 2
#                 # 这是坐标形式，不展开，直接添加到结果)
#                 #print(element)
#                 flattened_list.append(element)
#                 #print(flattened_list)
#             else:#if all(isinstance(sub_element, list) and isinstance(sub_ele2, list) and isinstance(sub_ele3, list) for sub_element in element for sub_ele2 in sub_element for sub_ele3 in sub_ele2):
#                 # 否则继续递归展开，直到展开成坐标结构
#                 #print(flattened_list)
#                 flattened_list.extend(flatten_to_coordinates1(element))
#                 #print(flattened_list)
#         # else:
#         #     # 如果不是列表，直接添加到结果中
#         #     flattened_list.append(element)
#     #print(flattened_list)
#     return flattened_list
def merge_list(L):
    #l1, l2, l3, l4 = [], [], [], []
    L1 = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['i_col'][::-1] for L_i in L], fillvalue=None)][::-1]#list
    #print(L1,L1[0])
    L2 = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['grid_col'][::-1] for L_i in L], fillvalue=None)][::-1]
    #l31 = [str(L_i['g_col'][::-1]).replace('\n ', '').replace('      ','').replace(' ','')for L_i in L]#.replace('[  ', '[ ').replace('[ ', '['),  .replace('        ',' ')  .replace('  ', ' ')   .replace('        ', '     ')  .replace('        ','').replace('  ',',')
    #l32 = ast.literal_eval(l31)
    L3 = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['g_col'][::-1] for L_i in L], fillvalue=None)][::-1]
    L4 = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['x_col'][::-1] for L_i in L], fillvalue=None)][::-1]
    L5 = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['y_col'][::-1] for L_i in L], fillvalue=None)][::-1]
    l1 = [add_elements(a, b) for a, b in zip(L1, L3)]
    l2 = [sum(i,[]) for i in L2 ]#
    half_ = len(l2[-1]) // len(L)#2
    l2[-1] = l2[-1][:half_]
    #print(l2)

    #l11 = [sum(i) if i != L1[-1] else i[0] for i in L1]
    #l3 = [add_element1(a) for a in L3]
    l3 = [sum(i) if i != L3[-1] else i[0] for i in L3]
    l4 = [add_element2(a,b,c) for a,b,c in zip(L1,L3,L4)]
    l5 = [add_element2(a, b, c) for a, b, c in zip(L1, L3, L5)]
    #print(L3,l31)
    #print(l31)
    #print(L,L1,L3)
    #L4 = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['lat_col'][::-1] for L_i in L], fillvalue=None)][::-1]
    #print(L,L1,L2,L3)
    # for ind_, li in enumerate(L1):
    #     if isinstance(li,list):
            # for ind_2, i1 in enumerate(li):
            #     if isinstance(i1,list):
    # l1.append(flatten_nested_lists(L1))
    # #print(l1,l1[-1])
    # half_int_len = len(l1[0][-1]) // 2
    # l1[0][-1] = l1[0][-1][:half_int_len]
    #print(l1[-1])
    #for ind_, li in enumerate(L2):
        # for ind_2, i2 in enumerate(li):
        #     if isinstance(i2, list):
        #         l2_1 = []
    # for ind_, li in enumerate(L2):
    #     if isinstance(li, list):
    #         # for ind_2, i1 in enumerate(li):
    #         #     if isinstance(i1,list):
    #l2.append(flatten_to_coordinates(L2))
    # #print(l2[-1])
    #l2[-1] = l2[-1][0]
    #print(l2)
    #for ind_, li in enumerate(L3):
    # for ind_, li in enumerate(L3):
    #     if isinstance(li, list):
    #         # for ind_2, i1 in enumerate(li):
    #         #     if isinstance(i1,list):
    #l3.append(flatten_nested_lists(L3))
    #print(l3)
    # #print(flatten_nest ed_lists(L3),flatten_nested_lists(L3)[-1])
    #half_g_len = len(l3[0][-1]) // 2
    #l3[0][-1] = l3[0][-1][:half_g_len]#list(set(l3[0][-1]))
    #print(l1,l3)
    #print(l3)
    # l4.append(flatten_nested_lists(L4))
    # half_lat_len = len(l4[0][-1]) // 2
    # l4[0][-1] = l4[0][-1][:half_lat_len]
    #l4[-1] = l4[-1][0]
    #print(l4)
    #print(l1,l3)
    return l1, l2, l3, l4, l5

    #if isinstance([i1 for li in L1 for i1 in li ] , list):

    #for li in  :

#mask grid fd
fd_df = pd.read_csv(r'D:\yilw\FD\file_re\drought_event_protype\fd_1979_6.csv',index_col=0, header=0)
fd_ds = xr.open_dataset(r'D:\yilw\FD\data_\1979_per_alltime.nc')
fd_np = np.zeros((len(fd_ds.lat),len(fd_ds.lon),len(fd_ds.time)))#ds--Dimensions:      (lat: 81, lon: 121, time: 3285)
fd_df['fd.start'] = fd_df['fd.start'].apply(convert_to_list)
fd_df['fd.end'] = fd_df['fd.end'].apply(convert_to_list)
lon, lat, sm = fd_ds['lon'].values,fd_ds['lat'].values,fd_ds['sm'].values

shp_ = gpd.read_file(r'D:\yilw\FD\data_\Ytz_upper\Ytz_upper_Union0115_Dissolve.shp')#Ytz_upper_Union0115_Dissolve  Export_Output
shp_1 = shp_.to_crs(epsg=4326)
boundary_ = shp_1.geometry.unary_union
bounds_ = shp_1.geometry.iloc[0]
#print(bounds_.bounds)
mask_np = np.zeros((len(fd_ds.lat),len(fd_ds.lon)), dtype=bool)
for i,lat_i in enumerate(fd_ds.lat):
    for j, lon_j in enumerate(fd_ds.lon):
        pi_ = Point(lon_j, lat_i)
        mask_np[i,j] = boundary_.contains(pi_)
        # if mask_np[i,j]:
        #     print(mask_np[i,j])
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
                fd_np[i,j,i1:i2] = 1
#print(fd_np[36:44,60,330])
# fd_mask1 = xr.Dataset(fd_np,coords=fd_ds.coords)
mask_3d = np.broadcast_to(mask_np[:,:,np.newaxis], fd_np.shape)
fd_np1 = np.where(mask_3d, fd_np, 0)

#Contiguous Drought Area  & cluster
m = 0
def time_con(row1,df):
    global m
    row1_set = set(tuple(i) for i in row1['grid'])
    L = []
    for _,row2 in df.iterrows():
        #print(row2['label'])
        row2_set = set(tuple(i) for i in row2['grid'])
        #print(row2_set)
        dic_l = {}
        # l_2 = [it for it in row1_set if it in row2_set]#row1_set & row2_set:
        # print(l_2)
        # L.append(l_2)
        # print(L)
        # if row2_set:
        #     if (len(row1_set & row2_set) / len(row2_set)) * 100 >= 1.6: #
        if len(row1_set & row2_set) >= 1:#
                l_2 = list(row1_set & row2_set)
                dic_l['l_col'] = l_2
                dic_l['val_col'] = row2['label']
                dic_l['grid_col'] = row2['grid1'] + row1['grid1']
                #print(dic_l['grid_col'])
                dic_l['t_col'] = row1['length'] + row2['length']
                dic_l['s_col'] = row2['start_']
                #print(row2['centroid'],row1['centroid'])
                #row2['centroid'].append(row1['centroid'][0])
                #g_l = [list(row2['grid'])] + [list(row1['grid'])]#[i5] for i5 in row1['grid']
                #print([list(row2['grid'])]+[list(row2['grid'])],[list(row2['grid'])][0]+[list(row2['grid'])][0])
                #print([list(row2['grid'])]+[list(row2['grid'])],[list(row2['grid'])][0],row2['grid'],list(row2['grid']))
                #print(row2['intensity'],row2['label'])
                dic_l['i_col'] = row2['intensity'] + row1['intensity']
                #dic_l['c_col'] = row2['centroid'] + row1['centroid']
                # dic_l['lon_col'] = row2['total_grid_lon'] + row1['total_grid_lon']
                # dic_l['lat_col'] = row2['total_grid_lat'] + row1['total_grid_lat']
                dic_l['g_col'] = row2['total_grid'] + row1['total_grid']#list(row2['grid'])
                dic_l['x_col'] = row2['centroid_x'] + row1['centroid_x']
                dic_l['y_col'] = row2['centroid_y'] + row1['centroid_y']
                #print(row2['label'], row2['total_grid'], row1['total_grid'], dic_l['g_col'])
                #dic_l['m_col'] = [row1['label']]
                L.append(dic_l)
    #print(L)
    if L:

        if len(L) == 1:
            row1['label'] = L[0]['val_col']
            row1['grid1'] = L[0]['grid_col']
            row1['length'] = L[0]['t_col']
            row1['start_'] = L[0]['s_col']
            row1['intensity'] = L[0]['i_col']
            #row1['centroid'] = L[0]['c_col']
            # row1['total_grid_lon'] = L[0]['lon_col']
            # row1['total_grid_lat'] = L[0]['lat_col']
            #print(L[0]['lon_col'])
            row1['total_grid'] = L[0]['g_col']
            row1['centroid_x'] = L[0]['x_col']
            row1['centroid_y'] = L[0]['y_col']
            row1['memo_'] = []#L[0]['m_col']
            #row1['memo_self'] = L[0]['m_col']
            #print(row1)
            #row1['grid'] = L[0]['g_col']
        if len(L) > 1:
            #print(L)
            m += 1
            i_l, grid_l, g_l, x_l, y_l = merge_list(L)
            #print(row2['label'],len(grid_l),grid_l)
            row1['label'] = min([L_i['val_col'] for L_i in L])
            row1['grid1'] = grid_l
            row1['length'] = max([L_i['t_col'] for L_i in L])
            row1['start_'] = min([L_i['s_col'] for L_i in L])
            #print(g_l)
            row1['intensity'] = i_l#[list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['i_col'][::-1] for L_i in L], fillvalue=None)][::-1]
            #print(row1['intensity'])
            #row1['total_grid_lat'] = y_l#[list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['c_col'][::-1] for L_i in L], fillvalue=None)][::-1]
            #row1['centroid'] = c_l#[list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['g_col'][::-1] for L_i in L], fillvalue=None)][::-1]  # list or most
            # row1['total_grid_lon'] = lon_l[0]
            # row1['total_grid_lat'] = lat_l[0]
            row1['total_grid'] = g_l
            row1['centroid_x'] = x_l
            row1['centroid_y'] = y_l
            #print(g_l)
            #print(row1['total_
            #print(row1['total_grid_lon'])
            #print(row1['label'],[L_i['val_col'] for L_i in L],[L_i['t_col'] for L_i in L],lon_l,lon_l[0])
            row1['memo_'] = [i['val_col'] for i in L if i != row1['label']]
            #print(row1['intensity'])
        #     max_len = max(len(i['l_col']) for i in L)
        #     length_i = [i for i in L if len(i['l_col']) == max_len]
        #     # long = max(enumerate(L) , key=lambda  x: x[1]['l_col'])
        #     # long_i = long[0]
        #     #print(length_i)
        #     #long_col = long[1]
        #     if len(length_i) == 1:
        #         row1['label'] = length_i[0]['val_col']
        #         row1['length'] = [L_i['t_col'] for L_i in L]
        #         row1['start_'] = [L_i['s_col'] for L_i in L]
        #         row1['intensity'] = [L_i['i_col'] for L_i in L]
        #         row1['centroid'] = [L_i['c_col'] for L_i in L]
        #         row1['total_grid'] = [L_i['g_col'] for L_i in L]  # list or most
        #         m_1 = [i for i in L if i not in length_i]
        #         row1['memo_'] = [i['val_col'] for i in m_1]#length_i[0]['m_col'] + [i['val_col'] for i in m_1]
        #         #row1['memo_self'] = L[0]['m_col']
        #         #print(m_1,row1)
        #     elif len(length_i) > 1:
        #         time_long = max(enumerate(L), key=lambda x: x[1]['t_col'])
        #        # print(time_long)
        #         row1['label'] = L[time_long[0]]['val_col']
        #         row1['length'] = [L_i['t_col'] for L_i in L]
        #         row1['start_'] = [L_i['s_col'] for L_i in L]
        #         row1['intensity'] = [L_i['i_col'] for L_i in L]
        #         row1['centroid'] = [L_i['c_col'] for L_i in L]
        #         row1['total_grid'] = [L_i['g_col'] for L_i in L]  # list or most
        #         m_1 = [i for i in L if i not in time_long]
        #         row1['memo_'] = [i['val_col'] for i in m_1]#L[time_long[0]]['m_col'] + [i['val_col'] for i in m_1]
        #         # print(row1)
        #
        # #print(l_2)
    else:
        row1['label'] = row1['label']
        row1['grid1'] = row1['grid1']
        row1['length'] = row1['length']
        row1['start_'] = row1['start_']
        row1['intensity'] = row1['intensity']
        #row1['centroid'] = row1['centroid']
        # row1['total_grid_lon'] = row1['total_grid_lon']
        # row1['total_grid_lat'] = row1['total_grid_lat']
        row1['total_grid'] = row1['total_grid']
        row1['centroid_x'] = row1['centroid_x']
        row1['centroid_y'] = row1['centroid_y']
        row1['memo_'] = []
        #print(row1)
    #df_i = pd.concat([df_i,row1])
    #print(row1['label'])
    return row1['label'],row1['grid1'],row1['length'],row1['start_'],row1['intensity'],row1['total_grid'],row1['centroid_x'],row1['centroid_y'],row1['memo_']

def same_label(df):
    #print(df)
    l_ = df['label'].values
    counts = Counter(l_)
    l_l = [i for i,c_i in counts.items() if c_i > 1]
    #print(l_l)
    # print(l_l)
    memo_2 = []
    merge_df1, df_remaining = pd.DataFrame(), pd.DataFrame()
    for i in l_l:
        #memo_2.append(i)
        #print(i,l_l)
        row4 = df[(df['label'] == i)]
        i_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i[::-1] for L_i in row4['intensity'].values], fillvalue=None)][::-1]
        g_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i[::-1] for L_i in row4['total_grid'].values], fillvalue=None)][::-1]
        x_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i[::-1] for L_i in row4['centroid_x'].values], fillvalue=None)][::-1]
        y_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i[::-1] for L_i in row4['centroid_y'].values], fillvalue=None)][::-1]
        # if len(grid_l) <= 15:
        #print(row4['memo'].values)
        if all(len(subli) == 0 for subli in row4['memo'].values):
            last_ele = [ele1 for ele in row4['grid1'].values for ele1 in ele[-1]]
            l2 = row4['grid1'].values[0][:-1]
            l2.append(last_ele)
            # print(last_ele)
            # print(l2)
        else:
            #print(row4['grid1'].values)
            grid_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i[:-1][::-1] for L_i in row4['grid1'].values], fillvalue=None)][::-1]
            l1,l2,l4 = [],[],[]
            #print(g_l)
            last_ele = [ele1 for ele in row4['grid1'].values for ele1 in ele[-1]]
            for subli in grid_l:
                #print(len(subli))
                for ind_, ele in enumerate(subli):
                    #print(ele)
                    if ele != subli[0]:
                        l3 = [ele1 for ele1 in ele if ele1 not in subli[0]]
                        subli[0] += l3
                        #l2.append(row4['grid1'].values[0][:-1][::-1][ind_])
                        #print(subli[0])
                l2.append(subli[0])
            l2.append(last_ele)
            #print(len(l2))
            #print(row4['memo_'].values[1][-1])
            #print(max(len(li) for li in row4['grid1'].values))
            #print(len(l2))
            #print(grid_l)
        # if all(li[:-1] == row4['grid1'].values[0][:-1] for li in row4['grid1'].values):
        #     l2 = row4['grid1'].values[0][:-1] + [sum(li[-1],[]) for li in row4['grid1'].values]
        #     print(len(l2))
        # else:
        #     l2 = [sum(i, []) for i in grid_l]
        #     print(len(l2))
        # 合并筛选的数据为一行
        dic_i4 = {}
        dic_i4['label'] = row4['label'].min()
        dic_i4['grid'] = [ele1 for ele in row4['grid'].values for ele1 in ele]
        dic_i4['grid1'] = l2
        #print(row4['grid1'].values)
        dic_i4['length'] = row4['length'].max()
        dic_i4['start_'] = row4['start_'].min()
        dic_i4['intensity'] = [add_elements(a, b) for a, b in zip(i_l, g_l)]
        dic_i4['total_grid'] = [sum(i) if i == g_l[-1] else i [0] for i in g_l]
        dic_i4['centroid_x'] = [add_element2(m,n,k) for m,n,k in zip(i_l,g_l,x_l)]
        dic_i4['centroid_y'] = [add_element2(m, n, k) for m, n, k in zip(i_l, g_l, y_l)]
        #print(row4['grid'].values,row4['total_grid'].values,dic_i4['total_grid'])
        dic_i4['memo'] = [ele1 for ele in row4['memo'].values for ele1 in ele ]#if ele1 != dic_i4['label']
        #print(dic_i4['grid'],dic_i4['grid'])
        # if i == 1:
        #     print(i_l,g_l,dic_i4['grid'])
        # for i1 , col_i1 in enumerate(row4.columns):
        #     if i1 == 0 or i1 == 3:
        #         dic_i4[col_i1] = row4[col_i1].min()
        #     elif i1 == 2:
        #         dic_i4[col_i1] = row4[col_i1].max()
        #     elif i1 == 4 or i1 == 5:
        #         #print(col_i1,row4[col_i1].values)
        #         dic_i4[col_i1] = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i[::-1] for L_i in row4[col_i1].values], fillvalue=None)][::-1]
        #         #print(dic_i4[col_i1])
        #     elif i1 == 1 or i1 == 6:
        #         dic_i4[col_i1] = [ele1 for ele in row4[col_i1].values for ele1 in ele]
        #merged_data = {col: row4[col].min() if i1 == 0 else row4[col].iloc[::-1].tolist() for i1, col in enumerate(row4.columns)}
        #print(dic_i4,merged_data)
        #merged_df = pd.json_normalize(dic_i4)
        merged_df = pd.DataFrame([dic_i4])
        #print(merged_df['intensity'].values,merged_df['total_grid'].values)
        #print(row4['label'].iloc[0],merged_df['label'].values,merged_data)
        # 从原始 DataFrame 中删除筛选出的部分
        df = df.drop(row4.index)
        #print(df['label'].values)
        # 将合并后的数据添加回原 DataFrame
        merge_df1 = pd.concat([merge_df1, merged_df], ignore_index=True)
    result_df = pd.concat([df, merge_df1])
        #print(merge_df1['label'])
    #print(result_df['label'].values)
        # print(i)
        # s1 = 1
        # L = []
        # for i1,row_i in row4.iterrows():
        #     dic_i = {}
        #     # print(i1)
        #     #if set(tuple(i3) for i3 in row_i['total_grid'] [-1]) & set(tuple(i3) for i3 in row_i['total_grid'] [-2]):
        #     # df.loc[i1, 'label'] = round(i + s1 * 0.1, 1)
        #     # print(type(i))
        #     # if type(i) == np.int64:
        #     #     df.loc[i1,'label'] = round(i + s1*0.1,1)
        #     # elif type(i) == np.float64:
        #     df.loc[i1, 'label'] = str(i) + '_%d'%s1#round(i + s1 * 0.001, 3)
        #     #print(row_i)#,row4['total_grid'].values
        #     s1 += 1
            #print(row_i['grid'],row_i['total_grid'][-2])
        #     l_3 = [i2 for i2 in row_i['grid'] if i2 in row_i['total_grid'][-2]]
        #     dic_i['val_col'] = i1
        #     dic_i['overlap_g'] = l_3
        #     L.append(dic_i)
        #     #print([i2 for i2 in row_i['grid']])
        #     #print([i3 for i3 in row_i['total_grid'][-2]])
        # max_len = max(len(i3['overlap_g']) for i3 in L)#
        # len_i = [i4 for i4 in L if len('overlap_g') == max_len]
        # if len_i:
        #     #print(len_i)
        #     #if len(len_i) == 1:
        #     i5 = len_i[0]['val_col']
        #     l_4 = [i6 for i6,row_i in row4.iterrows() if i6 != i5]
        #     for i7 in l_4:
        #         #print(df.loc[i7,'grid'])
        #         #print(df.loc[i7, 'total_grid'],df.loc[i7, 'total_grid'][-1])
        #         #print(df.loc[i7, 'centroid'][-1])
        #         #df.at[i7, 'label'] = [df.loc[i7, 'memo_'][0]]
        #         df.at[i7,'total_grid'] = [df.loc[i7,'total_grid'][-1]]#
        #         df.loc[i7,'start_'] = df.loc[i7,'length'] + df.loc[i7,'start_'] - 1
        #         df.loc[i7, 'length'] = 1
        #         df.at[i7, 'intensity'] = [df.loc[i7, 'intensity'][-1]]
        #         df.at[i7,'centroid'] = [df.loc[i7,'centroid'][-1]]
    #print(result_df['grid'].values)
    return result_df, memo_2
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
def row_nested(df,mother_row,l1,l2):
    for mi in mother_row['memo'].values[0]:
        if (mi != mother_row['label'].values).any() and (mi in df['label'].values):  # 布尔值需要any，bool不需要
            child_row = df[df['label'] == mi]
            l1.append(child_row), l2.append(child_row.index[0])
            if len(child_row['memo'].values[0]) == 0:
                continue
            else:
                row_nested(df,child_row,l1,l2)
    return l1,l2

def split_label(df):
    df1 = df
    m_ = df['memo'].values
    merged_df1 = pd.DataFrame()
    idx_used = []
    for ind5, m5 in enumerate(m_):
        #print(len(df), ind5)
        m_l5 = []
        if ind5 not in idx_used:
            if len(m5) == 0:#all(len(subli) == 0 for subli in m5)
                continue
            else:
                row51 = df.iloc[[ind5]]
                m_l5.append(row51)
                m_l5, idx_used = row_nested(df, row51, m_l5, idx_used)
                # for sublli in m5:
                #     #if sublli:
                #         #for sublli1 in sublli:
                #     if (sublli != row51['label']).any() and (sublli in df['label'].values):#布尔值需要any，bool不需要
                #         row52 = df[df['label'] == sublli]
                #         m_l5.append(row52)
                        # last_ele1 = [ele1 for ele in row52['grid1'].values for ele1 in ele[-1]]
                        # l5 = [last_ele2 for last_ele2 in last_ele1 if last_ele2 not in last_ele]
                        # last_ele += l5
                        #if len(m_l5) > 1:
                        #df1 = df1.drop(row52.index)
                        #df1 = df1[df1['label'] != sublli]
                if len(m_l5) > 1:
                    # i_l = [mli['intensity'].values[0][-1] for mli in m_l5]
                    # g_l = [mli['total_grid'].values[0][-1] for mli in m_l5]
                    # x_l = [mli['centroid_x'].values[0][-1] for mli in m_l5]
                    # y_l = [mli['centroid_y'].values[0][-1] for mli in m_l5]
                    # grid_l = [mg5 for mli in m_l5 for mg5 in mli['grid1'].values[0][-1]]
                    # #print(grid_l)
                    # #print(grid_l[0])
                    # i5g1, i5i1, i5t1, i5cx1, i5cy1 = m_l5[0]['grid1'].values[0][:-1], m_l5[0]['intensity'].values[0][:-1],  m_l5[0]['total_grid'].values[0][:-1], m_l5[0]['centroid_x'].values[0][:-1], m_l5[0]['centroid_y'].values[0][:-1]
                    # i5g2, i5i2, i5t2, i5cx2, i5cy2 = grid_l, round(sum(a*b for a, b in zip(i_l, g_l)) / sum(g_l), 2), sum(g_l), round(sum(a*b*c for a, b,c in zip(i_l, g_l,x_l)) / sum(a*b for a, b in zip(i_l, g_l)), 2), round(sum(a*b*c for a, b,c in zip(i_l, g_l,y_l)) / sum(a*b for a, b in zip(i_l, g_l)), 2)
                    # #print(i5g1)
                    #
                    # #print(i5i1 + [i5i2])
                    # dic_i4 = {}
                    # dic_i4['label'] = row51['label'].values[0]
                    # dic_i4['grid'] = [ele2 for ele in m_l5 for ele1 in ele['grid'].values for ele2 in ele1]
                    # dic_i4['grid1'] = i5g1 + [grid_l]
                    # # print(dic_i4['label'])
                    # # print(i5g1)
                    # # print(dic_i4['grid1'])
                    # dic_i4['length'] = row51['length'].values[0]#max([ele['length'] for ele in m_l5])
                    # dic_i4['start_'] = row51['start_'].values[0]#min([ele['start_'] for ele in m_l5])
                    # dic_i4['intensity'] = i5i1 + [i5i2]#m_l5[0]['intensity'] + [add_elements(a, b) for a, b in zip(i_l, g_l)]
                    # dic_i4['total_grid'] = i5t1+[i5t2]#[sum(i) if i == g_l[-1] else i[0] for i in g_l]
                    # dic_i4['centroid_x'] = i5cx1+[i5cx2]#[add_element2(m, n, k) for m, n, k in zip(i_l, g_l, x_l)]
                    # dic_i4['centroid_y'] = i5cy1+ [i5cy2]#[add_element2(m, n, k) for m, n, k in zip(i_l, g_l, y_l)]
                    # # print(row4['grid'].values,row4['total_grid'].values,dic_i4['total_grid'])
                    # dic_i4['memo'] = [ele2 for ele in m_l5 for ele1 in ele['memo'].values for ele2 in ele1]#[ele1 for ele in row4['memo'].values for ele1 in ele]  # if ele1 != dic_i4['label']
                    #print(m_l5)
                    i_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['intensity'].values[0][::-1] for L_i in m_l5], fillvalue=None)][::-1]
                    g_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['total_grid'].values[0][::-1] for L_i in m_l5], fillvalue=None)][::-1]
                    x_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['centroid_x'].values[0][::-1] for L_i in m_l5], fillvalue=None)][::-1]
                    y_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['centroid_y'].values[0][::-1] for L_i in m_l5], fillvalue=None)][::-1]
                    grid_l = [list(filter(lambda x: x is not None, items)) for items in zip_longest(*[L_i['grid1'].values[0][:-1][::-1] for L_i in m_l5], fillvalue=None)][::-1]
                    # print(g_l)
                    l1, l2, l4 = [], [], []
                    last_ele = [ele1 for ele in m_l5 for ele1 in ele['grid1'].values[0][-1]]
                    for subli in grid_l:
                        # print(len(subli))
                        for ind_, ele in enumerate(subli):
                            # print(ele)
                            if ele != subli[0]:
                                l3 = [ele1 for ele1 in ele if ele1 not in subli[0]]
                                subli[0] += l3
                        l2.append(subli[0])
                    l2.append(last_ele)
                    # 合并筛选的数据为一行
                    dic_i4 = {}
                    dic_i4['label'] = min(li['label'].values[0] for li in m_l5)
                    dic_i4['grid'] = [ele1 for ele in m_l5 for ele1 in ele['grid'].values[0]]
                    dic_i4['grid1'] = l2
                    # print(row4['grid1'].values)
                    dic_i4['length'] = max(li['length'].values[0] for li in m_l5)
                    dic_i4['start_'] = min(li['start_'].values[0] for li in m_l5)
                    dic_i4['intensity'] = [add_elements(a, b) for a, b in zip(i_l, g_l)]
                    dic_i4['total_grid'] = [sum(i) if i == g_l[-1] else i[0] for i in g_l]
                    dic_i4['centroid_x'] = [add_element2(m, n, k) for m, n, k in zip(i_l, g_l, x_l)]
                    dic_i4['centroid_y'] = [add_element2(m, n, k) for m, n, k in zip(i_l, g_l, y_l)]
                    # print(row4['grid'].values,row4['total_grid'].values,dic_i4['total_grid'])
                    dic_i4['memo'] = [ele1 for ele in m_l5 for ele1 in ele['memo'].values[0]]
                    merged_df = pd.DataFrame([dic_i4])
                    #print(merged_df['intensity'])
                    for m5i in m_l5:
                        row5i = df1[df1['label'] == m5i['label'].values[0]]
                        df1 = df1.drop(row5i.index)
                    # print(df['label'].values)
                    # 将合并后的数据添加回原 DataFrame
                    merged_df1 = pd.concat([merged_df1, merged_df], ignore_index=True)
        else:
            continue
    result_df = pd.concat([df1, merged_df1])
    #print(result_df)
    return result_df


def event_(df1,df2,memo_):
    dic_dfi = pd.DataFrame()
    l_1 = [i1 for i1 in df1['label']]
    l_2 = [i2 for i2 in df2['label']]
    print(l_1,l_2)

    l_4 = [i4 for i5 in df2['memo'].values if i5 for i4 in i5 ] + [i5 for i5 in memo_ if memo_]
    print(l_4)
    l_3 = [i3 for i3 in [i3 for i3 in l_1 if i3 not in l_2 ] if i3 not in l_4]#and (l_2 and l_4)
    #l_3 = [i3 for i3 in l_5 if i3 not in l_4]
    print(l_3)
    if l_3:
        # l_3 = list(l_2 - l_1)
        #print(l_3)
        for i in l_3:
            # if i in memo_:
            #     l_3.remove(i)
            #     continue
            dic_i = {}
            row3 = df1[(df1['label'] == i)]
            # print(row3['grid1'].values)
            # print(row3['grid1'].values[0])
            # if row3['memo'].values:
            #if len(row3['label'].values) > 1:
            #print(i, row3['length'].values)
            if (row3['length'] >= 4).any():
                print(i,row3['length'].values)
                dic_i['label'] = row3['label'].values[0]
                dic_i['grid1'] = row3['grid1'].values[0]
                dic_i['length'] = row3['length'].values[0]
                dic_i['start_'] = row3['start_'].values[0]
                dic_i['intensity'] = row3['intensity'].values[0]
                #dic_i['centroid'] = row3['centroid'].values[0]
                dic_i['total_grid'] = row3['total_grid'].values[0]
                dic_i['centroid_x'] = row3['centroid_x'].values[0]
                dic_i['centroid_y'] = row3['centroid_y'].values[0]
                #print(dic_i['label'],dic_i['start_'], dic_i['length'], len(dic_i['intensity']), len(dic_i['total_grid']), len(dic_i['centroid_x']), len(dic_i['centroid_y']))
                #print(dic_i['grid1'])
                # dic_i['total_grid_lon'] = row3['total_grid_lon'].values[0]
                # dic_i['total_grid_lat'] = row3['total_grid_lat'].values[0]
                #dic_i['grid'] = row3['total_grid'].values.item()
                #dic_i['label'] = row3['new_value_col']
                #print(row3['length'].values[0],len(row3['grid1'].values[0]),len(row3['total_grid'].values[0]))
                df_i = pd.DataFrame.from_dict(dic_i)
                dic_dfi = pd.concat([dic_dfi, df_i])

        # row_ = []
        # for c in dic_i['centroid']:
        #     # row_.append({'label': dic_i['label'],'length': dic_i['length'],'start_': dic_i['start_'],'centroid': c,'grid': g.tolist()})  # 将 NumPy 数组转换为列表
        #     print(row_)
                #print(len(dic_i['grid1']))

        print(dic_dfi)
        return dic_dfi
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
time_range = [t for t in range(0,7)]
df_tem2 = pd.DataFrame()
df_tem3 = pd.DataFrame()
df_i4 = pd.DataFrame()
#加入土壤湿度值来判断
smds = xr.open_dataset(r'D:\yilw\FD\data_\sm_3285.nc')

for i,t_i in enumerate(fd_ds.time):#fd_ds.time
#for i in range(3169,3285):
    l_i,l_1= [] , []
    #if i == 0:
    fd_i = fd_np1[:,:,i]
    #print(fd_i)

    #用shp范围内的格点

    #label判断连通性
    labeled_i, num_features = label(fd_i, structure=structure_8)
    unique_label = np.unique(labeled_i)

    #dbscan聚类
    # sm_da = smds['sm'].sel(time=t_i).values[fd_i == 1].reshape(-1,1)
    # drought_coords = np.argwhere(fd_i == 1)
    # if drought_coords.size != 0:
    #     s_ = StandardScaler()
    #     sm_da_scaler = s_.fit_transform(sm_da)
    #     #print(i, drought_coords.size)
    #     dbscan = DBSCAN(eps=0.2, min_samples=2)
    #     labels = dbscan.fit_predict(sm_da_scaler)
    #     unique_label = np.unique(labels)
    # else:
    #     unique_label = [-1]
    for label_i in unique_label:
        dic_i = {}
        cord_l, x_l, y_l, pct_l, lon_l, lat_l = [], [], [], [], [], []
        if label_i == 0:
            dic_i['label'] = 0  # list(zip(row_i,col_i))
            dic_i['grid'] = []
            dic_i['grid1'] = [[]]
            dic_i['length'] = 0
            dic_i['start_'] = 0
            dic_i['intensity'] = []
            #dic_i['centroid'] = []
            # dic_i['total_grid_lon'] = []
            # dic_i['total_grid_lat'] = []
            dic_i['total_grid'] = []
            dic_i['centroid_x'] = []
            dic_i['centroid_y'] = []
            l_i.append(dic_i)
            #print(l_i)
        else:
            #label法
            row_i,col_i = np.where(labeled_i == label_i)
            cords = np.argwhere(labeled_i == label_i).tolist()
            #print(cords)

            #dbscan法
            # cords = drought_coords[labels == label_i].tolist()
            # print(cords)
            if len(cords) >= 4:
                #Calculate centroid  &  intensity

                for cord_i in cords:
                    lon_i,lat_i = lon[cord_i[1]],lat[cord_i[0]]
                    sm_i= sm[cord_i[0],cord_i[1],i]
                    pct_i = (40 - sm_i) * 0.01
                    if pct_i < 0:
                        print(label_i, sm_i,cord_i[1],lon_i,cord_i[0],lat_i)
                    x_i, y_i = pct_i * lon_i, pct_i*lat_i
                    x_l.append(x_i),y_l.append(y_i),pct_l.append(pct_i),lon_l.append(lon_i),lat_l.append(lat_i)
                pct,q,p = sum(pct_l),sum(x_l),sum(y_l)
                cen_x,cen_y = round(q / pct,2),round(p / pct,2)
                int1 = round(pct / len(cords),2)
                #print(pct_l,lon_l,lat_l)
                cord_l.append([cen_y, cen_x])
                #print(cen_x,cen_y)

                dic_i['label'] = n#list(zip(row_i,col_i))
                dic_i['grid'] = cords
                dic_i['grid1'] = [cords]
                dic_i['length'] = 1
                dic_i['start_'] = i#i + 1
                dic_i['intensity'] = [int1]#np.array(pct_l)#
                #dic_i['centroid'] = [[cen_x,cen_y]]
                dic_i['total_grid'] = [len(cords)]
                dic_i['centroid_x'] = [cen_x]
                dic_i['centroid_y'] = [cen_y]
                #print(cords,[cords])
                # if i == 0:
                # dic_i['total_grid_lon'] = [lon_l]#np.array(lon_l)#
                # dic_i['total_grid_lat'] = [lat_l]#np.array(lat_l)#
                #print(dic_i['intensity'],dic_i['centroid'],dic_i['total_grid_lon'])
                l_i.append(dic_i)
                n += 1

    # if len(unique_label) == 1:
    #     print(l_i)
    df_i = pd.json_normalize(l_i)
    #print(df_i)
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
    elif i == 1:# same_label doesn't exist between 1&2 pentad
        df_i[['label','grid1','length','start_','intensity','total_grid','centroid_x','centroid_y','memo']] = df_i.apply(lambda row1 :time_con(row1,df_tem2) , axis=1,result_type='expand')  #'total_grid_lon','total_grid_lat'
        df_i31, m_l = same_label(df_i)
        df_i3 = split_label(df_i31)
        df_tem3 = df_i3  # pd.concat([df_tem3,df_i])
        #df_tem3 = df_i#pd.concat([df_tem3,df_i])
        #print(df_tem3)
    elif i >= 1:
        df_i[['label','grid1','length','start_','intensity','total_grid','centroid_x','centroid_y','memo']] = df_i.apply(lambda row1: time_con(row1, df_tem3), axis=1,result_type='expand')
        df_i31, m_l = same_label(df_i)
        df_i3 = split_label(df_i31)
        df_i2 = event_(df_tem3,df_i3,m_l)
        # if i >=3170:
        #     print(i)
        #     print(df_i3)
        #     print(df_i2)
        df_tem3 = df_i3  # pd.concat([df_tem3,df_i])
        df_i4 = pd.concat([df_i4,df_i2])
        #print(df_i4)
#print(df_i4['grid1'].values)
df_i4.to_csv(r'D:\yilw\FD\fd_3d改仅用长江上游shp内的格点_0115.csv')#r'D:\FD\sd18_3d2.csv.gz',compression='gzip'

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