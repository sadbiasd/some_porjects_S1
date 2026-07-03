# -*- coding：utf-8 -*-
import xarray as xr
import numpy as np
import pandas as pd
import ast
import geopandas as gpd
from shapely import geometry
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
#import statsmodels.api as sm

#df = pd.read_csv(r'D:\FD\file_re\sd_1979_5.csv',header=0,index_col=None)


#change pentad as year
# start_,length = df['start_'].values,df['length'].values
# yr_n = 0
# g_l1,g_l2 = [], []
# yr_i1,yr_l1 = start_ // 73, start_ % 73
# end_ = start_ + length - 1
# yr_i2,yr_l2 = end_ // 73, end_ % 73
# if yr_i2 == yr_i1:
#     df['year'] = yr_i1 + 1
#     yr_n += 1
# else:
#     ind_ = -yr_l2
#     g_l1 += [i2 for i2 in df['grid'][:ind_] if i2 not in g_l1]
#     g_l2 += [i2 for i2 in df['grid'][ind_:] if i2 not in g_l1]
#     if df['grid'] in g_l1:
#         df['year'] = yr_i1 + 1
#         yr_n += 1
#     elif df['grid'] in g_l2:
#         df['year'] = yr_i2 + 1
#         yr_n += 1


#pick the most region
# def most_region(row1,df):
#     for index, row in gdf.iterrows():
#         pt_i = geometry.Point(row1['lon'],row1['lat'])
#         if row['geometry'].contains(pt_i):
#             row1['bs_n'] = row['WRRNM']
#             ind_ = df[(df['lon'] == lon_i) & (df['lat'] == lat_i)].index
#             df = pd.concat([df,row1])
#     print(df)
#     return df
#
# lon1,lat1 = np.unique(df['lon'].values),np.unique(df['lat'].values)
# shp_file = r'D:\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\polygon_clip.shp'
# shp_file1 = r'D:\FD\data_\全国1_25万三级水系流域数据集\分区最终arc80\city_Clip.shp'
# gdf = gpd.read_file(shp_file)
# df1 = pd.DataFrame()
# for i1,lon_i in enumerate(lon1):
#     for i2,lat_i in enumerate(lat1):
#         pt_i = geometry.Point(lon_i,lat_i)
#         for index, row in gdf.iterrows():
#             #print(row)
#             if row['geometry'].contains(pt_i):
#                 #print(row['WRRNM'])
#                 row1 = df[(df['lon'] == lon_i) & (df['lat'] == lat_i)]
#                 row1['bs_n'] = row['WRRNM']#'WRRNM' ct_name
#                 df1 = pd.concat([df1,row1])
                #df.loc[(df['lon'] == lon_i) & (df['lat'] == lat_i), 'bs_n'] = row['WRRNM']
                #print(df[(df['lon'] == lon_i) & (df['lat'] == lat_i)])
                #con = np.isclose(df['lon'],lon_i) & np.isclose(df['lat'],lat_i)
                # ind_ = df[(df['lon'] == lon_i) & (df['lat'] == lat_i)].index
                #df.loc[con, 'bs_n'] = row['WRRNM']
                # break
    # if row['geometry'].contains(pt_i):
    #     print(row)
#df['bs_n'] = df.apply(lambda row1: most_region(row1),axis=1,result_type='expand')#.loc[(df['lon'] == lon_i) & (df['lat'] == lat_i),'bs_n'] = row['WRRNM']
# df2 = pd.DataFrame()
# df1 = df.apply(lambda row1: most_region(row1,df2),axis=1,result_type='expand')
#df1.to_csv(r'D:\FD\sd11_city-3d1.csv')
#df2 = df1.groupby(['bs_n'],as_index=False)['sd.freq'].mean()
#df2['mean'] = df2['freq'] / 4.5
#print(df2)
#df1.to_csv(r'D:\FD\sd10_basin-3d1.csv')
#df2.to_csv(r'D:\FD\sd11_basin-1d.csv')#,encoding="utf_8_sig"
#df2.to_csv(r'D:\FD\sd_city_2.csv')


#trend
# df = pd.read_csv(r'D:\FD\sd_6_1.csv',index_col=None,header=0)
# df= df.groupby(['bs_n'],as_index=False)['freq'].mean()
# df.to_csv(r'D:\FD\sd_basin3d.csv')
# print(df)

# df = pd.read_csv(r'D:\FD\fd11_city-3d1.csv',index_col=None,header=0)
# row = df[df['ct_n'] == '巴中市']
# roe1 = [0 if yr_i not in row['yr'].values else row[row['yr'] == yr_i]['freq'].values[0] for yr_i in range(1979,2024)]
# da1 = {'yr':np.arange(1979,2024),'f':roe1}
# df = pd.DataFrame(da1)
# s_s = StandardScaler()
# y_s = s_s.fit_transform(df['f'].values.reshape(-1,1)).flatten()
# x,y = df['yr'].values.reshape(-1,1),y_s
#
# model1 = LinearRegression()
# model1.fit(x,y)
# r2 = model1.score(x,y)
# X_sm = sm.add_constant(x) # 加入截距项
# model_sm = sm.OLS(y_s, X_sm).fit()
# print(model1.coef_,r2,model_sm.summary())

# df_1d = pd.read_csv(r'D:\FD\sd11_basin-1d1.csv',index_col=None,header=0)
# df_1d = df_1d.groupby(['yr'],as_index=False)['freq'].sum()
# #print(df_1d)
# x_ = df_1d['yr'].values - 1979
# s_s = StandardScaler()
# y_s = s_s.fit_transform(df_1d['freq'].values.reshape(-1,1)).flatten()
# x = x_.reshape(-1,1)
#
# model2 = LinearRegression()
# model2.fit(x,y_s)
# r2 = model2.score(x,y_s)
# print(model2.coef_,r2)
# X_sm = sm.add_constant(x) # 加入截距项
# model_sm = sm.OLS(y_s, X_sm).fit()

# 输出详细的模型摘要
#print(model_sm.summary())

#length
#3d




#for typical event
# df_3d = pd.read_csv(r'D:\FD\file_re\drought_event_protype\fd23_3d1.csv',header = 0, index_col = 0)
# ds = xr.open_dataset(r'D:\FD\data_\1979_per_alltime.nc')
# lon,lat = ds['lon'].values,ds['lat'].values
#
# unique_val1 = np.unique(df_3d['label'].values)
# l_,l_1 = [], []
# #判断空间上有无变化
# for i in unique_val1:
#     rowi = df_3d[df_3d['label'] == i]
#     g_l = []
#     indexes = rowi.index
#     for i1,r_i in rowi.iterrows():
#         n_i = [i2 for i2, r_i2 in enumerate(indexes) if r_i2 == i1][0]
#         pentad_ = df_3d.loc[i1,'start_'] + n_i
#         # yr_i1, yr_l1 = pentad_ // 73, pentad_ % 73
#         # df_3d.loc[i1,'year'] = 1979 + yr_i1
#         # df_3d.loc[i1, 'left_'] = yr_l1
#         grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#         grid_1 = grid_2.replace('\n ', ' ').replace(' ',',')
#         grid_ = ast.literal_eval(grid_1)
#         g_l.append(grid_)
#     if g_l.count(g_l[0]) == len(g_l):  #len(set(g_l)) == 1
#         l_.append(i)
# #print(df_3d)
# unique_val2 = [i for i in unique_val1 if i not in l_]
# unique_val_, unique_val = [], []
# s_l = []
# for i in unique_val2:
#     if '_' not in i:
#         unique_val.append(i)
#     else:
#         s_i = i.split('_')[0]
#         unique_val_.extend([s_i1 for s_i1 in [s_i] if s_i1 not in unique_val_])#i if s_i not in unique_val_
#
# # print(unique_val)
# for i in unique_val:
#     g_l1 = []
#     int_l, len_l, st_l = [], [], []
#     dic_n = {}
#     #row = df[df['label'] == i]  # np.unique(df[df['label'] == i]['grid'].values)
#     #for i1, r_i in row.iterrows():
#         # grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#         # # print(r_i['grid'],grid_2)
#         # grid_1 = grid_2.replace('\n ', ' ').replace(' ', ',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
#         # grid_ = ast.literal_eval(grid_1)
#         # g_l += [i2 for i2 in grid_ if i2 not in g_l]
#     #if '_' not in i:
#     row1 = df_3d[df_3d['label'] == i]#np.unique(df[df['label'] == i]['grid'].values)
#     #yr_i2 = np.unique(row1['year'].values)
#     #for i3,yr_i3 in enumerate(yr_i2):
#     int_l1 = row1['intensity'].values
#     len_l1 = np.unique(row1['length'].values)
#     st_l1 = np.unique(row1['start_'].values)
#     #print(len_l1,st_l1,int_l1)
#     g_dic = {'g_i': []}
#     for i3, r_i in row1.iterrows():
#         #print(r_i)
#         #row = row1[row1['year'] == yr_i3]#df[df['year'] == yr_i3]
#         #for i1, r_i in row.iterrows():
#         grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#         # print(r_i['grid'],grid_2)
#         grid_1 = grid_2.replace('\n ', ' ').replace(' ',',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
#         grid_ = ast.literal_eval(grid_1)
#         #print(grid_)
#         g_dic['g_i'] = g_dic['g_i'] + [i2 for i2 in grid_ if i2 not in g_dic['g_i']]#
#         #print(g_dic)
#         #g_dic['yr'] = yr_i3
#     g_l1 += [g_dic]
#     #print(g_l1[0]['g_i'])
#     # len_i = np.unique(r_i['length'])
#     # int_l.append(r_i['intensity'])
#     # s_i = np.unique(r_i['start_'])
#     # len_l.append(len_i), st_l.append(s_i)
#     #print(int_l)
#     end_ = st_l1[0] + len_l1[0]
#     yr_i, yr_end = int((st_l1[0] - 1) // 73 + 1979), int((end_ - 1) // 73 + 1979)
#     dic_n['label'] = i
#     dic_n['start'] = st_l1[0]
#     dic_n['yr'] = [i for i in range(yr_i, yr_end + 1)]
#     dic_n['length'] = len_l1[0]
#     dic_n['int'] = min(int_l1)
#     dic_n['area'] = len(g_l1[0]['g_i'])
#     dic_n['grid'] = g_l1
#     l_1.append(dic_n)
# print(l_1)
#     #else:
#         #s_i = i.split('_')[0]
#         # if s_i in s_l:
#         #     continue
#         #print(s_i)
# for i in unique_val_:
#     g_l1 = []
#     int_l, len_l, st_l = [], [], []
#     dic_n = {}
#     row1 = df_3d[(df_3d['label'].str.split('_').str[0] == i)]
#     print(row1)
#     #row1 = df_3d[(df_3d['label'].str.contains(s_i))]
#     #yr_i2 = np.unique(row1['year'].values)
#     #print(row1)
#     int_l1 = row1['intensity'].values
#     st_l1 = np.unique(row1['start_'].values)
#     len_l1 = np.unique(row1[row1['start_'] == min(st_l1)]['length'].values)
#     #print(s_i,row1['label'].values,len_l1, st_l1, int_l1)
#     g_dic = {'g_i': []}
#     for i3, r_i in row1.iterrows():
#         #row = row1[row1['year'] == yr_i3]#df[df['year'] == yr_i3]
#         #for i1, r_i in row.iterrows():
#         grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#         # print(r_i['grid'],grid_2)
#         grid_1 = grid_2.replace('\n ', ' ').replace(' ',',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
#         grid_ = ast.literal_eval(grid_1)
#         #print(grid_)
#         g_dic['g_i'] = g_dic['g_i'] + [i2 for i2 in grid_ if i2 not in g_dic['g_i']]#
#         #print(g_dic)
#         #g_dic['yr'] = yr_i3
#     g_l1 += [g_dic]
#     #print(g_l1[0]['g_i'])# len_l.append(np.unique(r_i['length']))
#     # int_l.append(row1['intensity'])
#     # st_l.append(np.unique(r_i['start_']))
#     end_ = min(st_l1) + max(len_l1)
#     #print(int_l)
#     yr_i, yr_end = int((st_l1[0] - 1) // 73 + 1979), int((end_ - 1) // 73 +1979)
#     dic_n['label'] = i
#     dic_n['start'] = min(st_l1)
#     dic_n['yr'] = [i for i in range(yr_i, yr_end+1)]
#     dic_n['length'] = max(len_l1)
#     dic_n['int'] = min(int_l1)
#     dic_n['area'] = len(g_l1[0]['g_i'])
#     dic_n['grid'] = g_l1
#     l_1.append(dic_n)
# #print(l_1)
#         # s_l.append(s_i)
#         # for i3,yr_i3 in enumerate(yr_i2):
#         #     #print(yr_i3)
#         #     g_dic = {'g_i': []}
#         #     row = row1[row1['year'] == yr_i3]
#         #     for i1, r_i in row.iterrows():
#         #         grid_2 = r_i['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#         #         # print(r_i['grid'],grid_2)
#         #         grid_1 = grid_2.replace('\n ', ' ').replace(' ',',')  # .replace(',,',',').replace('[,','[')#.replace('\n]]',']]')
#         #         grid_ = ast.literal_eval(grid_1)
#         #         #print(grid_)
#         #         #print(g_dic['g_i'])
#         #         g_dic['g_i'] = g_dic['g_i'] + [i2 for i2 in grid_ if i2 not in g_dic['g_i']]
#         #     g_dic['yr'] = yr_i3
#         #     g_l1 += [g_dic]
#             #print(g_l1)
#     # for i3,g_i in enumerate(g_l1):
#     #     if g_i:
#     #         for i4 ,g_i1 in enumerate(g_i['g_i']):
#     #             g_dic1 = {}
#     #             if g_i1 is Ellipsis:
#     #                 continue
#     #             lon_i,lat_i = lon[g_i1[1]],lat[g_i1[0]]
#     #             ind_ = int(g_i['yr'] - 1979)
#     #             n[g_i1[1],g_i1[0],ind_] += 1
#     #             n1 = n[g_i1[1],g_i1[0],ind_]
#     #             g_dic1['lon'] = lon_i
#     #             g_dic1['lat'] = lat_i
#     #             g_dic1['yr'],g_dic1['freq'] = g_i['yr'], n1
#     #             l_1.append(g_dic1)
# # df1 = pd.DataFrame(n,[('lon',ds['lon'].values),('lat',ds['lat'].values)])
# # print(np.repeat(lon, len(lat)),np.tile(lat, len(lon)))
# #df2 = pd.DataFrame({'lon': np.repeat(lon, len(lat)),'lat': np.tile(lat, len(lon)),'yr':np.arange(1979,2024),'freq': n.flatten()})  # n 为对应的值
# df2 = pd.json_normalize(l_1)
# print(df2)
#df2.to_csv(r'D:\FD\fd_event_3d29.csv')

# df_t = pd.read_csv(r'D:\FD\sd_event_3d24.csv',header=0,index_col=None)
# df_t1 = df2.sort_values(by=['length','int','area'],ascending=[False,True,False])
# df_t1.to_csv(r'D:\FD\sd_typicalevent_3d29.csv')
# print(df_t1.iloc[:50])
# df_t = pd.read_csv(r'D:\FD\file_re\for_typical_event\fd24_event_1d.csv',index_col=0,header=0)
# def typical(group):
#     return group.sort_values(by=['length','intensity','onset_v'], ascending=[False,True]).head(5)
# tp_df = df_t.groupby(['lat','lon']).apply(typical).reset_index(drop=True)
# tp_df.to_csv(r'D:\FD\file_re\for_typical_event\fd_typicalevent_1d25.csv')
# print(tp_df)

# df_fd = pd.read_csv(r'D:\FD\fd_event_3d29.csv',index_col=0,header=0)
# df1 = pd.read_csv(r'D:\FD\fd23_3d1.csv',index_col=0,header=0)
# #df_fd = df_fd[df_fd['area'] >= 48]
# df_t = pd.DataFrame(columns=df_fd.columns)#df_fd.sort_values(by=['int'],ascending=[True]);  columns=df_fd.columns
# for i ,r_i in df_fd.iterrows():
#     val_ = r_i['label']
#     #print(val_)
#     target_r = df1[df1['label'].astype(str).str.split('_').str[0] == str(val_)]
#     #print(target_r['start_'], target_r['length'])
#     st_, len_ = min(target_r['start_'].values), max(target_r['length'].values)
#     #print(st_,len_)
#     target_r1 = target_r[(target_r['start_'] == st_) & (target_r['length'] == len_)]
#    #print(target_r1)
#     int_l = target_r1['intensity'].values
#     #print(int_l)
#     g_l = []
#     for i1, r_i1 in target_r1.iterrows():
#         grid_1 = r_i1['grid'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#         grid_2 = grid_1.replace('\n ', ' ').replace(' ',',')
#         grid_ = ast.literal_eval(grid_2)
#         g_l.append(len(grid_))
#     if target_r1.empty:
#         continue
#     if np.argmin(int_l) == np.argmax(g_l):
#         #print(df_fd.iloc[i])
#         df_t = pd.concat([df_t,r_i.to_frame().T])#, ignore_index=True
# print(df_t)

# fd_df = pd.read_csv(r'D:\FD\fd11_3d1.csv',index_col=0,header=0)
# sd_df = pd.read_csv(r'D:\FD\sd11_3d1.csv',index_col=0,header=0)
# fd_l, sd_l = fd_df['label'].values, sd_df['label'].values
# fd_tl, sd_tl = [], []
# # for i in fd_l:
# #     row_i = fd_df[fd_df['label'] == i]
# #     i_l, a_l = row_i['intensity'].values, row_i['total_grid'].values
# #     if np.argmin(i_l) == np.argmax(a_l):
# #         if len(set(a_l)) != 1:
# #             fd_tl.append(i)
# # fd_tdf = pd.DataFrame(fd_df[fd_df['label'].isin(fd_tl)])#.to_frame().T
# # fd_tdf.to_csv(r'D:\FD\fd_t11.csv')
# for i in sd_l:
#     row_i = sd_df[sd_df['label'] == i]
#     i_l, a_l = row_i['intensity'].values, row_i['total_grid'].values
#     if np.argmin(i_l) == np.argmax(a_l):
#         if len(set(a_l)) != 1:
#             sd_tl.append(i)
# fd_tdf = pd.DataFrame(sd_df[sd_df['label'].isin(sd_tl)])#.to_frame().T
# fd_tdf.to_csv(r'D:\FD\sd_t11.csv')

df = pd.read_csv(r'D:\FD\sd21-3d.csv',header=0,index_col=0)
ds = xr.open_dataset(r'D:\FD\data_\1979_per_alltime.nc')
#dic_t = {'lon':None,'lat':None,'freq':n}

#event_average
unique_val1 = np.unique(df['label'].values)
l_,l_l = [], []
df2 = pd.DataFrame()
for ind_, i in enumerate(unique_val1):
    row = df[df['label'] == i]
    if len(set(row['grid1'].values)) > 1:
        l_.append(i)
for ind_, i in enumerate(l_):
    row = df[df['label'] == i]
    i_l, a_l = row['intensity'].values, row['total_grid'].values
    if np.argmax(i_l) == np.argmax(a_l):
        l_l.append(i)
for ind_, i in enumerate(l_l):
    row = df[df['label'] == i]
    df2 = pd.concat([df2,row])
df2.to_csv(r'D:\FD\sd_3d_typical21.csv')