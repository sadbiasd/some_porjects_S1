
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.feature as cf
import cartopy.crs as ccrs
import matplotlib as mpl
from shapely import Point
mpl.use('TkAgg')

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['font.serif'] = ['Times New Roman']
#plt.rcParams['font.sans-serif'] = ['SimHei']
#plt.rcParams['axes.unicode_minus'] = False

# df_pre = pd.read_table('D:\\pythonProject5\\SURF_CLI_CHN_MUL_DAY-PRE-13011-202012.TXT',sep='\s+',header=0,names = ['区站号','纬度','经度','col1','col2','col3','col4','col5','col6','col7','col8','col9','col10'] )
# df_sta = pd.read_excel(r'D:\pythonProject5\Ytzup_sta.xlsx',header = 0,index_col = None)
# df_sta2 = pd.read_csv('D:\\pythonProject5\\newsta.txt',sep='\s+',header=0,names = ['区站号','纬度','经度','col1'])
# #print(df_sta2)
# shp_ = gpd.read_file(r'D:\pythonProject5\新安江\Export_Output_Clip.shp')
# sx_shp = gpd.read_file(r'D:\pythonProject5\歙县\basin_shp1\basin_shp\merged_shapefile_4326.shp')
# sta_val = df_sta['station_number'].values
# df_1 = pd.DataFrame()
# for st_i in sta_val:
#     #print(st_i)
#     dic_i = {}
#     row_i = df_pre[df_pre['区站号'] == st_i]
#     #print(row_i)
#     if not row_i.empty:
#         lat, lon = np.unique(row_i['纬度'].values), np.unique(row_i['经度'].values)
#         #st_name = df_sta[df_sta['station_number'] == st_i]['站名'].values
#         dic_i['sta'] = st_i
#         #dic_i['站名'] = st_name
#         dic_i['lat'], dic_i['lon'] = lat[0], lon[0]
#         #print(dic_i)
#         dfi = pd.DataFrame(dic_i,index=[0])
#         df_1 = pd.concat([df_1,dfi])
# print(df_1)
# df_1['lat_int'], df_1['lon_int'] = (df_1['lat'] * 0.01).astype(int), (df_1['lon'] * 0.01).astype(int)
# df_1['lat_T'], df_1['lon_T'] = df_1['lat_int'] + (df_1['lat']*0.01 - df_1['lat_int']) / 0.6, df_1['lon_int'] + (df_1['lon']*0.01 - df_1['lon_int']) / 0.6
# df2 = df_1[(df_1['lat_T'] >= 20) & (df_1['lat_T'] <= 40) & (df_1['lon_T'] >= 85) & (df_1['lon_T'] <= 115) ]
# #df2.to_csv(r'D:\pythonProject5\新安江\df1.csv')
# print(df2)
# #将站点数据转换为 GeoDataFrame
# geometry = gpd.points_from_xy(df_sta2['经度'], df_sta2['纬度'])
# gdf_sta = gpd.GeoDataFrame(df_sta2,geometry = geometry)
# gdf_sta = gdf_sta.set_crs(shp_.crs,allow_override=True)
# # 只选择位于流域范围内的站点，使用空间相交
# shp_sta = gpd.sjoin(gdf_sta,shp_,predicate='within')
# #print(shp_sta)
# fig, ax = plt.subplots(figsize = (8,6))
# shp_sta.plot(ax = ax,color='blue', marker='o', markersize=50)
# shp_.plot(ax=ax,edgecolor='black', facecolor='none',zorder=0)
# sx_shp.plot(ax=ax,edgecolor='gold', facecolor='none',zorder=1)
# ax.set_xticks([117.5,118,118.5,119])
# ax.set_xticklabels(['117.5°E','118°E', '118.5°E','119°E'], fontname='Times New Roman', fontsize=10)
# ax.set_yticks([29.5,29.8,30.2])
# ax.set_yticklabels(['29.5°N', '29.8°N', '30.2°N'],fontname='Times New Roman',fontsize=10)
# st_name =['绩溪','黟县','歙县','屯溪','休宁']
# # 标注站号和站名
# for ind1, (x, y, label1) in enumerate(zip(shp_sta.geometry.x, shp_sta.geometry.y, shp_sta['区站号'])):
#     print(label1)
#     if label1 == 58523:
#         plt.text(x, y, f'{label1}', fontsize=8, ha='left')
#         plt.text(x, y, f'{st_name[ind1]}', fontsize=8, ha='left')
#     else:
#         plt.text(x, y, f'{label1}', fontsize=8, ha='right')
#         plt.text(x, y, f'{st_name[ind1]}', fontsize=8, ha='left')
# # shp_feature = cf.ShapelyFeature(sx_shp.geometry, ccrs.PlateCarree(), edgecolor='black', facecolor='none',zorder=0)
# # ax.add_feature(shp_feature)
# #plt.savefig(r'D:\pythonProject5\新安江\XAJ_sta1.png',dpi=500)
# plt.show()

# df_sta = pd.read_excel(r'D:\pythonProject5\SURF_CLI_CHN_MUL_DAY_STATION.xls',header = 0,index_col = None)
# df1 = df_sta[df_sta['省份']=='云南']
# print(df1)
# df1.to_csv(r'D:\pythonProject5\Yunnan_drought\yunnan_sta.csv')

df_pre = pd.read_table('D:\\yilw\\pythonProject5\\SURF_CLI_CHN_MUL_DAY-PRE-13011-202012.TXT',sep='\s+',header=0,names = ['sta','lat','lon','col1','col2','col3','col4','col5','col6','col7','col8','col9','col10'] )
shp_ = gpd.read_file(r'D:\\yilw\\pythonProject5\\drought_flood\\sc_shp\\Export_Output.shp')#r'D:\pythonProject5\Yunnan_drought\YN_central\YN_central.shp'   D:\pythonProject5\歙县\basin_shp1\basin_shp\merged_shapefile_4326.shp
df_pre['lat_int'], df_pre['lon_int'] = (df_pre['lat'] * 0.01).astype(int), (df_pre['lon'] * 0.01).astype(int)
df_pre['lat_T'], df_pre['lon_T'] = df_pre['lat_int'] + (df_pre['lat']*0.01 - df_pre['lat_int']) / 0.6, df_pre['lon_int'] + (df_pre['lon']*0.01 - df_pre['lon_int']) / 0.6
#print(df_pre)
geo = [Point(x,y) for x,y in zip(df_pre['lon_T'],df_pre['lat_T'])]
geo_df = gpd.GeoDataFrame(df_pre,geometry=geo)
geo_df.crs = shp_.crs
filter_sta = np.unique(geo_df[geo_df.geometry.within(shp_.unary_union)]['sta'].values)
print(filter_sta)
filter_sta_df = pd.DataFrame(filter_sta)
filter_sta_df.to_csv(r'D:\yilw\pythonProject5\drought_flood\sc_shp\sc_sta.csv')

# sta_l = ['56669.csv', '56684.csv', '56688.csv', '56697.csv', '56761.csv', '56763.csv', '56764.csv', '56766.csv', '56767.csv', '56768.csv', '56772.csv', '56774.csv',
#  '56775.csv', '56777.csv', '56778.csv', '56781.csv', '56782.csv', '56783.csv', '56785.csv', '56786.csv', '56788.csv', '56790.csv', '56862.csv', '56863.csv',
#  '56869.csv', '56870.csv', '56871.csv', '56872.csv', '56873.csv', '56875.csv', '56876.csv', '56878.csv', '56879.csv', '56880.csv', '56881.csv', '56882.csv',
#  '56883.csv', '56885.csv', '56886.csv', '56891.csv', '56898.csv', '56966.csv', '56970.csv', '56973.csv', '56975.csv', '56976.csv', '56978.csv', '56982.csv',
#  '56984.csv', '56985.csv', '56986.csv', '56987.csv']
# print(len(sta_l))



# sta_1945 = np.loadtxt(r'D:\pythonProject5\歙县\station_data\STATION1945.txt')
# sta_1945 = pd.DataFrame(sta_1945)
# sta_1945.columns = ['station', 'lat', 'lon', 'altitude', 'x']
# shp1 = gpd.read_file(r'D:\pythonProject5\新安江\Export_Output_Clip.shp')
# shp2 = gpd.read_file(r'D:\pythonProject5\歙县\basin_shp1\basin_shp\merged_shapefile_4326.shp')
# fig, ax = plt.subplots(figsize = (8,6))
# shp2.plot(ax = ax,edgecolor='blue',facecolor='none')
# shp1.plot(ax=ax,edgecolor='black', facecolor='none',zorder=0)
# geometry = gpd.points_from_xy(sta_1945['lon'], sta_1945['lat'])
# gdf_sta = gpd.GeoDataFrame(sta_1945,geometry = geometry)
# gdf_sta = gdf_sta.set_crs(shp2.crs,allow_override=True)
# # 只选择位于流域范围内的站点，使用空间相交
# shp_sta = gpd.sjoin(gdf_sta,shp1,predicate='within')
# shp_sta.plot(ax = ax,color='blue', marker='o', markersize=50)
# plt.show()