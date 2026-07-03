# -*- coding:utf-8 -*-
import pandas as pd
import numpy as np
import geopandas as gpd
import ast
from shapely.geometry import Point
from shapely.prepared import prep
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')



# def distinguish_event_con(l, df, shp, con1=0, con2=0):
#     L1, L2 = [], []
#     for li in l:
#         rowi = df[df['label'] == li]
#         inten_, mn_, yr_ = rowi['intensity'].values, rowi['月'].values, rowi['年'].values
#         start_end_posi_ = np.argmax(inten_)
#
#         if con1 == 0:
#
#             mn_val = [mn_[t1] for t1 in range(0, start_end_posi_+1)]
#             if any(4 <= mni <= 9 for mni in mn_val):# and len(set([yr_[t1] for t1 in range(0, start_end_posi_+1)])) == 1:
#                 L1.append(li)
#
#         if con2 == 0:
#             lon_, lat_ = np.arange(85,115.1,0.25), np.arange(20,40.1,0.25)
#             cnt2 = 0
#             for t in range(0, start_end_posi_+1):
#                 grid_ = rowi['grid1'].values[t]
#                 grid_2 = grid_.replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
#                 grid_1 = grid_2.replace(', ', ',')
#                 grid_ = ast.literal_eval(grid_1)
#
#                 pi_ = [Point(lon_[gi[1]], lat_[gi[0]]) for gi in grid_]
#                 pi_gdf = gpd.GeoDataFrame(geometry=pi_, crs='EPSG:4326')
#
#                 #insection_area_, pi_area_ = shp['geometry'].intersection(pi_gdf).area, pi_gdf.area
#                 insection_point_ = pi_gdf.geometry.apply(lambda pointi: shp['geometry'].iloc[0].contains(pointi))
#                 contain_ratio_ = insection_point_.mean()
#                 if contain_ratio_ >= 0.5:
#                     cnt2 += 1
#             if cnt2 == start_end_posi_:
#                 L2.append(li)
#
#     print(len(L1), len(L2))
#     if con2 == 0 and con1 == 0:
#         return [li for li in L2 if li in L1]


#新加fsd的爆发点判断—0311
def check_onset_point(sm_ds, rowi, dought_type=1):
    if dought_type == 1:#即fd
        ind1 = np.argmax(rowi['intensity'].values)

        grid1 = rowi['grid1'].values[0]
        grid_2 = grid1.replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
        grid_1 = grid_2.replace(', ', ',')
        grid_3 = ast.literal_eval(grid_1)
        si, ei, leni = rowi['start_'].values[0], rowi['start_'].values[0] + rowi['length'].values[0], rowi['length'].values[0]
        onset_lenth_l = []
        for gi in grid_3:
            sm_gi = sm_ds[gi[0], gi[1], si: ei]
            for t in range(1, len(sm_gi)):
                #print(t, sm_gi[t])
                if (20 < sm_gi[t] <= 40) or (sm_gi[t] <= 20 and sm_gi[t] < sm_gi[t-1] and (40 - sm_gi[t])/ (t+1) >= 5):
                    if t != len(sm_gi)-1:
                        continue
                    else:
                        onset_lenth_l.append(t)
                elif (sm_gi[t] <= 20 and sm_gi[t] >= sm_gi[t-1]) or (sm_gi[t] <= 20 and (40 - sm_gi[t])/ (t+1) < 5):
                    onset_lenth_l.append(t-1)
                    break
        ind2 = min(onset_lenth_l)
        return min([ind2, ind1])
    if dought_type == 0:#即sd
        ind1 = np.argmax(rowi['intensity'].values)

        grid1 = rowi['grid1'].values[0]
        grid_2 = grid1.replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
        grid_1 = grid_2.replace(', ', ',')
        grid_3 = ast.literal_eval(grid_1)
        si, ei, leni = rowi['start_'].values[0], rowi['start_'].values[0] + rowi['length'].values[0] - 1, rowi['length'].values[0]
        onset_lenth_l = []
        for gi in grid_3:
            sm_gi = sm_ds[gi[0], gi[1], si: ei]
            for t in range(1, len(sm_gi)):
                if (20 < sm_gi[t] <= 40) or (sm_gi[t] <= 20 and sm_gi[t] < sm_gi[t-1]):
                    if t != len(sm_gi) - 1:
                        continue
                    else:
                        onset_lenth_l.append(t)
                elif (sm_gi[t] <= 20 and sm_gi[t] >= sm_gi[t-1]):
                    onset_lenth_l.append(t-1)
                    break
        ind2 = max(onset_lenth_l)
        return max([ind2, ind1])

def distinguish_event_con1(l, df, shp, ratio_param_):
    L1, L2 = [], []
    prep_shp = prep(shp['geometry'].iloc[0])
    minx, miny, maxx, maxy = shp.bounds['minx'].values[0], shp.bounds['miny'].values[0], shp.bounds['maxx'].values[0], shp.bounds['maxy'].values[0]

    for li in l:
        rowi = df[df['label'] == li]
        inten_, mn_, yr_ = rowi['intensity'].values, rowi['月'].values, rowi['年'].values
        start_end_posi_ = np.argmax(inten_)

        mn_val = [mn_[t1] for t1 in range(0, start_end_posi_+1)]
        yr_val = [yr_[t1] for t1 in range(0, start_end_posi_ + 1)]
        if all(4 <= mni <= 9 for mni in mn_val) and len(set(yr_val)) == 1:# and len(set([yr_[t1] for t1 in range(0, start_end_posi_+1)])) == 1:
            L1.append(li)

    for li in L1:
        rowi = df[df['label'] == li]
        inten_, mn_, yr_ = rowi['intensity'].values, rowi['月'].values, rowi['年'].values
        start_end_posi_ = np.argmax(inten_)

        lon_, lat_ = np.arange(85,115.1,0.25), np.arange(20,40.1,0.25)
        cnt2 = 0
        for t in range(0, start_end_posi_+1):
            grid_ = rowi['grid1'].values[t]
            grid_2 = grid_.replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
            grid_1 = grid_2.replace(', ', ',')
            grid_3 = ast.literal_eval(grid_1)
            # pi_ = [Point(lon_[gi[1]], lat_[gi[0]]) for gi in grid_]
            # pi_gdf = gpd.GeoDataFrame(geometry=pi_, crs='EPSG:4326')
            #
            # #insection_area_, pi_area_ = shp['geometry'].intersection(pi_gdf).area, pi_gdf.area
            # insection_point_ = pi_gdf.geometry.apply(lambda pointi: shp['geometry'].iloc[0].contains(pointi))
            # contain_ratio_ = insection_point_.mean()
            lons, lats = np.array([lon_[gi[1]] for gi in grid_3]), np.array([lat_[gi[0]] for gi in grid_3])

            bound_mask_ = (lons >= minx) & (lons <= maxx) & (lats >= miny) & (lats <= maxy)
            po_in, total_pi_ = 0, len(lons)

            for i in range(total_pi_):
                if bound_mask_[i]:
                    pointi_ = Point(lons[i], lats[i])
                    if prep_shp.contains(pointi_):
                        po_in += 1
            if po_in / total_pi_ >= ratio_param_:
                cnt2 += 1

        #print(cnt2, start_end_posi_)
        if cnt2 == start_end_posi_ + 1:
            L2.append(li)

    print(len(L1), len(L2))

    return L2

#筛选在超过一半时长质心在shp内的事件
def sel_event(df1, df2, ytz_):
    l1, l2 = [], []
    lals = np.unique(df1['label'].values)
    for i in lals:
        ri = df1[df1['label'] == i]
        if len(set(ri['grid1'])) > 1:
            l1.append(i)
    # print(l1)
    for i1 in l1:
        p_l = 0
        row = df1[df1['label'] == i1]
        lengthi = row['length'].values[0]
        for i2, r_i in row.iterrows():
            cxi, cyi = r_i['centroid_x'], r_i['centroid_y']
            # grid_2 = r_i['grid1'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
            # grid_1 = grid_2.replace(', ', ',')  # replace('\n ', ' ')
            # grid_ = ast.literal_eval(grid_1)
            # for g_i in grid_:
            #     lon1, lat1 = lons[g_i[1]], lats[g_i[0]]
            pi = Point(cxi, cyi)
            pi_gdf = gpd.GeoDataFrame(geometry=[Point(cxi, cyi)], crs="EPSG:4326")
            pi_crs = pi_gdf.to_crs(ytz_.crs)
            if df2['geometry'].contains(pi_crs).any():
                p_l += 1
        if p_l / lengthi >= 0.5:
            l2.append(i1)
            #print(i1)
    return  l2



def cal_var_evolution(l,df1, L_, lats=np.arange(20,40.1,0.25), lons=np.arange(85,115.1,0.25)):
    npi = np.zeros((len(l),10,len(L_)))
    for ind_l, li in enumerate(L_):
        print(li)
        key_ = list(li.data_vars.keys())[0]
        for ind1, lai in enumerate(l):
            row_i = df1[df1['label'] == lai]
            si, ei, leni = row_i['start_'].values[0], row_i['start_'].values[0] + row_i['length'].values[0] - 1, row_i['length'].values[0]
            before_time = []
            for i in range(3,0,-1):
                si1 = si - i
                if si1 >= 0:
                    before_time.append(si1)
            after_time = []
            for i in range(1,4):
                ei1 = ei + i
                if ei1 < 3285:
                    after_time.append(ei1)
            max_val = max(row_i['intensity'].values)# indi = np.argmax(row_i['intensity'].values),
            indl = [i for i, val in enumerate(row_i['intensity'].values ) if val == max_val]
            if all(indl[i+1] - indl[i] for i in range(len(indl) - 1)):
                indi = indl[-1]
            else:
                indi = indl[0]
            #onset_len, recover_len = sm_.time[si : (si + indi) + 1 ].values, sm_.time[ei - leni + indi + 2 : ei + 1].values
            o_l, r_l, o_l1, r_l1 = [],[],[],[]
            for ind_, r_i in row_i.iterrows():
                grid_2 = r_i['grid1'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
                grid_1 = grid_2.replace(', ', ',')
                grid_ = ast.literal_eval(grid_1)
                if indi < leni - 1:
                    if ind_ <= indi:
                        for gi in grid_:
                            for gi2 in gi:
                                if isinstance(gi2, list):
                                    o_l1.append(gi2)
                                else:
                                    o_l1.append(gi)
                        for g_li in o_l1:
                            if g_li not in o_l:
                                o_l.append(g_li)
                    elif indi < ind_ <= leni:
                        for gi in grid_:
                            for gi2 in gi:
                                if isinstance(gi2, list):
                                    r_l1.append(gi2)
                                else:
                                    r_l1.append(gi)
                        for g_li in r_l1:
                            if g_li not in r_l:
                                r_l.append(g_li)
                elif indi == leni - 1:
                    if ind_ <= indi:
                        for gi in grid_:
                            for gi2 in gi:
                                if isinstance(gi2, list):
                                    o_l1.append(gi2)
                                else:
                                    o_l1.append(gi)
                        for g_li in o_l1:
                            if g_li not in o_l:
                                o_l.append(g_li)
                        r_l = o_l
            for ti in range(10):
                grid_sm, grid_sm1 = [], []
                value_l = []
                if ti < 3:
                    if len(before_time) == 3:
                        for ind4, posi in enumerate(o_l):
                            da1 = li[key_].sel(lat = lats[posi[0]], lon = lons[posi[1]],time = before_time[ti])
                            value_l.append(da1.values)
                        npi[ind1,ti,ind_l] = np.nanmean(value_l)
                    elif len(before_time) == 2:
                        if ti == 0:
                            continue
                        else:
                            for ind4, posi in enumerate(o_l):
                                da1 = li[key_].sel(lat=lats[posi[0]], lon=lons[posi[1]], time=before_time[ti-1])
                                value_l.append(da1.values)
                            npi[ind1, ti, ind_l] = np.nanmean(value_l)
                    elif len(before_time) == 1:
                        if ti == 0 and ti == 1:
                            continue
                        else:
                            for ind4, posi in enumerate(o_l):
                                da1 = li[key_].sel(lat=lats[posi[0]], lon=lons[posi[1]], time=before_time[ti-2])
                                value_l.append(da1.values)
                            npi[ind1, ti, ind_l] = np.nanmean(value_l)
                    elif len(before_time) == 0:
                        continue
                elif 3 <= ti <= 5:
                    leni1 = leni + 3-1
                    if ti < leni1:
                        gridi4 = row_i['grid1'].values[ti-3].replace('  ', ',')
                        gridi5 = ast.literal_eval(gridi4)
                        for gi in gridi5:
                            for gi2 in gi:
                                if isinstance(gi2, list):
                                    grid_sm.append(gi2)
                                else:
                                    grid_sm.append(gi)
                        for g_li in grid_sm:
                            if g_li not in grid_sm1:
                                grid_sm1.append(g_li)
                        for ind4, posi in enumerate(grid_sm1):
                            da1 = li[key_].sel(lat=lats[posi[0]], lon=lons[posi[1]], time= si+ti -3)
                            value_l.append(da1.values)
                        #print(li, si+ti -3, lai, grid_sm1, value_l)
                        npi[ind1,ti,ind_l] = np.nanmean(value_l)
                    else:
                        continue
                elif ti == 6:
                    gridi4 = row_i['grid1'].values[-1].replace('  ', ',')
                    gridi5 = ast.literal_eval(gridi4)
                    for gi in gridi5:
                        for gi2 in gi:
                            if isinstance(gi2, list):
                                grid_sm.append(gi2)
                            else:
                                grid_sm.append(gi)
                    for g_li in grid_sm:
                        if g_li not in grid_sm1:
                            grid_sm1.append(g_li)
                    for ind4, posi in enumerate(grid_sm1):
                        da1 = li[key_].sel(lat=lats[posi[0]], lon=lons[posi[1]], time=ei)
                        value_l.append(da1.values)
                    npi[ind1, ti,ind_l] = np.nanmean(value_l)
                elif ti > 6:
                    if len(after_time) == 3:
                        for ind4, posi in enumerate(r_l):
                            da1 = li[key_].sel(lat=lats[posi[0]], lon=lons[posi[1]], time=after_time[ti-7])
                            value_l.append(da1.values)
                        npi[ind1, ti,ind_l] = np.nanmean(value_l)
                    elif len(after_time) == 2:
                        if ti < 9:
                            for ind4, posi in enumerate(r_l):
                                da1 = li[key_].sel(lat=lats[posi[0]], lon=lons[posi[1]], time=after_time[ti-7])
                                value_l.append(da1.values)
                            npi[ind1, ti, ind_l] = np.nanmean(value_l)
                        else:
                            continue
                    elif len(after_time) == 1:
                        if ti < 8:
                            for ind4, posi in enumerate(r_l):
                                da1 = li[key_].sel(lat=lats[posi[0]], lon=lons[posi[1]], time=after_time[ti-7])
                                value_l.append(da1.values)
                            npi[ind1, ti, ind_l] = np.nanmean(value_l)
                        else:
                            continue
                    elif len(after_time) == 0:
                        continue
    return npi

def deter_has_recoverstage(l2, df1,param1, **kwargs):
    l3 = []
    sm_, drought_type = kwargs['sm_ds'], kwargs['dought_type']
    for ind11, lai in enumerate(l2):
        rowi = df1[df1['label'] == lai]
        inten_, length_, start_ = rowi['intensity'].values, rowi['length'].values[0], rowi['start_'].values[0]
        #start_end_posi_ = np.argmax(inten_)
        start_end_posi_ = check_onset_point(sm_, rowi, drought_type)
        if length_ - param1 > start_end_posi_:
            if all(4 <= rowi['月'].values) and all( rowi['月'].values <= 9) and len(set(rowi['年'].values[(start_end_posi_+1) :])) == 1:#4 <= rowi['月'].values[-1] <= 9 and len(set(rowi['年'].values[(start_end_posi_+1) :])) == 1:
                l3.append(lai)
    return l3

def deter_onset_length_over_one(l,df):
    l3 = []
    for ind11, lai in enumerate(l):
        rowi = df[df['label'] == lai]
        inten_, length_, start_ = rowi['intensity'].values, rowi['length'].values[0], rowi['start_'].values[0]
        start_end_posi_ = np.argmax(inten_)
        if  start_end_posi_ >= 1:
            l3.append(lai)
    return l3

#各要素与土壤湿度关系（横轴为土壤湿度，纵轴为各变量）
def time_con1(ind1, time_threshold):
    return ind1 <= time_threshold
def time_con1_1(ind1, time_threshold): #爆发阶段每候
    return ind1 == time_threshold
def time_con2(ind1, time_threshold):
    return ind1 > time_threshold
def time_con3(ind1, time_threshold):
    return ind1 <= 2 #== 0#

def event_var(df1, l2, var_L, flag=0, flag1=0, flag2=0,time_func=None, **kwargs):
    sm_, drought_type = kwargs['sm_ds'], kwargs['dought_type']

    sm_l1, pre_l1, tem_l1, w10_l1, pev_l1, e_l1, ssr_l1, q_l1, wp_l1 = [], [], [], [], [], [], [], [], []
    sm_l11, pre_l11, tem_l11, w10_l11, pev_l11, e_l11, ssr_l11, q_l11, wp_l11 = [], [], [], [], [], [], [], [], []
    sm_l4, pre_l4, tem_l4, w10_l4, pev_l4, e_l4, ssr_l4, q_l4, wp_l4 = [], [], [], [], [], [], [], [], []
    sm_l5, pre_l5, tem_l5, w10_l5, pev_l5, e_l5, ssr_l5, q_l5, wp_l5 = [], [], [], [], [], [], [], [], []
    for ind11, lai in enumerate(l2):
        #if ind11 == 5:
            rowi = df1[df1['label'] == lai]
            inten_ = rowi['intensity'].values
            if flag2 == 0:
                start_end_posi_ = check_onset_point(sm_, rowi, drought_type)#start_end_posi_ = np.argmax(inten_)
            elif flag2 == 1:
                start_end_posi_ = kwargs['point_ind']
            sm_l41, pre_l41, tem_l41, w10_l41, pev_l41, e_l41, ssr_l41, q_l41, wp_l41 = [], [], [], [], [], [], [], [], []
            sm_l3, pre_l3, tem_l3, w10_l3, pev_l3, e_l3, ssr_l3, q_l3, wp_l3 = [], [], [], [], [], [], [], [], []
            grid_32 = rowi['grid1'].values[0].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
            grid_31 = grid_32.replace(', ', ',')
            grid_3 = ast.literal_eval(grid_31)
            for ind1, r_i in rowi.iterrows():
                if time_func == time_con1 or time_func == time_con1_1 or time_func == time_con3 or (time_func == time_con2 and all(4 <= rowi['月'].values) and all( rowi['月'].values <= 9)):  #and len(set(rowi['年'].values[(start_end_posi_+1) :])) == 1
                    if time_func(ind1, start_end_posi_):
                    # if 4 <= r_i['月'].values <= 9:#限制恢复阶段也在4-9月
                    #if (ind1 == 0) or (ind1 != 0 and rowi['intensity'].values[ind1] > rowi['intensity'].values[ind1-1]):#(ind1 == 0) or (ind1 != 0 and rowi['intensity'].values[ind1] > rowi['intensity'].values[ind1-1]):#爆发阶段
                        g_l, g_l1 = [], []
                        sm_l2, pre_l2, tem_l2, w10_l2, pev_l2, e_l2, ssr_l2, q_l2, wp_l2 = [], [], [], [], [], [], [], [], []
                        star_ = r_i['start_']
                        grid_2 = r_i['grid1'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
                        grid_1 = grid_2.replace(', ', ',')
                        grid_ = ast.literal_eval(grid_1)
                        if flag1 == 0:
                            for gi in grid_:
                                for gi2 in gi:
                                    if isinstance(gi2, list):
                                        g_l.append(gi2)
                                    else:
                                        g_l.append(gi)
                            for g_li in g_l:
                                if g_li not in g_l1:
                                    g_l1.append(g_li)
                            for gi in g_l1:
                                #lon_, lat_ = lons[gi[1]], lats[gi[0]]
                                # pi = Point(lon_, lat_)
                                # pi_gdf = gpd.GeoDataFrame(geometry=[Point(lon_, lat_)], crs="EPSG:4326")
                                #pi_crs = pi_gdf.to_crs(ytz_.crs)
                                #if df2['geometry'].contains(pi_crs).any():
                                ti1 = star_ + ind1
                                ti = star_ + ind1#star_ - 1是看爆发前一侯
                                smi, prei, temi, w10i, pevi, ei, ssri, qi, wpi = var_L[0][gi[0], gi[1], ti1], var_L[1][gi[0], gi[1], ti], var_L[2][gi[0], gi[1], ti], var_L[3][gi[0], gi[1], ti], var_L[4][gi[0], gi[1], ti], var_L[5][gi[0], gi[1], ti], var_L[6][gi[0], gi[1], ti], var_L[7][gi[0], gi[1], ti], var_L[8][gi[0], gi[1], ti]
                                sm_l11.append(smi), pre_l11.append(prei), tem_l11.append(temi), w10_l11.append(w10i), pev_l11.append(pevi), e_l11.append(ei), ssr_l11.append(ssri), q_l11.append(qi), wp_l11.append(wpi)
                                sm_l2.append(smi), pre_l2.append(prei), tem_l2.append(temi), w10_l2.append(w10i), pev_l2.append(pevi), e_l2.append(ei), ssr_l2.append(ssri), q_l2.append(qi), wp_l2.append(wpi)
                                sm_l41.append(smi), pre_l41.append(prei), tem_l41.append(temi), w10_l41.append(w10i), pev_l41.append(pevi), e_l41.append(ei), ssr_l41.append(ssri), q_l41.append(qi), wp_l41.append(wpi)
                        elif flag1 == 1:
                            for gi in grid_3:
                                for gi2 in gi:
                                    if isinstance(gi2, list):
                                        g_l.append(gi2)
                                    else:
                                        g_l.append(gi)
                            for g_li in g_l:
                                if g_li not in g_l1:
                                    g_l1.append(g_li)
                            for gi in g_l1:
                                ti1, ti = star_ + ind1 - 3, star_ + ind1 - 3
                                #if ti < star_:
                                smi, prei, temi, w10i, pevi, ei, ssri, qi, wpi = var_L[0][gi[0], gi[1], ti1], var_L[1][gi[0], gi[1], ti], var_L[2][gi[0], gi[1], ti], var_L[3][gi[0], gi[1], ti], var_L[4][gi[0], gi[1], ti], var_L[5][gi[0], gi[1], ti], var_L[6][gi[0], gi[1], ti], var_L[7][gi[0], gi[1], ti], var_L[8][gi[0], gi[1], ti]
                                sm_l11.append(smi), pre_l11.append(prei), tem_l11.append(temi), w10_l11.append(w10i), pev_l11.append(pevi), e_l11.append(ei), ssr_l11.append(ssri), q_l11.append(qi), wp_l11.append(wpi)
                                sm_l2.append(smi), pre_l2.append(prei), tem_l2.append(temi), w10_l2.append(w10i), pev_l2.append(pevi), e_l2.append(ei), ssr_l2.append(ssri), q_l2.append(qi), wp_l2.append(wpi)
                                sm_l41.append(smi), pre_l41.append(prei), tem_l41.append(temi), w10_l41.append(w10i), pev_l41.append(pevi), e_l41.append(ei), ssr_l41.append(ssri), q_l41.append(qi), wp_l41.append(wpi)

                        if bool(sm_l2):
                            smi2, prei2, temi2, w10i2, pevi2, ei2, ssri2, qi2, wpi2 = np.nanmean(sm_l2), np.nanmean(pre_l2), np.nanmean(tem_l2), np.nanmean(w10_l2), np.nanmean(pev_l2), np.nanmean(e_l2), np.nanmean(ssr_l2), np.nanmean(q_l2), np.nanmean(wp_l2)
                            sm_l1.append(smi2), pre_l1.append(prei2), tem_l1.append(temi2), w10_l1.append(w10i2), pev_l1.append(pevi2), e_l1.append(ei2), ssr_l1.append(ssri2), q_l1.append(qi2), wp_l1.append(wpi2)
                            sm_l3.append(smi2), pre_l3.append(prei2), tem_l3.append(temi2), w10_l3.append(w10i2), pev_l3.append(pevi2), e_l3.append(ei2), ssr_l3.append(ssri2), q_l3.append(qi2), wp_l3.append(wpi2)
            if bool(sm_l41):
                smi4, prei4, temi4, w10i4, pevi4, ei4, ssri4, qi4, wpi4 = np.nanmean(sm_l41), np.nanmean(pre_l41), np.nanmean(tem_l41), np.nanmean(w10_l41), np.nanmean(pev_l41), np.nanmean(e_l41), np.nanmean(ssr_l41), np.nanmean(q_l41), np.nanmean(wp_l41)
                sm_l4.append(smi4), pre_l4.append(prei4), tem_l4.append(temi4), w10_l4.append(w10i4), pev_l4.append(pevi4), e_l4.append(ei4), ssr_l4.append(ssri4), q_l4.append(qi4), wp_l4.append(wpi4)
            if bool(sm_l3):
                sm_l5.append(sm_l3), pre_l5.append(pre_l3), tem_l5.append(tem_l3), w10_l5.append(w10_l3), pev_l5.append(pev_l3), e_l5.append(e_l3), ssr_l5.append(ssr_l3), q_l5.append(q_l3), wp_l5.append(wp_l3)
    if flag == 0:
        return sm_l11, pre_l11, tem_l11, w10_l11, pev_l11, e_l11, ssr_l11, q_l11, wp_l11
    elif flag == 1:
        return sm_l1, pre_l1, tem_l1, w10_l1, pev_l1, e_l1, ssr_l1, q_l1, wp_l1
    elif flag == 2:
        return sm_l4, pre_l4, tem_l4, w10_l4, pev_l4, e_l4, ssr_l4, q_l4, wp_l4
    elif flag == 3:
        return sm_l5, pre_l5, tem_l5, w10_l5, pev_l5, e_l5, ssr_l5, q_l5, wp_l5

def draw_boxplot(x_l,y_l1, y_l2, ax, color1,width1, name1, name2, name3, name31, name32, **kwargs):
    y_combined = np.concatenate([y_l1, y_l2])
    print(y_combined)
    plot_data = pd.DataFrame({name1:x_l*2, name2:y_combined, name3:[name31]*len(x_l)+[name32]*len(x_l)})
    box1 = sns.boxplot(data=plot_data, x=name1, y=name2, hue=name3, ax=ax, palette=color1, fill=True, width=width1, dodge=True)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    ax.tick_params(axis='both', labelsize=8)
    legend = ax.get_legend()
    if legend:
        plt.legend(loc='upper right',ncol=2)
        # 直接设置标题字体属性，不改变文字
        legend_title = legend.get_title()
        legend_title.set_fontsize(8)
        # legend_title.set_fontweight('bold')
        # legend_title.set_color('darkblue')
        # 设置图例项字体
        for text in legend.get_texts():
            text.set_fontsize(8)



def draw_var_evo_boxplot(list1, ds1, ds2, ax, pentad_list, list3, name_num_list):
    # ten_pentad1 = ['-3','','-1','start','','','end','+1','' ,'+3']#'onset_','recover_',
    # ten_num = ['(a)','(b)','(c)','(d)','(e)','(f)','(g)','(h)','(i)']
    # fig2, ax2 = plt.subplots(5,2,figsize=(15,10),gridspec_kw={'hspace':0.3, 'wspace':0.15})#sharey=True,  sharex=True,
    # ax2[4,1].axis('off')
    for ind3, i2 in enumerate(list1):
        rown, coln = ind3 // 2, ind3 % 2

        #一起绘制
        #if  i2 != 'pev':
        varval = ds1['event_var'].sel(var_=i2)
        varval_sd = ds2['event_var'].sel(var_=i2)
        box_ = ax[rown, coln].boxplot(varval_sd.values, patch_artist=True, boxprops=dict(facecolor='lightskyblue'), medianprops=dict(color='k'),showmeans=True,meanprops=dict(marker='s', markersize=5,markeredgecolor='k',markerfacecolor='none',markeredgewidth=1),positions=np.arange(1,11,1)+0.15,widths=0.3)
        mean_ = [item.get_ydata()[0] for item in box_['means']]
        ax[rown, coln].plot(np.arange(1,11,1)+0.3, mean_, 'r--',linewidth=1,color='skyblue')
        #ax2[rown, coln].set_title('%s %s' % ('缓旱', var_name[ind3]), fontsize=8, loc='left', x=0.01, y=0.85)

        box_fd = ax[rown, coln].boxplot(varval.values,patch_artist=True, boxprops=dict(facecolor='lightpink'), medianprops=dict(color='k'),showmeans=True,
                                         meanprops=dict(marker='s', markersize=5,markeredgecolor='k',markerfacecolor='none',markeredgewidth=1),positions=np.arange(1,11,1)-0.15, widths=0.3)
        mean_fd = [item.get_ydata()[0] for item in box_fd['means']]
        ax[rown, coln].plot(np.arange(1,11,1)-0.3, mean_fd, 'r--',linewidth=1,color='pink')
        ax[rown, coln].set_title('%s %s' % (name_num_list[ind3], list3[ind3]), fontsize=10, loc='left', )#x=0.01,y=0.85

        # ax2[rown,coln].axvline(x=4, color='black', linewidth=0.5, linestyle='--')
        # ax2[rown,coln].axvline(x=7, color='black', linewidth=0.5, linestyle='--')
        ax[rown,coln].set_xticks(np.arange(1,11,1))
        #ax2[rown, coln].set_yticks(np.arange(0, 101, 20))#np.arange(0, 101, 20)   [-2,-1.5,-1,-0.5,0,0.5,1,1.5,2]
        ax[rown, coln].set_xticklabels(pentad_list)
        if ind3 == 8 or ind3 == 7:
            ax[rown, coln].set_xlabel('时间/侯',fontsize=10)
        # if (coln == 0 and rown >= 1) or (coln == 1 and rown == 0):
        #     #ax2[rown,coln].text(0, 1, '%', transform=ax2[rown,coln].transAxes, ha='center', va='bottom', fontsize=10)
        #     ax[rown, coln].set_ylabel('距平', fontsize=10)#相对百分位含量/%
        if coln == 0:
            ax[rown, coln].set_ylabel('相对百分位含量/%', fontsize=10)  # 相对百分位含量/%
        ax[rown,coln].tick_params(axis='both', direction='in', labelsize=10)
    plt.tight_layout()
    # fig2.savefig(r'D:\FD\pic\水文气象要素pic\fsd_var_scaler_evolu（以长江上游shp格点内事件）.jpg',dpi=300)
    # plt.show()


def select_k_cluster_(fea_arr, fig1_name):
    scaler = StandardScaler()
    fea_scaled = scaler.fit_transform(fea_arr)
    distortions, silhouette_scores = [], []
    # k_range = range(2,10)
    for ki in range(1, 21):
        kmeans = KMeans(n_clusters=ki, random_state=42)  # init='k-means++'
        kmeans.fit(fea_scaled)
        distortions.append(kmeans.inertia_)
        # 计算轮廓系数（可选）
        if len(np.unique(kmeans.labels_)) > 1:  # 避免单一簇的情况
            silhouette_scores.append(silhouette_score(fea_arr, kmeans.labels_))
        else:
            silhouette_scores.append(np.nan)
    fig1, ax1 = plt.subplots(1, 2, figsize=(8, 6))
    ax1[0].plot(np.arange(1, 21), distortions, 'ro-')
    ax1[1].plot(np.arange(1, 21), silhouette_scores, 'bo-')
    fig1.savefig(r'E:\FD\pic\水文气象要素pic\%s'%(fig1_name))
    plt.show()


# def each_event_main_factor(indi, sm_l, pre_l, tem_l, w10_l, pev_l, e_l, ssr_l, q_l, wp_l):
#     smi, prei, temi, w10i, pevi, ei, ssri, qi, wpi = sm_l[indi], pre_l[indi], tem_l[indi], w10_l[indi], pev_l[indi], e_l[indi], ssr_l[indi], q_l[indi], wp_l[indi]
#     var_l = [prei, temi, w10i, pevi, ei, ssri, qi, wpi]
#     for i in range(7):
#         ci, pi = pearsonr(smi, var_l[i])

def cal_grid_event_freq(l_, lon, lat, df):
    n = np.zeros((len(lon), len(lat)))
    for ind_, i in enumerate(l_):
        row = df[df['label'] == i]
        g_l2 = []
        for i1, r_i in row.iterrows():
            # print(r_i['grid1'])
            g_l, g_l1 = [], []
            grid_2 = r_i['grid1'].replace('[  ', '[ ').replace('[ ', '[').replace('   ', '  ').replace('  ', ' ')
            grid_1 = grid_2.replace(', ', ',')  # replace('\n ', ' ')
            grid_ = ast.literal_eval(grid_1)
            # print(grid_)
            for g_i in grid_:
                for i2 in g_i:
                    if isinstance(i2, list):
                        g_l.append(i2)
                    else:
                        g_l.append(g_i)
                        # print(i, g_l)
                        continue
            for g_li in g_l:
                if g_li not in g_l1:
                    g_l1.append(g_li)
            g_l2.append(len(g_l1))
        for i3, g_i in enumerate(g_l1):
            if g_i is Ellipsis:
                continue
            lon_i, lat_i = lon[g_i[1]], lat[g_i[0]]
            n[g_i[1], g_i[0]] += 1

    df2 = pd.DataFrame({'lon': np.repeat(lon, len(lat)), 'lat': np.tile(lat, len(lon)), 'freq': n.flatten()})  # n 为对应的值
    return n, df2