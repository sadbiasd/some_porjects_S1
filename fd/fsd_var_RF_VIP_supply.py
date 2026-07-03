# -*- coding:utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.inspection import permutation_importance
from func_to_process_droughtcharacter0816 import _calculate_vips, cal_character, draw_var_importance, pls_cross_validation, rf_params_, permuta_feature
import shap
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('TkAgg')
plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.serif'] = ['Times New Roman']

# sd_tl, sd_il, sd_al = cal_character(sd_l1, sd_event)
# fd_tl, fd_il, fd_al = cal_character(fd_l1, fd_event)


var_sddf_ = pd.read_csv(r'D:\FD\pic\水文气象要素pic\各要素csv文件\生长季缓旱要素标准化(每个事件每候一个均值).csv', index_col=0)
var_fddf_ = pd.read_csv(r'D:\FD\pic\水文气象要素pic\各要素csv文件\生长季骤旱要素标准化(每个事件每候一个均值).csv', index_col=0)

sm_fdl, pre_fdl, tem_fdl, w10_fdl, pev_fdl, e_fdl, ssr_fdl, q_fdl, wp_fdl = var_fddf_['sm'].values, var_fddf_['pre'].values, var_fddf_['tem'].values, var_fddf_['w10'].values, var_fddf_['pev'].values, var_fddf_['e'].values, var_fddf_['ssr'].values, var_fddf_['q'].values, var_fddf_['wp'].values
sm_sdl, pre_sdl, tem_sdl, w10_sdl, pev_sdl, e_sdl, ssr_sdl, q_sdl, wp_sdl = var_sddf_['sm'].values, var_sddf_['pre'].values, var_sddf_['tem'].values, var_sddf_['w10'].values, var_sddf_['pev'].values, var_sddf_['e'].values, var_sddf_['ssr'].values, var_sddf_['q'].values, var_sddf_['wp'].values

sd_var_arr_, fd_var_arr_ = np.column_stack([pre_sdl, tem_sdl, w10_sdl, e_sdl, ssr_sdl, q_sdl, wp_sdl]), np.column_stack([pre_fdl, tem_fdl, w10_fdl, e_fdl, ssr_fdl, q_fdl, wp_fdl])

# #PSL&VIP
# optimal_n_comp_pls_sd, min_score_pls_sd, improvement_l_pls_sd = pls_cross_validation(sd_var_arr_.shape[1], sd_var_arr_, np.array(sm_sdl).reshape(-1,1), 5)
# pls_sd = PLSRegression(n_components=optimal_n_comp_pls_sd)  #需要交叉验证
# pls_sd.fit_transform(sd_var_arr_, np.array(sm_sdl).reshape(-1,1))
# sd_vip_ = _calculate_vips(pls_sd)
# optimal_n_comp_pls_fd, min_score_pls_fd, improvement_l_pls_fd = pls_cross_validation(fd_var_arr_.shape[1], fd_var_arr_, np.array(sm_fdl).reshape(-1,1), 5)
# pls_fd = PLSRegression(n_components=optimal_n_comp_pls_fd)  #需要交叉验证
# pls_fd.fit_transform(fd_var_arr_, np.array(sm_fdl).reshape(-1,1))
# fd_vip_ = _calculate_vips(pls_fd)
#
# var_name_l = ['降水','气温','风速','潜在蒸散发','蒸发','太阳辐射','可降水量','水汽通量']
# gig1, ax1 = plt.subplots(1,1, figsize=(6,6))
# draw_var_importance(var_name_l, pls_fd.coef_[0], pls_sd.coef_[0], ax1, ['lightpink', 'lightskyblue'], 0.5, '水文气象要素','系数','干旱','骤旱','缓旱',model_=2)
# # ax1.set_yticks(np.linspace(0, 1.5, 6))
# ax1.set_yticklabels(ax1.get_yticklabels(), fontsize=8)
# plt.tight_layout()
# gig1.savefig(r'D:\FD\pic\水文气象要素pic\每个事件每一候网格平均要素散点1\生长季与土壤湿度百分位数的PLSR系数(每个事件每候一个均值)(提前三候).jpg', dpi=300)
# plt.show()


#RF
# optiaml_rf_params_sd, optimal_rf_score_sd =  rf_params_(sd_var_arr_, np.array(sm_sdl).reshape(-1,1))
# rf_sd = RandomForestRegressor(n_estimators=optiaml_rf_params_sd['n_estimators'], max_depth=optiaml_rf_params_sd['max_depth'], min_samples_split=optiaml_rf_params_sd['min_samples_split'], min_samples_leaf=optiaml_rf_params_sd['min_samples_leaf'], max_features=optiaml_rf_params_sd['max_features'], random_state=42)
# rf_sd.fit(sd_var_arr_, np.array(sm_sdl).reshape(-1,1))
# rf_sd_importance_ = rf_sd.feature_importances_
# feature_p_sd, import_mean_sd_, import_std_sd_ = permuta_feature(rf_sd, sd_var_arr_, np.array(sm_sdl).reshape(-1,1))
# explainer_sd = shap.TreeExplainer(rf_sd)
# shap_val_sd = explainer_sd(sd_var_arr_)
# #shap.summary_plot(shap_val_sd, sd_var_arr_)
#
# optiaml_rf_params_fd, optimal_rf_score_fd =  rf_params_(fd_var_arr_, np.array(sm_fdl).reshape(-1,1))
# rf_fd = RandomForestRegressor(n_estimators=optiaml_rf_params_fd['n_estimators'], max_depth=optiaml_rf_params_fd['max_depth'], min_samples_split=optiaml_rf_params_fd['min_samples_split'], min_samples_leaf=optiaml_rf_params_fd['min_samples_leaf'], max_features=optiaml_rf_params_fd['max_features'], random_state=42)
# rf_fd.fit(fd_var_arr_, np.array(sm_fdl).reshape(-1,1))
# rf_fd_importance_ = rf_fd.feature_importances_
# feature_p_fd, import_mean_fd_, import_std_fd_ = permuta_feature(rf_fd, fd_var_arr_, np.array(sm_fdl).reshape(-1,1))  #计算排列重要性
# explainer_fd = shap.TreeExplainer(rf_fd)
# shap_val_fd = explainer_fd(fd_var_arr_)
# #shap.summary_plot(shap_val_fd, fd_var_arr_)
# print(shap_val_sd, shap_val_fd)
#
# var_name_l = ['降水','气温','风速','蒸发', '太阳辐射','可降水量','水汽通量散度']
# gig2, ax2 = plt.subplots(1,1, figsize=(6,6))
# draw_var_importance(var_name_l, np.mean(np.abs(shap_val_fd.values), axis=0), np.mean(np.abs(shap_val_sd.values), axis=0), ax2, ['lightpink', 'lightskyblue'], 0.5, '水文气象要素','要素重要性','干旱','骤旱','缓旱', model_=1)
# # rf_importance_combined_ = np.concatenate([rf_fd_importance_, rf_sd_importance_])
# # ax2.set_yticks(np.linspace(0, np.ceil(np.max(rf_importance_combined_)*10)/10, 6))
# # ax2.set_yticklabels(ax2.get_yticklabels(), fontsize=8)
# plt.tight_layout()
# #gig2.savefig(r'D:\FD\pic\水文气象要素pic\每事件网格平均要素平均散点\生长季其它要素真值与土壤湿度的要素重要值_RF_排序重要性_每个事件每候一个均值_无pev理论值_.jpg', dpi=300)
# plt.show()


# #Ridge回归，消除共线性
# rcv_ = RidgeCV(alphas=np.logspace(-3,3,13), store_cv_values=True)
# # s_= StandardScaler()
# # sd_var_arr_s_, fd_var_arr_s_ = s_.fit_transform(sd_var_arr_), s_.fit_transform(fd_var_arr_)
# sd_aplha, fd_alpha = rcv_.fit(np.array(pev_sdl).reshape(-1,1), np.array(sm_sdl).reshape(-1,1)).alpha_, rcv_.fit(np.array(pev_fdl).reshape(-1,1), np.array(sm_fdl).reshape(-1,1)).alpha_
# ridge_sd, ridge_fd = Ridge(alpha=sd_aplha), Ridge(alpha=fd_alpha)
# ridge_fd.fit(np.array(pev_fdl).reshape(-1,1), np.array(sm_fdl).reshape(-1,1)), ridge_sd.fit(np.array(pev_sdl).reshape(-1,1), np.array(sm_sdl).reshape(-1,1))
# print(ridge_fd.coef_, ridge_sd.coef_)
# var_name_l = ['潜在蒸散发']#['降水','气温','风速','蒸发','太阳辐射','可降水量','水汽通量散度']#['降水','气温','风速','潜在蒸散发','蒸发','太阳辐射','可降水量','水汽通量散度']
# gig1, ax1 = plt.subplots(1,1, figsize=(6,6))
# draw_var_importance(var_name_l, ridge_fd.coef_[0], ridge_sd.coef_[0], ax1, ['lightpink', 'lightskyblue'], 0.5, '水文气象要素','系数','干旱','骤旱','缓旱',model_=2)
# ax1.set_yticklabels(ax1.get_yticklabels(), fontsize=8)
# plt.tight_layout()
# #gig1.savefig(r'D:\FD\pic\水文气象要素pic\每个事件每一候网格平均要素散点1\与土壤湿度百分位数的岭回归系数(每个事件每候一个均值)(滑动2候)(无pev理论值).jpg', dpi=300)
# plt.show()


# print("arr1 和 arr2 的列均值是否相似:", np.allclose(sd_var_arr_.mean(axis=0), fd_var_arr_.mean(axis=0)))
# # 检查相关性结构（计算协方差矩阵的条件数）
# from numpy.linalg import cond
# print("arr1 的条件数:", cond(sd_var_arr_.T @ sd_var_arr_))
# print("arr2 的条件数:", cond(fd_var_arr_.T @ fd_var_arr_))
# 拟合第一个模型
# rcv1 = RidgeCV(alphas=np.logspace(-3,3,13), store_cv_values=True).fit(sd_var_arr_, np.array(sm_sdl).reshape(-1,1))
# cv_mean_mse_1 = rcv1.cv_values_.mean(axis=0) # 每个alpha对应的平均MSE
#
# # 拟合第二个模型
# rcv2 = RidgeCV(alphas=np.logspace(-3,3,13), store_cv_values=True).fit(fd_var_arr_, np.array(sm_fdl).reshape(-1,1))
# cv_mean_mse_2 = rcv2.cv_values_.mean(axis=0)
#
# # 绘制CV误差曲线
# import matplotlib.pyplot as plt
# plt.figure(figsize=(10, 6))
# plt.plot(np.logspace(-3,3,13), cv_mean_mse_1.reshape(-1,1), 'o-', label='Model for l1')
# plt.plot(np.logspace(-3,3,13), cv_mean_mse_2.reshape(-1,1), 'o-', label='Model for l2')
# plt.axvline(rcv1.alpha_, color='k', linestyle='--', label=f'Best Alpha: {rcv1.alpha_:.4f}')
# plt.xscale('log')
# plt.xlabel('Alpha (log scale)')
# plt.ylabel('Mean CV MSE')
# plt.title('Cross-Validation Error Curves')
# plt.legend()
# plt.show()


# #验证pre&sm
# delta_1 = pre_sdl + e_sdl
# delta_2 = -pev_fdl - pre_fdl
# gig2, ax2 = plt.subplots(1,1, figsize=(6,6))
# sns.regplot(x=delta_2,y=sm_fdl,ax=ax2,ci=90,scatter_kws={'s':1,'color':'k'},line_kws={'color':'tab:red','lw':2, 'alpha':0.6})
# ax2.set_xlabel('潜在蒸散发-降水', fontsize=10)
# ax2.set_ylabel('土壤湿度百分位数', fontsize=10)
# gig2.savefig(r'D:\FD\pic\水文气象要素pic\每个事件每一候网格平均要素散点1\骤旱同期潜在蒸散发-降水与土壤湿度散点.jpg', dpi=300)
# plt.show()

cor_sd, p_sd = pearsonr(pev_sdl, sm_sdl)
cor_fd, p_fd = pearsonr(pev_fdl, sm_fdl)
print(cor_fd,p_fd)
print(cor_sd, p_sd)