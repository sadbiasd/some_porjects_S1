import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pylab import mpl
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader
import maskout31
from eofs.standard import Eof
from pykrige.ok import OrdinaryKriging
from matplotlib.gridspec import GridSpec
import pywt
from scipy.stats import linregress
from scipy import stats
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

df = pd.read_csv(r'1_M_Atm_Nc.dat', index_col=0)
df.index = df.index.astype(str)
WPSH_index = df.loc[:, ['5', '16', '27']]

filtered_df = WPSH_index.loc[
    (df.index >= '198001') &
    (df.index <= '202412')
]

WPSH_index_june_july = filtered_df[
    filtered_df.index.str[4:6].isin(['06', '07'])
]

WPSH_index_june_july = WPSH_index_june_july.rename(columns={
    '5': '西太副高面积指数',
    '16': '西太副高强度指数',
    '27': '西太副高脊线位置指数'
})
WPSH_index_june_july['year'] = WPSH_index_june_july.index.str[:4].astype(int)
WPSH_index_june_july['month'] = WPSH_index_june_july.index.str[4:6].astype(int)

june_df = WPSH_index_june_july[WPSH_index_june_july['month'] == 6]
july_df = WPSH_index_june_july[WPSH_index_june_july['month'] == 7]

june_july_avg = pd.DataFrame()
for col in ['西太副高面积指数', '西太副高强度指数', '西太副高脊线位置指数']:
    yearly_avg = WPSH_index_june_july.groupby('year')[col].mean().reset_index()
    june_july_avg[col] = yearly_avg[col]
june_july_avg['year'] = yearly_avg['year']

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

line_color = {
    'data_june': 'k',
    'data_july': 'k',
    'data_avg': 'k',
    'trend_all': 'tab:red',
    'trend_1980_1999': 'tab:green',
    'trend_2000_2024': 'tab:purple',
    'mean': 'tab:blue'
}

segments = [
    (1980, 1984),
    (1985, 1989),
    (1990, 1994),
    (1995, 1999),
    (2000, 2004),
    (2005, 2009),
    (2010, 2014),
    (2015, 2019),
    (2020, 2024)
]

data_series = [
    {'data': june_df, 'title': '6月西太副高脊线位置指数', 'ylabel': '面积指数', 'marker': 'o', 'color': 'data_june'},
    {'data': july_df, 'title': '7月西太副高脊线位置指数', 'ylabel': '面积指数', 'marker': 'o', 'color': 'data_july'},
    {'data': june_july_avg, 'title': '6-7月平均西太副高脊线位置指数', 'ylabel': '面积指数', 'marker': 'o', 'color': 'data_avg'}
]

fig, axes = plt.subplots(1, 3, figsize=(18, 4), dpi=300)
def add_trendline(ax, data, years, label, color_key, start_year, end_year):
    """添加趋势线并返回方程文本"""
    mask = (years >= start_year) & (years <= end_year)
    x = years[mask]
    y = data[mask]

    if len(x) < 2:
        return ""

    slope, intercept, r_value, p_value, _ = stats.linregress(x, y)
    ax.plot(x, slope * x + intercept,
            color=line_color[color_key],
            linewidth=1.5,
            label=label,
            linestyle='--')

    # 创建方程文本
    equation = f"y = {slope:.4f}x {'+' if intercept >= 0 else '-'} {abs(intercept):.2f}"
    if p_value < 0.1:  # 90%信度检验
        equation += "*"

    return equation


for i, series in enumerate(data_series):
    ax = axes[i]
    data = series['data']

    # 绘制原始数据点
    ax.plot(data['year'], data['西太副高脊线位置指数'],
            marker=series['marker'],
            markersize=4,
            linewidth=1.2,
            color=line_color[series['color']],
            label=series['title'])

    # 添加趋势线
    y_data = data['西太副高脊线位置指数'].values
    years = data['year'].values
    eq_all = add_trendline(ax, y_data, years, '1980-2024年趋势线', 'trend_all', 1980, 2024)
    eq_1980_1999 = add_trendline(ax, y_data, years, '1980-1999年趋势线', 'trend_1980_1999', 1980, 1999)
    eq_2000_2024 = add_trendline(ax, y_data, years, '2000-2024年趋势线', 'trend_2000_2024', 2000, 2024)

    for start, end in segments:
        period_data = data[(data['year'] >= start) & (data['year'] <= end)]
        if not period_data.empty:
            mean_val = period_data['西太副高脊线位置指数'].mean()
            ax.hlines(mean_val, start, end,
                      colors=line_color['mean'],
                      linestyles='--',
                      linewidth=1.2,
                      alpha=0.8)

    # 设置坐标轴范围
    ax.set_xlim(1980, 2024)
    ax.set_xticks(np.arange(1980, 2025, 5))
    ax.tick_params(axis='both', labelsize=14)
    ax.set_title(series['title'], fontsize=12)
    ax.set_ylabel(series['ylabel'], fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)

    ax.text(0.05, 0.95, eq_all,
            transform=ax.transAxes,
            fontsize=15,
            va='top',
            ha='left',
            color=line_color['trend_all'])

    ax.text(0.05, 0.88, eq_1980_1999,
            transform=ax.transAxes,
            fontsize=15,
            va='top',
            ha='left',
            color=line_color['trend_1980_1999'])

    ax.text(0.05, 0.81, eq_2000_2024,
            transform=ax.transAxes,
            fontsize=15,
            va='top',
            ha='left',
            color=line_color['trend_2000_2024'])
    ax.set_xlabel('年份', fontsize=16)

plt.tight_layout()
plt.savefig(r'D:\歙县项目\图片\降雨量分析\西太副高脊线位置指数变化趋势.jpg', dpi=300, bbox_inches='tight')
plt.show()