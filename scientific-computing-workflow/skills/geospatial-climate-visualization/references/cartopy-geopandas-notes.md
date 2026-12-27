# Cartopy 与 GeoPandas 使用要点

本文是制图实现检查提示，不是针对所有版本的 API 参考。执行前应检查项目实际安装版本并查阅相应版本文档。

## 1. GeoPandas CRS 语义

- `gdf.crs`：查看当前几何列的 CRS。
- `gdf.set_crs(...)`：声明或更正 CRS 元信息，不对坐标值做投影变换。只有在真实 CRS 已知且需要指定/修正元信息时使用；`allow_override` 不应作为绕开 CRS 不一致的手段。
- `gdf.to_crs(...)`：将几何坐标变换到目标 CRS。转换前源 CRS 必须正确。
- GeoPandas 的几何运算是平面几何语义。面积、长度、缓冲区和距离运算应核对坐标单位和 CRS，不能把经纬度度数直接视为米。

## 2. Cartopy projection 与 transform

Cartopy 中常见的两个概念：

- `projection`：GeoAxes 最终显示地图所使用的目标投影。
- `transform`：传入绘图函数的 x/y 数据坐标所属的 CRS。

例如，若 x/y 确实是经度、纬度，可在地图轴上指定一个目标投影，并在绘图调用中声明数据来自地理经纬度 CRS。若 x/y 已是投影坐标，则 transform 必须与该投影坐标相符。

不要因为数据叫 `lon`、`lat` 就忽视坐标可能已经重投影；也不要因地图用 `PlateCarree` 就把所有输入都声明为 `PlateCarree`。

## 3. 常见检查点

- `GeoAxes.set_extent` 的范围可指定其 CRS；确认范围不是在另一个坐标系下表达。
- 添加 Shapely 几何时，向 Cartopy 提供几何实际所在的 CRS。
- 绘制风场时，确认 u/v 是地理东/北分量还是网格相对分量。
- 图层裁切与空间掩膜之前，确认边界数据 CRS、栅格变换和像元边界规则。
- Cartopy 的 Natural Earth 等底图数据可能触发缓存或下载；受限网络环境下应提前检查数据可用性，不要把下载失败误判为数据 CRS 错误。

## 4. 官方文档入口

- Cartopy Matplotlib interface: https://cartopy.readthedocs.io/stable/reference/matplotlib.html
- Cartopy GeoAxes: https://cartopy.readthedocs.io/stable/reference/generated/cartopy.mpl.geoaxes.GeoAxes.html
- GeoPandas projections: https://geopandas.org/en/stable/docs/user_guide/projections.html
- GeoPandas introduction: https://geopandas.org/en/stable/docs/user_guide/introduction.html

不同发布版本的 API 和默认行为可能改变。以当前环境的安装版本及对应官方文档为准。
