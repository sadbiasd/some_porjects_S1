# 科研计算专项 Skills 归档（v1.1）

本目录保存四个独立、可组合使用的 Agent Skills。它们从多个科研计算项目中的实际数据处理、事件分析、气候诊断和空间制图任务中提炼，定位为通用任务能力，不绑定某一个研究项目。

## Skill 清单

| Skill ID | 名称 | 主要任务 |
|---|---|---|
| `spatiotemporal-data-processing` | 时空数据处理 | 数据盘点、时间/空间对齐、转换、聚合和质量控制 |
| `event-identification-tracking` | 事件识别与关联 | 候选事件、空间连接、时间跟踪、合并/分裂和目录验证 |
| `climate-circulation-analysis` | 气候环流分析 | 气候态、距平、环流合成、垂直结构、水汽输送和显著性 |
| `geospatial-climate-visualization` | 空间与气候科学制图 | CRS、投影、空间掩膜、专题地图、色标和图件质量控制 |

## 设计原则

- 按任务能力拆分，不按过去的项目名称拆分。
- 不固化特定项目的研究区、阈值、事件判据、分析窗口、投影或绘图参数。
- 科学定义由用户、项目方法资料和经确认的代码提供；Skill 不应擅自发明科学方案。
- 严格区分数据处理、事件识别、物理诊断和制图表达；各 Skill 可以独立使用，也可以按需组合。
- 强调原始数据保护、只读检查、结果可追溯、质量检查和人工操作留痕。
- 当前版本以指令和参考资料为主，不附带自动改写数据或批量生成结果的脚本。

## 目录结构

每个 Skill 目录均包含：

- `SKILL.md`：触发描述、任务边界、执行步骤和结果汇报要求；
- `agents/openai.yaml`：显示信息和隐式调用策略；
- `references/`：按需读取的检查清单和补充说明。

## 使用与存档目录的关系

- 本目录 `scientific-computing-workflow/skills/` 是版本归档、查阅和分发位置。
- 仓库根目录 `.agents/skills/` 是内容相同的 Codex 项目级发现副本。
- 项目级副本只随本仓库提供；没有写入用户级 `%USERPROFILE%\\.agents\\skills\\`，也没有在 ChatGPT 或 Codex 中执行安装操作。
- 将来更新 Skill 时，应同步更新归档版本和项目级副本，并检查两处内容一致。

## Skill 调用示例

在已识别项目级 Skills 的 Codex 会话中，可以显式调用：

```text
$geospatial-climate-visualization
检查当前项目的 Cartopy 地图绘制代码，重点核对数据 CRS、GeoAxes projection、数据 transform、研究区边界和色标设置。先只读检查，不修改文件。
```

也可以由 Codex 根据 Skill 描述判断是否隐式调用；具体行为以正在使用的 Codex 版本为准。

## 版本

- 版本：1.1.0
- 语言：中文指令，英文 Skill ID
- 类型：instruction-first
- Skill 数量：4
- 当前状态：已归档至 GitHub，并提供仓库级 Codex 发现目录；尚未安装到任何 AI 客户端
