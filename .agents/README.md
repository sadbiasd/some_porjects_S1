# Codex 项目级 Skills

本目录提供当前 Git 仓库专用的 Skills，供 Codex 在打开本仓库时发现和使用。

## 本地范围

- Skills 位于仓库根目录 `.agents/skills/`，属于**项目级**配置。
- 它们不会安装到个人全局目录 `%USERPROFILE%\\.agents\\skills\\`。
- 不会修改 Codex 用户配置，也不会在 ChatGPT 或其他 AI 客户端中自动安装。
- 只有在 Codex 打开此仓库并识别项目级 Skills 时，才可按任务自动匹配或通过 `$skill-name` 显式调用。

## Skills

- `spatiotemporal-data-processing`：时空数据处理
- `event-identification-tracking`：事件识别与关联
- `climate-circulation-analysis`：气候环流分析
- `geospatial-climate-visualization`：空间与气候科学制图

归档版本位于 `scientific-computing-workflow/skills/`。两处内容应保持一致。
