# 全球财经知识库 / 日报系统 MVP

基于 GitHub Pages + Jekyll（minima 主题）的“全球财经开源知识库 + 日报系统”最小可行版本。

## 目录结构

- `content/daily/`：每日日报
- `content/topics/`：专题知识库
- `content/sources/`：来源说明
- `data/news/`：新闻抓取结果
- `data/market/`：市场与宏观数据
- `scripts/fetch/`：采集脚本
- `scripts/build/`：日报与站点摘要构建脚本
- `_data/`：站点读取的生成数据

## 内容维护

### 日报
日报由 `scripts/build/build_daily.rb` 基于 `data/news/latest.json` 与 `data/market/latest.json` 自动生成到 `content/daily/`。

### 专题
在 `content/topics/` 下新增 Markdown 页面，补充主题背景、观察框架与长期跟踪点。

### 来源
在 `content/sources/` 下记录采集来源、更新频率、使用方式与注意事项。

Front matter 示例：
```yaml
---
layout: page
title: "你的页面标题"
permalink: /topics/your-topic/
regions: [全球]
markets: [宏观]
themes: [央行]
---
```

## 本地运行

需要 Ruby 环境，随后执行：
```bash
bundle install
ruby scripts/fetch/fetch_news.rb
ruby scripts/fetch/fetch_market.rb
ruby scripts/build/build_daily.rb
bundle exec jekyll serve
```

打开 http://127.0.0.1:4000 预览。

## 自动更新

仓库包含 `.github/workflows/finance-digest.yml`：

- 每天早晚定时抓取公开数据源
- 生成/更新当日日报与站点摘要
- 自动提交最新内容
