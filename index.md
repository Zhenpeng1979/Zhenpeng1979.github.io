---
layout: page
title: "全球财经知识库"
permalink: /
---

{% assign daily_pages = site.pages | where_exp: "item", "item.path contains 'content/daily/'" | sort: "date" | reverse %}
{% assign topic_pages = site.pages | where_exp: "item", "item.path contains 'content/topics/'" | sort: "title" %}
{% assign latest_daily = daily_pages.first %}

这是一个基于 GitHub Pages 的全球财经开源知识库与日报系统 MVP，聚焦 **新闻、宏观、市场行情** 三类信息，并将其沉淀为可浏览的专题资料与日报归档。

## 今日简报

{% if latest_daily %}
- **最新一期**：[{{ latest_daily.title }}]({{ latest_daily.url | relative_url }})
- **更新时间**：{{ latest_daily.date | date: "%Y-%m-%d" }}
- **覆盖范围**：{{ latest_daily.regions | join: " / " }}
{% else %}
- 暂无日报内容
{% endif %}

## 今日重点

{% for item in site.data.finance_snapshot.news limit: 5 %}
- **{{ item.source }}**：{{ item.title }}
{% endfor %}

## 市场快照

{% for item in site.data.finance_snapshot.market.indices %}
- **{{ item.name }}**：{{ item.value }}（{{ item.change }}）
{% endfor %}

{% for item in site.data.finance_snapshot.market.fx %}
- **{{ item.name }}**：{{ item.value }}（{{ item.change }}）
{% endfor %}

## 宏观日历

{% for item in site.data.finance_snapshot.macro limit: 3 %}
- **{{ item.date }} · {{ item.region }}**：{{ item.event }}
{% endfor %}

## 专题入口

{% for item in topic_pages limit: 5 %}
- [{{ item.title }}]({{ item.url | relative_url }})：{{ item.summary }}
{% endfor %}

## 快速导航

- [日报归档]({{ "/daily/" | relative_url }})
- [专题知识库]({{ "/topics/" | relative_url }})
- [来源说明]({{ "/sources/" | relative_url }})
- [标签 / 分类]({{ "/tags/" | relative_url }})
