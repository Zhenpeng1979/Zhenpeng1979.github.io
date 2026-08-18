---
layout: page
title: "日报归档"
permalink: /daily/
---

{% assign daily_pages = site.pages | where_exp: "item", "item.path contains 'content/daily/'" | sort: "date" | reverse %}

按日期浏览生成的全球财经日报。

{% for item in daily_pages %}
## [{{ item.title }}]({{ item.url | relative_url }})

- 日期：{{ item.date | date: "%Y-%m-%d" }}
- 地区：{{ item.regions | join: " / " }}
- 市场：{{ item.markets | join: " / " }}
- 主题：{{ item.themes | join: " / " }}
- 摘要：{{ item.summary }}

{% endfor %}
