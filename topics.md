---
layout: page
title: "专题知识库"
permalink: /topics/
---

{% assign topic_pages = site.pages | where_exp: "item", "item.path contains 'content/topics/'" | sort: "title" %}

按主题沉淀全球财经长期议题、观察框架与关键来源。

{% for item in topic_pages %}
## [{{ item.title }}]({{ item.url | relative_url }})

- 地区：{{ item.regions | join: " / " }}
- 市场：{{ item.markets | join: " / " }}
- 主题：{{ item.themes | join: " / " }}
- 摘要：{{ item.summary }}

{% endfor %}
