---
layout: page
title: "标签 / 分类"
permalink: /tags/
---

{% assign docs = site.pages | where_exp: "item", "item.path contains 'content/daily/' or item.path contains 'content/topics/'" %}

## 按地区

{% for entry in site.data.finance_taxonomy.regions %}
### {{ entry.name }}
{% assign matches = docs | where_exp: "item", "item.regions and item.regions contains entry.name" %}
{% if matches.size > 0 %}
{% for item in matches %}
- [{{ item.title }}]({{ item.url | relative_url }})
{% endfor %}
{% else %}
- 暂无内容
{% endif %}

{% endfor %}

## 按市场

{% for entry in site.data.finance_taxonomy.markets %}
### {{ entry.name }}
{% assign matches = docs | where_exp: "item", "item.markets and item.markets contains entry.name" %}
{% if matches.size > 0 %}
{% for item in matches %}
- [{{ item.title }}]({{ item.url | relative_url }})
{% endfor %}
{% else %}
- 暂无内容
{% endif %}

{% endfor %}

## 按主题

{% for entry in site.data.finance_taxonomy.themes %}
### {{ entry.name }}
{% assign matches = docs | where_exp: "item", "item.themes and item.themes contains entry.name" %}
{% if matches.size > 0 %}
{% for item in matches %}
- [{{ item.title }}]({{ item.url | relative_url }})
{% endfor %}
{% else %}
- 暂无内容
{% endif %}

{% endfor %}
