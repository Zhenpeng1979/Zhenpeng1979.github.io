---
layout: page
title: "来源说明"
permalink: /sources/
---

{% assign source_pages = site.pages | where_exp: "item", "item.path contains 'content/sources/'" | sort: "title" %}

MVP 仅收录少量稳定公开来源，强调可追溯、可复用与易维护。

{% for item in source_pages %}
## [{{ item.title }}]({{ item.url | relative_url }})

- 类型：{{ item.source_type }}
- 更新频率：{{ item.update_frequency }}
- 覆盖：{{ item.coverage }}
- 摘要：{{ item.summary }}

{% endfor %}
