---
layout: page
title: "全球财经知识库"
permalink: /
---

<style>
/* ── 首页专属样式 ── */
.fp-hero {
  background: linear-gradient(135deg, #1a2a4a 0%, #243b6e 100%);
  color: #fff;
  border-radius: 10px;
  padding: 2rem 2.2rem 1.6rem;
  margin-bottom: 2rem;
}
.fp-hero h2 { margin: 0 0 .5rem; font-size: 1.15rem; color: #a8c4e8; letter-spacing: .05em; }
.fp-hero .fp-hero-title { font-size: 1.8rem; font-weight: 700; margin: 0 0 .6rem; }
.fp-hero p { margin: 0; opacity: .85; font-size: .97rem; line-height: 1.6; }

.fp-section { margin-bottom: 2rem; }
.fp-section-title {
  font-size: 1.05rem;
  font-weight: 700;
  color: #1a2a4a;
  border-left: 4px solid #2563eb;
  padding-left: .65rem;
  margin: 0 0 1rem;
}

/* 新闻卡片 */
.fp-news-list { list-style: none; margin: 0; padding: 0; }
.fp-news-list li {
  display: flex;
  align-items: baseline;
  gap: .55rem;
  padding: .55rem .8rem;
  border-radius: 6px;
  border-left: 3px solid transparent;
  transition: background .15s;
}
.fp-news-list li:hover { background: #f0f4ff; border-left-color: #2563eb; }
.fp-news-source {
  font-size: .75rem;
  font-weight: 700;
  white-space: nowrap;
  background: #e8eeff;
  color: #2563eb;
  border-radius: 4px;
  padding: .1rem .4rem;
}
.fp-news-title { font-size: .93rem; line-height: 1.5; }
.fp-news-title a { color: #1a2a4a; text-decoration: none; }
.fp-news-title a:hover { color: #2563eb; text-decoration: underline; }

/* 市场快照表格 */
.fp-market-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: .75rem;
}
.fp-market-card {
  background: #f8faff;
  border: 1px solid #dbe4f5;
  border-radius: 8px;
  padding: .8rem 1rem;
  display: flex;
  flex-direction: column;
  gap: .2rem;
}
.fp-market-name { font-size: .8rem; color: #64748b; }
.fp-market-value { font-size: 1.25rem; font-weight: 700; color: #1a2a4a; }
.fp-market-change { font-size: .82rem; font-weight: 600; }
.fp-market-change.up   { color: #16a34a; }
.fp-market-change.down { color: #dc2626; }
.fp-market-change.flat { color: #64748b; }

/* 宏观日历 */
.fp-macro-list { list-style: none; margin: 0; padding: 0; }
.fp-macro-list li {
  display: flex;
  gap: .7rem;
  align-items: baseline;
  padding: .45rem .5rem;
  border-bottom: 1px solid #f0f0f0;
  font-size: .93rem;
}
.fp-macro-list li:last-child { border-bottom: none; }
.fp-macro-date { font-size: .78rem; color: #64748b; white-space: nowrap; }
.fp-macro-region {
  font-size: .75rem; font-weight: 700;
  background: #fef3c7; color: #92400e;
  border-radius: 4px; padding: .1rem .38rem; white-space: nowrap;
}
.fp-macro-event { color: #1a2a4a; }

/* 专题 / 导航 */
.fp-topic-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: .75rem;
}
.fp-topic-card {
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: .9rem 1rem;
  text-decoration: none;
  color: #1a2a4a;
  transition: box-shadow .15s, border-color .15s;
}
.fp-topic-card:hover { box-shadow: 0 2px 8px rgba(37,99,235,.15); border-color: #2563eb; text-decoration: none; }
.fp-topic-card .fp-topic-name { font-weight: 700; font-size: .95rem; }
.fp-topic-card .fp-topic-summary { font-size: .82rem; color: #64748b; margin-top: .25rem; }

.fp-nav-links { display: flex; flex-wrap: wrap; gap: .6rem; list-style: none; padding: 0; margin: 0; }
.fp-nav-links a {
  display: inline-block;
  background: #f1f5ff;
  color: #2563eb;
  border-radius: 6px;
  padding: .35rem .9rem;
  font-size: .9rem;
  text-decoration: none;
  border: 1px solid #dbe4f5;
}
.fp-nav-links a:hover { background: #2563eb; color: #fff; text-decoration: none; }

.fp-update-time { font-size: .78rem; color: #94a3b8; margin-top: .3rem; }
</style>

{% assign daily_pages = site.pages | where_exp: "item", "item.path contains 'content/daily/'" | sort: "date" | reverse %}
{% assign topic_pages = site.pages | where_exp: "item", "item.path contains 'content/topics/'" | sort: "title" %}
{% assign latest_daily = daily_pages.first %}
{% assign snapshot = site.data.finance_snapshot %}

<!-- ── Hero ── -->
<div class="fp-hero">
  <h2>全球财经知识库</h2>
  <div class="fp-hero-title">
    {% if latest_daily %}{{ latest_daily.title }}{% else %}今日财经日报{% endif %}
  </div>
  <p>基于 GitHub Pages 的全球财经开源知识库与日报系统，聚焦 <strong>新闻、宏观、市场行情</strong> 三类信息。</p>
  {% if latest_daily %}
  <p style="margin-top:.5rem;font-size:.85rem;opacity:.7;">
    最新一期：<a href="{{ latest_daily.url | relative_url }}" style="color:#a8c4e8;">{{ latest_daily.title }}</a>
    &nbsp;·&nbsp; 覆盖：{{ latest_daily.regions | join: " / " }}
  </p>
  {% endif %}
  <p class="fp-update-time">数据更新：{{ snapshot.updated_at }}</p>
</div>

<!-- ── 今日要闻 ── -->
<div class="fp-section">
  <div class="fp-section-title">📰 今日要闻</div>
  <ul class="fp-news-list">
    {% for item in snapshot.news limit: 5 %}
    <li>
      <span class="fp-news-source">{{ item.source }}</span>
      <span class="fp-news-title">
        {% if item.link and item.link != "" %}
          <a href="{{ item.link }}" target="_blank" rel="noopener">{{ item.title }}</a>
        {% else %}
          {{ item.title }}
        {% endif %}
      </span>
    </li>
    {% endfor %}
  </ul>
</div>

<!-- ── 市场快照 ── -->
<div class="fp-section">
  <div class="fp-section-title">📊 市场快照</div>
  <div class="fp-market-grid">
    {% for item in snapshot.market.indices %}
    {% assign chg = item.change %}
    {% if chg contains "+" %}{% assign chg_class = "up" %}
    {% elsif chg contains "-" %}{% assign chg_class = "down" %}
    {% else %}{% assign chg_class = "flat" %}{% endif %}
    <div class="fp-market-card">
      <span class="fp-market-name">{{ item.name }}</span>
      <span class="fp-market-value">{{ item.value }}</span>
      <span class="fp-market-change {{ chg_class }}">{{ item.change }}</span>
    </div>
    {% endfor %}
    {% for item in snapshot.market.fx %}
    {% assign chg = item.change %}
    {% if chg contains "+" %}{% assign chg_class = "up" %}
    {% elsif chg contains "-" %}{% assign chg_class = "down" %}
    {% else %}{% assign chg_class = "flat" %}{% endif %}
    <div class="fp-market-card">
      <span class="fp-market-name">{{ item.name }}</span>
      <span class="fp-market-value">{{ item.value }}</span>
      <span class="fp-market-change {{ chg_class }}">{{ item.change }}</span>
    </div>
    {% endfor %}
  </div>
</div>

<!-- ── 宏观日历 ── -->
<div class="fp-section">
  <div class="fp-section-title">📅 宏观日历</div>
  <ul class="fp-macro-list">
    {% for item in snapshot.macro limit: 3 %}
    <li>
      <span class="fp-macro-date">{{ item.date }}</span>
      <span class="fp-macro-region">{{ item.region }}</span>
      <span class="fp-macro-event">{{ item.event }}</span>
    </li>
    {% endfor %}
  </ul>
</div>

<!-- ── 专题入口 ── -->
{% if topic_pages.size > 0 %}
<div class="fp-section">
  <div class="fp-section-title">📚 专题知识库</div>
  <div class="fp-topic-grid">
    {% for item in topic_pages limit: 6 %}
    <a class="fp-topic-card" href="{{ item.url | relative_url }}">
      <div class="fp-topic-name">{{ item.title }}</div>
      {% if item.summary %}<div class="fp-topic-summary">{{ item.summary }}</div>{% endif %}
    </a>
    {% endfor %}
  </div>
</div>
{% endif %}

<!-- ── 快速导航 ── -->
<div class="fp-section">
  <div class="fp-section-title">🔗 快速导航</div>
  <ul class="fp-nav-links">
    <li><a href="{{ '/daily/' | relative_url }}">日报归档</a></li>
    <li><a href="{{ '/topics/' | relative_url }}">专题知识库</a></li>
    <li><a href="{{ '/sources/' | relative_url }}">来源说明</a></li>
    <li><a href="{{ '/tags/' | relative_url }}">标签 / 分类</a></li>
  </ul>
</div>
