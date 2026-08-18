#!/usr/bin/env ruby
# frozen_string_literal: true

require "fileutils"
require "json"
require "time"
require "yaml"

ROOT = File.expand_path("../..", __dir__)
NEWS_PATH = File.join(ROOT, "data", "news", "latest.json")
MARKET_PATH = File.join(ROOT, "data", "market", "latest.json")
DAILY_DIR = File.join(ROOT, "content", "daily")
SNAPSHOT_PATH = File.join(ROOT, "_data", "finance_snapshot.yml")

news = JSON.parse(File.read(NEWS_PATH))
market = JSON.parse(File.read(MARKET_PATH))

date = Time.now.strftime("%Y-%m-%d")
title = "#{date} 全球财经日报"
slug = "#{date}-global-finance-digest.md"
daily_path = File.join(DAILY_DIR, slug)

regions = %w[全球 美国 欧洲 中国]
markets = %w[宏观 股市 汇率 大宗商品]
themes = %w[央行 通胀 能源 AI金融]
summary = "聚合当日主要宏观、市场与 AI 金融动态，形成可归档的静态日报。"

front_matter = {
  "layout" => "page",
  "title" => title,
  "date" => "#{date} 08:00:00 +0000",
  "permalink" => "/daily/#{date}/",
  "regions" => regions,
  "markets" => markets,
  "themes" => themes,
  "summary" => summary
}

headline_lines = news.fetch("items", []).first(5).map do |item|
  title = item["title"]
  link = item["link"].to_s.strip
  rendered_title = link.empty? ? title : "[#{title}](#{link})"
  "- **#{item['source']}**：#{rendered_title}"
end

index_lines = market.fetch("indices", []).map do |item|
  "- **#{item['name']}**：#{item['value']}（#{item['change']}）"
end

fx_lines = market.fetch("fx", []).map do |item|
  "- **#{item['name']}**：#{item['value']}（#{item['change']}）"
end

macro_lines = market.fetch("macro", []).map do |item|
  "- **#{item['date']} · #{item['region']}**：#{item['event']}"
end

body = <<~MARKDOWN
  ---
  #{front_matter.to_yaml.sub(/\A---\s*\n/, "").strip}
  ---

  ## 今日要闻

  #{headline_lines.join("\n")}

  ## 市场表现

  ### 主要指数
  #{index_lines.join("\n")}

  ### 汇率快照
  #{fx_lines.join("\n")}

  ## 宏观事件

  #{macro_lines.join("\n")}

  ## 重点观察

  - 关注央行沟通是否继续主导风险资产定价。
  - 关注能源价格变化是否重新推升通胀预期。
  - 关注 AI 相关资本开支与金融落地进展。
MARKDOWN

snapshot = {
  "updated_at" => news["generated_at"] || Time.now.utc.iso8601,
  "news" => news.fetch("items", []).first(5).map { |item| { "source" => item["source"], "title" => item["title"], "link" => item["link"].to_s } },
  "market" => {
    "indices" => market.fetch("indices", []),
    "fx" => market.fetch("fx", [])
  },
  "macro" => market.fetch("macro", [])
}

FileUtils.mkdir_p(DAILY_DIR)
File.write(daily_path, body)
File.write(SNAPSHOT_PATH, snapshot.to_yaml)

puts "Generated #{daily_path}"
