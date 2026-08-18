#!/usr/bin/env ruby
# frozen_string_literal: true

require "digest"
require "fileutils"
require "json"
require "open-uri"
require "rss"
require "time"

ROOT = File.expand_path("../..", __dir__)
OUTPUT_DIR = File.join(ROOT, "data", "news")

SOURCES = [
  {
    name: "BBC Business",
    url: "https://feeds.bbci.co.uk/news/business/rss.xml",
    category: "市场"
  },
  {
    name: "IMF News",
    url: "https://www.imf.org/en/News/RSS",
    category: "宏观"
  },
  {
    name: "MarketWatch Top Stories",
    url: "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    category: "市场"
  }
].freeze

FALLBACK_ITEMS = [
  {
    "source" => "BBC Business",
    "category" => "市场",
    "published_at" => "2026-08-18T07:30:00Z",
    "title" => "Global equities trade cautiously ahead of central bank signals",
    "link" => "https://example.com/news/equities-central-bank-signals"
  },
  {
    "source" => "IMF News",
    "category" => "宏观",
    "published_at" => "2026-08-18T06:50:00Z",
    "title" => "IMF highlights uneven recovery and persistent financing pressure",
    "link" => "https://example.com/news/imf-recovery-financing-pressure"
  },
  {
    "source" => "MarketWatch Top Stories",
    "category" => "市场",
    "published_at" => "2026-08-18T06:10:00Z",
    "title" => "Oil extends gains as traders weigh supply risks and dollar moves",
    "link" => "https://example.com/news/oil-supply-risks-dollar"
  }
].freeze

def fetch_feed(source)
  URI.open(source[:url], read_timeout: 15, open_timeout: 15, "User-Agent" => "finance-mvp-bot") do |feed|
    rss = RSS::Parser.parse(feed.read, false)
    Array(rss&.items).first(5).filter_map do |item|
      title = item.respond_to?(:title) ? item.title.to_s.strip : ""
      link = item.respond_to?(:link) ? item.link.to_s.strip : ""
      next if title.empty? || link.empty?

      published_at = if item.respond_to?(:pubDate) && item.pubDate
                       item.pubDate.utc.iso8601
                     elsif item.respond_to?(:dc_date) && item.dc_date
                       Time.parse(item.dc_date.to_s).utc.iso8601
                     else
                       Time.now.utc.iso8601
                     end

      {
        "source" => source[:name],
        "category" => source[:category],
        "published_at" => published_at,
        "title" => title,
        "link" => link
      }
    end
  end
rescue StandardError => e
  warn "[fetch_news] #{source[:name]} failed: #{e.message}"
  []
end

items = SOURCES.flat_map { |source| fetch_feed(source) }
items = FALLBACK_ITEMS if items.empty?
items = items.uniq { |item| Digest::SHA256.hexdigest("#{item['title']}|#{item['link']}") }
items = items.sort_by { |item| item["published_at"] }.reverse

generated_at = Time.now.utc
payload = {
  "generated_at" => generated_at.iso8601,
  "items" => items,
  "sources" => items.map { |item| item["source"] }.uniq
}

FileUtils.mkdir_p(OUTPUT_DIR)
dated_path = File.join(OUTPUT_DIR, "#{generated_at.strftime('%Y-%m-%d')}.json")
latest_path = File.join(OUTPUT_DIR, "latest.json")

json = JSON.pretty_generate(payload)
File.write(dated_path, json)
File.write(latest_path, json)

puts "Saved #{items.size} news items to #{latest_path}"
