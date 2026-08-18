#!/usr/bin/env ruby
# frozen_string_literal: true

require "fileutils"
require "json"
require "open-uri"
require "rss"
require "time"

root = File.expand_path("../..", __dir__)
output_dir = File.join(root, "data", "news")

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

def fallback_items(now = Time.now.utc)
  [
    {
      "source" => "BBC Business",
      "category" => "市场",
      "published_at" => now.iso8601,
      "title" => "Global equities trade cautiously ahead of central bank signals",
      "link" => ""
    },
    {
      "source" => "IMF News",
      "category" => "宏观",
      "published_at" => (now - 1800).iso8601,
      "title" => "IMF highlights uneven recovery and persistent financing pressure",
      "link" => ""
    },
    {
      "source" => "MarketWatch Top Stories",
      "category" => "市场",
      "published_at" => (now - 3600).iso8601,
      "title" => "Oil extends gains as traders weigh supply risks and dollar moves",
      "link" => ""
    }
  ]
end

def fetch_feed(source)
  uri = URI.parse(source[:url])
  uri.open(read_timeout: 15, open_timeout: 15, "User-Agent" => "finance-mvp-bot") do |feed|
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
items = fallback_items if items.empty?
items = items.uniq do |item|
  link = item["link"].to_s.strip
  link.empty? ? item["title"] : [item["title"], link]
end
items = items.sort_by { |item| item["published_at"] }.reverse

generated_at = Time.now.utc
payload = {
  "generated_at" => generated_at.iso8601,
  "items" => items,
  "sources" => items.map { |item| item["source"] }.uniq
}

FileUtils.mkdir_p(output_dir)
dated_path = File.join(output_dir, "#{generated_at.strftime('%Y-%m-%d')}.json")
latest_path = File.join(output_dir, "latest.json")

json = JSON.pretty_generate(payload)
File.write(dated_path, json)
File.write(latest_path, json)

puts "Saved #{items.size} news items to #{latest_path}"
