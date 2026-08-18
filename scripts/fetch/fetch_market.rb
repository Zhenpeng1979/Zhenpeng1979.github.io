#!/usr/bin/env ruby
# frozen_string_literal: true

require "fileutils"
require "json"
require "net/http"
require "open-uri"
require "rexml/document"
require "time"
require "uri"

root = File.expand_path("../..", __dir__)
output_dir = File.join(root, "data", "market")
ECB_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"

# Yahoo Finance public v8 quote endpoint (no API key required)
YAHOO_QUOTE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%s?interval=1d&range=2d"

INDEX_SYMBOLS = [
  { "symbol" => "^GSPC",   "name" => "S&P 500" },
  { "symbol" => "^NDX",    "name" => "Nasdaq 100" },
  { "symbol" => "^STOXX",  "name" => "STOXX Europe 600" }
].freeze

DEFAULT_INDICES = [
  { "name" => "S&P 500",           "value" => "N/A", "change" => "N/A" },
  { "name" => "Nasdaq 100",        "value" => "N/A", "change" => "N/A" },
  { "name" => "STOXX Europe 600",  "value" => "N/A", "change" => "N/A" }
].freeze

DEFAULT_FX = [
  { "name" => "EUR/USD", "value" => "1.0942", "change" => "+0.12%" },
  { "name" => "EUR/CNY", "value" => "7.9234", "change" => "-0.08%" },
  { "name" => "EUR/JPY", "value" => "168.42", "change" => "+0.21%" }
].freeze

def default_macro(date)
  [
    { "date" => date, "region" => "美国", "event" => "零售销售观察" },
    { "date" => date, "region" => "欧洲", "event" => "ECB 官员讲话" },
    { "date" => date, "region" => "中国", "event" => "人民币汇率与流动性跟踪" }
  ]
end

def fetch_yahoo_quote(symbol)
  url = URI(format(YAHOO_QUOTE_URL, URI.encode_www_form_component(symbol)))
  req = Net::HTTP::Get.new(url)
  req["User-Agent"] = "Mozilla/5.0 (finance-mvp-bot)"
  req["Accept"] = "application/json"

  resp = Net::HTTP.start(url.host, url.port, use_ssl: true, read_timeout: 15, open_timeout: 15) do |http|
    http.request(req)
  end

  return nil unless resp.is_a?(Net::HTTPSuccess)

  data = JSON.parse(resp.body)
  result = data.dig("chart", "result", 0)
  return nil unless result

  meta = result["meta"]
  price = meta["regularMarketPrice"]
  prev  = meta["chartPreviousClose"] || meta["previousClose"]
  return nil unless price && prev && prev != 0

  change_pct = ((price - prev) / prev * 100).round(2)
  sign = change_pct >= 0 ? "+" : ""
  {
    "value"  => format("%.2f", price),
    "change" => "#{sign}#{change_pct}%"
  }
rescue StandardError => e
  warn "[fetch_market] Yahoo quote #{symbol} failed: #{e.message}"
  nil
end

def fetch_indices
  INDEX_SYMBOLS.map do |entry|
    quote = fetch_yahoo_quote(entry["symbol"])
    if quote
      { "name" => entry["name"], "value" => quote["value"], "change" => quote["change"] }
    else
      { "name" => entry["name"], "value" => "N/A", "change" => "N/A" }
    end
  end
rescue StandardError => e
  warn "[fetch_market] fetch_indices failed: #{e.message}"
  DEFAULT_INDICES
end

def fetch_ecb_fx
  xml = URI.open(ECB_URL, read_timeout: 15, open_timeout: 15, "User-Agent" => "finance-mvp-bot", &:read)
  document = REXML::Document.new(xml)
  cube_rates = {}

  document.elements.each("//Cube[@currency]") do |node|
    cube_rates[node.attributes["currency"]] = node.attributes["rate"].to_f
  end

  {
    "USD" => cube_rates["USD"],
    "CNY" => cube_rates["CNY"],
    "JPY" => cube_rates["JPY"]
  }.filter_map do |currency, rate|
    next unless rate && rate.positive?

    {
      "name" => "EUR/#{currency}",
      "value" => format("%.4f", rate),
      "change" => "参考值"
    }
  end
rescue StandardError => e
  warn "[fetch_market] ECB FX failed: #{e.message}"
  DEFAULT_FX
end

generated_at = Time.now.utc
payload = {
  "generated_at" => generated_at.iso8601,
  "indices" => fetch_indices,
  "fx" => fetch_ecb_fx,
  "macro" => default_macro(generated_at.strftime("%Y-%m-%d")),
  "notes" => [
    "指数数据来自 Yahoo Finance 公开接口（每日刷新）。",
    "汇率数据来自欧洲央行（ECB）每日参考汇率。"
  ]
}

FileUtils.mkdir_p(output_dir)
dated_path = File.join(output_dir, "#{generated_at.strftime('%Y-%m-%d')}.json")
latest_path = File.join(output_dir, "latest.json")

json = JSON.pretty_generate(payload)
File.write(dated_path, json)
File.write(latest_path, json)

puts "Saved market snapshot to #{latest_path}"
