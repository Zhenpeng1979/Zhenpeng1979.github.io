#!/usr/bin/env ruby
# frozen_string_literal: true

require "fileutils"
require "json"
require "open-uri"
require "rexml/document"
require "time"

root = File.expand_path("../..", __dir__)
output_dir = File.join(root, "data", "market")
ECB_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"

PLACEHOLDER_INDICES = [
  { "name" => "S&P 500（样本）", "value" => "5,640.21", "change" => "静态样本" },
  { "name" => "Nasdaq 100（样本）", "value" => "20,214.85", "change" => "静态样本" },
  { "name" => "STOXX Europe 600（样本）", "value" => "534.11", "change" => "静态样本" }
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
  "indices" => PLACEHOLDER_INDICES,
  "fx" => fetch_ecb_fx,
  "macro" => default_macro(generated_at.strftime("%Y-%m-%d")),
  "notes" => [
    "指数部分暂为静态样本，占位展示页面结构。",
    "如需接入实时或日频指数，请替换为稳定公开接口。"
  ]
}

FileUtils.mkdir_p(output_dir)
dated_path = File.join(output_dir, "#{generated_at.strftime('%Y-%m-%d')}.json")
latest_path = File.join(output_dir, "latest.json")

json = JSON.pretty_generate(payload)
File.write(dated_path, json)
File.write(latest_path, json)

puts "Saved market snapshot to #{latest_path}"
