#!/usr/bin/env ruby
# Regenerate references/<tag>.md from references/openapi.yaml.
# Usage: ruby scripts/gen-reference.rb [path/to/openapi.yaml]
require 'yaml'
root = File.expand_path('..', __dir__)
spec_path = ARGV[0] || File.join(root, 'references', 'openapi.yaml')
d = YAML.load_file(spec_path)
METHODS = %w[get post put patch delete]

def type_of(s)
  return '' unless s.is_a?(Hash)
  t = s['type'] || (s['properties'] ? 'object' : (s['oneOf'] || s['anyOf'] ? 'oneOf' : 'any'))
  t = "#{type_of(s['items'])}[]" if t == 'array' && s['items']
  t += " enum(#{s['enum'].join('|')})" if s['enum']
  t += ' nullable' if s['nullable']
  t += " =#{s['default']}" if s.key?('default')
  t
end

def one_line(txt)
  txt.to_s.gsub(/\s+/, ' ').strip
end

def fields(s, depth = 0, out = [], prefix = '')
  return out unless s.is_a?(Hash)
  s = s['items'] if s['type'] == 'array' && s['items'].is_a?(Hash) && s['items']['properties']
  req = s['required'] || []
  (s['properties'] || {}).each do |k, v|
    desc = one_line(v['description'])
    out << "#{'  ' * depth}- `#{prefix}#{k}` #{type_of(v)}#{req.include?(k) ? ' **required**' : ''}#{desc.empty? ? '' : ' — ' + desc}"
    inner = v['type'] == 'array' ? v['items'] : v
    fields(inner, depth + 1, out) if depth < 2 && inner.is_a?(Hash) && inner['properties']
  end
  %w[oneOf anyOf].each do |k|
    next unless s[k]
    s[k].each_with_index do |alt, i|
      out << "#{'  ' * depth}- (#{k} option #{i + 1}: #{one_line(alt['description'] || alt['title'])})"
      fields(alt, depth + 1, out)
    end
  end
  out
end

def shape(s, depth = 0)
  return '' unless s.is_a?(Hash)
  if s['type'] == 'array'
    return "[#{shape(s['items'], depth)}]"
  end
  return type_of(s) unless s['properties']
  return '{…}' if depth >= 2
  '{ ' + s['properties'].map { |k, v| "#{k}: #{shape(v, depth + 1)}" }.join(', ') + ' }'
end

by_tag = Hash.new { |h, k| h[k] = [] }
d['paths'].each do |path, ops|
  ops.each do |m, op|
    next unless METHODS.include?(m)
    by_tag[(op['tags'] || ['Other']).first] << [m, path, op]
  end
end

tag_desc = (d['tags'] || []).map { |t| [t['name'], t['description']] }.to_h
index = []
by_tag.each do |tag, ops|
  slug = tag.downcase.gsub(/[^a-z0-9]+/, '-').gsub(/-+$/, '')
  lines = ["# #{tag}", '', "Generated from openapi.yaml by scripts/gen-reference.rb. Do not edit by hand.", '']
  lines << one_line(tag_desc[tag]) << '' if tag_desc[tag]
  ops.each do |m, path, op|
    auth = op['security'] == [] ? ' _(no auth)_' : ''
    lines << "## #{m.upcase} #{path}#{auth}"
    lines << '' << "**#{one_line(op['summary'])}**"
    desc = one_line(op['description'])
    lines << '' << desc unless desc.empty? || desc == one_line(op['summary'])
    params = op['parameters'] || []
    unless params.empty?
      lines << '' << 'Parameters:'
      params.each do |p|
        lines << "- `#{p['name']}` (#{p['in']}) #{type_of(p['schema'])}#{p['required'] ? ' **required**' : ''} — #{one_line(p['description'])}"
      end
    end
    if (rb = op['requestBody'])
      (rb['content'] || {}).each do |ct, c|
        lines << '' << "Body (`#{ct}`)#{rb['required'] ? '' : ', optional'}:"
        f = fields(c['schema'])
        lines.concat(f.empty? ? ["- #{shape(c['schema'])}"] : f)
      end
    end
    lines << '' << 'Responses:'
    (op['responses'] || {}).each do |code, r|
      sch = r.dig('content', 'application/json', 'schema')
      other = (r['content'] || {}).keys.reject { |k| k == 'application/json' }
      extra = sch ? " `#{shape(sch)}`" : (other.empty? ? '' : " (#{other.join(', ')})")
      lines << "- #{code} #{one_line(r['description'])}#{extra}"
    end
    lines << ''
  end
  File.write(File.join(root, 'references', "#{slug}.md"), lines.join("\n"))
  index << "| #{tag} | [references/#{slug}.md](references/#{slug}.md) | #{ops.size} |"
end
puts index
