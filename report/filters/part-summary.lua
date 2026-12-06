-- Renders the custom blocks of report.qmd in both formats.
--   ::: {.part-summary part="base|prune|int8|redesign"}  Goal / Approach / Result panel
--   ::: {.answer-box title="..."}                         titled answer panel
-- In LaTeX these become the tcolorbox environments defined in preamble.tex.
-- For the PDF (academic layout) it also renumbers the headings:
--   every section is numbered except References, each part heading gets a
--   "(Part N)" suffix, and "Appendix X: Title" headings become \appendix sections.

local colours = { prune = "prune", int8 = "int8", redesign = "accent", base = "basegrey" }
local part_of = { ["sec-part0"] = "0", ["sec-part1"] = "1", ["sec-part2"] = "2",
                  ["sec-part3"] = "3", ["sec-part4"] = "4" }
local appendix_started = false

local function wrap(el, open)
  local blocks = { pandoc.RawBlock("latex", open) }
  for _, b in ipairs(el.content) do table.insert(blocks, b) end
  return blocks
end

local function numbered(el)
  el.classes = el.classes:filter(function(c) return c ~= "unnumbered" end)
  return el
end

function Header(el)
  if not quarto.doc.is_format("latex") then return nil end
  local text = pandoc.utils.stringify(el.content)
  if text == "References" then return nil end

  if el.level == 1 and text:match("^Appendix %u: ") then
    -- drop the "Appendix", " ", "X:", " " inlines; LaTeX supplies the letter
    local rest = pandoc.Inlines({})
    for i = 5, #el.content do rest:insert(el.content[i]) end
    el.content = rest
    numbered(el)
    if not appendix_started then
      appendix_started = true
      return { pandoc.RawBlock("latex", "\\vbbappendix"), el }
    end
    return el
  end

  local part = part_of[el.identifier]
  if part then
    local replaced = false
    el.content = el.content:walk({
      Str = function(s)
        if s.text == "(bonus)" then
          replaced = true
          return pandoc.Str("(Part " .. part .. ", bonus)")
        end
      end })
    if not replaced then
      el.content:insert(pandoc.Space())
      el.content:insert(pandoc.Str("(Part " .. part .. ")"))
    end
  end
  return numbered(el)
end

-- Short tables should not split across pages. Before each table that fits on a
-- page, ask for the space it needs (estimated from its text) so that LaTeX moves
-- it to the next page instead of splitting it. A heading right above the table
-- moves with it.
local LINE_CHARS = 100   -- characters per full-width line of \small table text
local MAX_LINES = 30     -- longer tables may split

local function row_lines(row, shares)
  local lines = 1
  for i, cell in ipairs(row.cells) do
    local chars = #pandoc.utils.stringify(cell.contents)
    local width = math.max(8, math.floor(LINE_CHARS * (shares[i] or shares[#shares])))
    lines = math.max(lines, math.ceil(chars / width))
  end
  return lines
end

local function table_lines(tbl)
  local n = #tbl.colspecs
  local total, shares = 0, {}
  for _, spec in ipairs(tbl.colspecs) do
    local w = spec[2]
    if type(w) ~= "number" or w <= 0 then w = 1 / n end
    total = total + w
  end
  for i, spec in ipairs(tbl.colspecs) do
    local w = spec[2]
    if type(w) ~= "number" or w <= 0 then w = 1 / n end
    shares[i] = w / total
  end
  local lines = 0
  for _, row in ipairs(tbl.head.rows) do lines = lines + row_lines(row, shares) end
  for _, body in ipairs(tbl.bodies) do
    for _, row in ipairs(body.body) do lines = lines + row_lines(row, shares) end
  end
  -- a \small table row with \arraystretch 1.15 is about one text line; add a one-line
  -- caption and the rules, plus the extra lines of a longer caption
  local caption = pandoc.utils.stringify(tbl.caption.long):gsub("%s*{#.*}%s*$", "")  -- drop {#tbl-...}
  local caption_lines = math.ceil(#caption / LINE_CHARS)
  return lines + 4 + math.max(0, caption_lines - 1)
end

function Blocks(blocks)
  if not quarto.doc.is_format("latex") then return nil end
  local out = pandoc.Blocks({})
  for i, b in ipairs(blocks) do
    if b.t == "Table" then
      local lines = table_lines(b)
      if lines <= MAX_LINES then
        local need = pandoc.RawBlock("latex", "\\needspace{" .. lines .. "\\baselineskip}")
        local prev = out[#out]
        if prev and prev.t == "Header" then
          need.text = "\\needspace{" .. (lines + 3) .. "\\baselineskip}"
          out:insert(#out, need)
        else
          out:insert(need)
        end
      end
    end
    out:insert(b)
  end
  return out
end

function Div(el)
  if not quarto.doc.is_format("latex") then
    if el.classes:includes("answer-box") and el.attributes["title"] then
      local title = pandoc.Div({ pandoc.Plain({ pandoc.Str(el.attributes["title"]) }) }, { class = "answer-title" })
      table.insert(el.content, 1, title)
      el.attributes["title"] = nil
      return el
    end
    return nil
  end
  if el.classes:includes("part-summary") then
    local colour = colours[el.attributes["part"] or "redesign"] or "accent"
    local blocks = wrap(el, "\\begin{partsummary}{" .. colour .. "}")
    table.insert(blocks, pandoc.RawBlock("latex", "\\end{partsummary}"))
    return blocks
  end
  if el.classes:includes("answer-box") then
    local title = el.attributes["title"] or ""
    local blocks = wrap(el, "\\begin{answerbox}{" .. title .. "}")
    table.insert(blocks, pandoc.RawBlock("latex", "\\end{answerbox}"))
    return blocks
  end
  return nil
end
