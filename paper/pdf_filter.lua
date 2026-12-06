-- Turn docs/pommitron.md into a research-paper layout:
-- the byline becomes the author, "Abstract" becomes the abstract, and hand-typed section numbers are dropped
-- (LaTeX numbers the sections).
local abstract, in_abstract, byline_done = {}, false, false

function Pandoc(doc)
  local out = {}
  for _, b in ipairs(doc.blocks) do
    if b.t == "Header" then
      local text = pandoc.utils.stringify(b)
      if text == "Abstract" then
        in_abstract = true
        goto continue
      end
      in_abstract = false
      local stripped = text:gsub("^%d+%s+", "")
      if stripped ~= text then
        b.content = pandoc.read(stripped, "markdown").blocks[1].content
      end
    elseif not byline_done and b.t == "Para" and pandoc.utils.stringify(b):match("^Robin Ranjit Singh Chauhan") then
      doc.meta.author = pandoc.MetaInlines(b.content)
      byline_done = true
      goto continue
    end
    if in_abstract then
      table.insert(abstract, b)
    else
      table.insert(out, b)
    end
    ::continue::
  end
  doc.meta.abstract = pandoc.MetaBlocks(abstract)
  doc.blocks = out
  return doc
end
