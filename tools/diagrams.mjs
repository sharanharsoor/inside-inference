import fs from "node:fs"
import { renderMermaidSVG } from "beautiful-mermaid"
for (const [path, source] of Object.entries(
  JSON.parse(fs.readFileSync(0, "utf-8")),
)) {
  const opts = {
    bg: "#fffefa",
    fg: "#232820",
    accent: "#bd381c",
    line: "#636758",
    font: "Arial",
    padding: 22,
    nodeSpacing: 20,
    layerSpacing: 30,
  }
  let svg = renderMermaidSVG(source, opts)
  if (
    source.startsWith("flowchart LR") &&
    Number(svg.match(/width="([\d.]+)"/)?.[1]) > 780
  )
    svg = renderMermaidSVG(source.replace("flowchart LR", "flowchart TD"), opts)
  fs.writeFileSync(path, svg.replace(/@import[^\n]+/g, "").replace(/[ \t]+$/gm, ""))
}
