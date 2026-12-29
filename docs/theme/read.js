// Articles, illustrations and links work before this enhancement is loaded.
const $ = (selector) => document.querySelector(selector)
document.querySelectorAll("[data-copy]").forEach((button) => {
  button.setAttribute('aria-live', 'polite')
  button.hidden = false
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(
        button.closest(".snippet").querySelector("code").textContent,
      )
      button.textContent = "Copied"
    } catch {
      const range = document.createRange()
      range.selectNodeContents(button.closest(".snippet").querySelector("code"))
      const selection = window.getSelection()
      selection.removeAllRanges()
      selection.addRange(range)
      button.textContent = "Selected"
    }
    setTimeout(() => (button.textContent = "Copy"), 2000)
  }
})
const dialog = $("dialog"),
  input = $("dialog input"),
  matches = $("#matches"),
  open = $("[data-search]")
const root = document.body.dataset.root
let data
function el(tag, text) {
  const item = document.createElement(tag)
  item.textContent = text
  return item
}
function results() {
  if (!data) return
  const q = input.value.toLowerCase().trim()
  matches.replaceChildren()
  if (!q) {
    matches.append(
      el("p", "Try “prefix”, “llm-d”, “attention” or “first token”."),
    )
    return
  }
  const terms = q.split(/\s+/)
  const ranked = data
    .map(([url, title, section, body, scope]) => {
      const headline = [title, section, scope].join(" ").toLowerCase()
      const text = body.toLowerCase()
      const all = headline + " " + text
      if (!terms.every((t) => all.includes(t))) return null
      const points =
        terms.reduce((a, t) => a + 5 * headline.includes(t), 0) +
        10 * headline.includes(q) +
        4 * text.includes(q) +
        3 * url.startsWith("chapters/") +
        4 * !section +
        9 * (q === scope.toLowerCase())
      const first = text.indexOf(q)
      const offset = first > 50 ? first - 45 : 0
      const excerpt =
        (offset ? "…" : "") +
        body.slice(offset, offset + 125).trim() +
        (body.length > offset + 125 ? "…" : "")
      return { url, title, section, excerpt, scope, points }
    })
    .filter(Boolean)
    .sort((a, b) => b.points - a.points)
  for (const row of ranked.slice(0, 24)) {
    const item = el("a", "")
    item.href = root + row.url
    item.onclick = () => dialog.close()
    item.append(
      el("small", row.scope + (row.section ? " · " + row.title : "")),
      el("strong", row.section || row.title),
    )
    if (row.excerpt) item.append(el("span", row.excerpt))
    matches.append(item)
  }
  if (!ranked.length)
    matches.append(el("p", "No match. Try a shorter phrase or an acronym."))
  matches.scrollTop = 0
}
open.hidden = false
open.onclick = async () => {
  dialog.showModal()
  input.focus()
  input.select()
  if (!data) {
    matches.replaceChildren(el("p", "Loading the index…"))
    try {
      if (location.protocol === "file:") {
        await new Promise((resolve, reject) => {
          const script = document.createElement("script")
          script.src = root + "search-file.js"
          script.onload = resolve
          script.onerror = reject
          document.head.append(script)
        })
        data = window.insideInferenceIndex
      } else {
        const r = await fetch(root + "search.json")
        if (!r.ok) throw Error()
        data = await r.json()
      }
      if (!Array.isArray(data)) throw Error()
    } catch {
      matches.replaceChildren(
        el(
          "p",
          "Could not load search. Open the chapter list or try again online.",
        ),
      )
      return
    }
  }
  results()
}
input.oninput = results
dialog.addEventListener("click", (event) => {
  if (event.target === dialog) dialog.close()
})
document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault()
    if (dialog.open) dialog.close()
    else open.click()
  } else if (dialog.open) {
    const items = [input, ...matches.querySelectorAll("a")]
    const i = items.indexOf(document.activeElement)
    if (event.key === "Enter" && i === 0) {
      event.preventDefault()
      items[1]?.click()
    }
    if (i >= 0 && ["ArrowUp", "ArrowDown"].includes(event.key)) {
      event.preventDefault()
      items[
        (i + (event.key === "ArrowUp" ? items.length - 1 : 1)) % items.length
      ].focus()
    }
  }
})
