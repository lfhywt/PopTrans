const CJK_PATTERN = /[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]/
const CJK_LINE_HEIGHT = 1.28

function font(size) {
  return `${size}px "Segoe UI", "Microsoft YaHei UI", sans-serif`
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value))
}

// Normalize the OCR quads into axis-aligned boxes in canvas pixels.
function collectRegionBoxes(regions, width, height) {
  const boxes = []
  for (const region of regions || []) {
    const points = region?.points
    if (!Array.isArray(points) || points.length < 3) continue
    const xs = []
    const ys = []
    let valid = true
    for (const point of points) {
      const x = Number(point?.[0]) * width
      const y = Number(point?.[1]) * height
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        valid = false
        break
      }
      xs.push(x)
      ys.push(y)
    }
    if (!valid) continue
    const left = clamp(Math.min(...xs), 0, width)
    const right = clamp(Math.max(...xs), 0, width)
    const top = clamp(Math.min(...ys), 0, height)
    const bottom = clamp(Math.max(...ys), 0, height)
    if (right - left < 1 || bottom - top < 1) continue
    boxes.push({ left, right, top, bottom })
  }
  return boxes
}

// Merge OCR fragments that share a visual line so the paragraph flows the same
// way it is read in the screenshot.
function collectLineBoxes(regions, width, height) {
  const boxes = collectRegionBoxes(regions, width, height)
  if (!boxes.length) return []

  const sorted = boxes.sort(
    (a, b) => a.top + a.bottom - (b.top + b.bottom) || a.left - b.left,
  )
  const heights = sorted
    .map((box) => box.bottom - box.top)
    .sort((a, b) => a - b)
  const medianHeight = heights[Math.floor(heights.length / 2)] || 1

  const lines = []
  for (const box of sorted) {
    const center = (box.top + box.bottom) / 2
    const line = lines.find(
      (candidate) => Math.abs(candidate.center - center) <= medianHeight * 0.5,
    )
    if (line) {
      line.left = Math.min(line.left, box.left)
      line.right = Math.max(line.right, box.right)
      line.top = Math.min(line.top, box.top)
      line.bottom = Math.max(line.bottom, box.bottom)
      line.center = (line.top + line.bottom) / 2
      line.height = Math.max(line.height, box.bottom - box.top)
    } else {
      lines.push({
        left: box.left,
        right: box.right,
        top: box.top,
        bottom: box.bottom,
        center,
        height: box.bottom - box.top,
      })
    }
  }

  return lines.sort((a, b) => a.top - b.top || a.left - b.left)
}

// Split a translation into line-breaking units: CJK glyphs break anywhere,
// while Latin scripts break on word boundaries.
function tokenize(text) {
  const tokens = []
  let latin = ""
  const flushLatin = () => {
    if (latin) {
      tokens.push(latin)
      latin = ""
    }
  }

  const normalized = String(text || "")
    .replace(/\r\n?/g, "\n")
    .replace(/\s+/g, " ")
    .trim()

  for (const char of normalized) {
    if (char === " ") {
      flushLatin()
      if (tokens.length && tokens[tokens.length - 1] !== " ") tokens.push(" ")
    } else if (CJK_PATTERN.test(char)) {
      flushLatin()
      tokens.push(char)
    } else {
      latin += char
    }
  }
  flushLatin()

  while (tokens.length && tokens[tokens.length - 1] === " ") tokens.pop()
  return tokens
}

// Fill as many tokens as fit on one line of the screenshot.
function fillLine(context, tokens, start, maxWidth) {
  let index = start
  let text = ""
  while (index < tokens.length) {
    const token = tokens[index]
    if (!text && token === " ") {
      index += 1
      continue
    }
    const candidate = text + token
    if (text.trim() && context.measureText(candidate.trimEnd()).width > maxWidth) {
      break
    }
    text = candidate
    index += 1
  }
  return { text: text.trimEnd(), next: index }
}

function layoutParagraph(context, tokens, lines, scale) {
  const placements = []
  let index = 0

  for (const line of lines) {
    if (index >= tokens.length) break
    const lineHeight = Math.max(1, line.bottom - line.top)
    const fontSize = Math.max(6, lineHeight * 0.82 * scale)
    context.font = font(fontSize)
    const { text, next } = fillLine(
      context,
      tokens,
      index,
      Math.max(1, line.right - line.left),
    )
    index = next
    if (text) {
      placements.push({
        text,
        x: line.left,
        y: (line.top + line.bottom) / 2,
        fontSize,
        line,
      })
    }
  }

  return { placements, remaining: tokens.length - index, index }
}

// A translation can be longer than the source (e.g. Chinese -> English). Keep
// shrinking the text until it fits the original lines, then let the remainder
// continue below the last line as a last resort.
function layoutTranslation(context, tokens, lines) {
  let layout = null
  for (let step = 0; step <= 9; step += 1) {
    layout = layoutParagraph(context, tokens, lines, 1 - step * 0.05)
    if (layout.remaining === 0) return layout.placements
  }

  const last = lines[lines.length - 1]
  if (!last) return layout.placements

  let index = layout.index
  let y = last.bottom
  const lineHeight = Math.max(1, last.bottom - last.top)
  while (index < tokens.length) {
    const fontSize = Math.max(6, lineHeight * 0.82 * 0.55)
    context.font = font(fontSize)
    const { text, next } = fillLine(
      context,
      tokens,
      index,
      Math.max(1, last.right - last.left),
    )
    index = next
    y += fontSize * CJK_LINE_HEIGHT
    if (text) {
      layout.placements.push({ text, x: last.left, y, fontSize, line: last })
    }
  }
  return layout.placements
}

function lineBackgroundIsLight(context, line) {
  const inset = Math.min(2, Math.max(1, (line.bottom - line.top) * 0.2))
  const points = [
    [line.left + inset, line.top + inset],
    [line.right - inset, line.top + inset],
    [line.left + inset, line.bottom - inset],
    [line.right - inset, line.bottom - inset],
    [(line.left + line.right) / 2, (line.top + line.bottom) / 2],
  ]
  let luminance = 0
  for (const [x, y] of points) {
    const [red, green, blue] = context.getImageData(
      clamp(Math.round(x), 0, context.canvas.width - 1),
      clamp(Math.round(y), 0, context.canvas.height - 1),
      1,
      1,
    ).data
    luminance += red * 0.299 + green * 0.587 + blue * 0.114
  }
  return luminance / points.length > 145
}

export async function createScreenshotOverlay(imagePNG, regions, translation) {
  const image = new Image()
  image.src = `data:image/png;base64,${imagePNG}`
  await image.decode()

  const canvas = document.createElement("canvas")
  canvas.className = "screenshot-overlay"
  canvas.setAttribute("role", "img")
  canvas.setAttribute("aria-label", "截图翻译")
  canvas.width = image.naturalWidth
  canvas.height = image.naturalHeight
  const context = canvas.getContext("2d", { willReadFrequently: true })
  context.drawImage(image, 0, 0)

  const text = String(translation || "").trim()
  const lines = collectLineBoxes(regions, canvas.width, canvas.height)
  if (!text || !lines.length) return canvas

  const tokens = tokenize(text)
  if (!tokens.length) return canvas

  const placements = layoutTranslation(context, tokens, lines)
  const colors = new Map()
  for (const line of lines) colors.set(line, lineBackgroundIsLight(context, line))

  context.save()
  context.textAlign = "left"
  context.textBaseline = "middle"
  for (const placement of placements) {
    context.fillStyle = colors.get(placement.line) ? "#171624" : "#ffffff"
    context.font = font(placement.fontSize)
    context.fillText(placement.text, placement.x, placement.y)
  }
  context.restore()
  return canvas
}
