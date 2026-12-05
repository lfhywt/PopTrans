// A table label is deliberately narrower than its cell: never paint a grid line.
const MIN_FONT_PX = 10

function getLabelBox(region, width, height) {
  const source = String(region?.text || "").trim()
  const points = region?.points
  if (!source || !Array.isArray(points) || points.length !== 4) return null
  if (points.some((point) => !Array.isArray(point) || point.length !== 2 ||
    point.some((n) => !Number.isFinite(n) || n < 0 || n > 1))) return null

  const x = points.map((point) => point[0] * width)
  const y = points.map((point) => point[1] * height)
  const left = Math.ceil(Math.min(...x))
  const top = Math.ceil(Math.min(...y))
  const right = Math.floor(Math.max(...x))
  const bottom = Math.floor(Math.max(...y))
  if (right - left < MIN_FONT_PX * 2 || bottom - top < MIN_FONT_PX + 2) return null
  return { source, left, top, width: right - left, height: bottom - top }
}

function sampleFlatBackground(context, box) {
  const { left, top, width, height } = box
  const corners = [
    [left, top], [left + width - 1, top],
    [left, top + height - 1], [left + width - 1, top + height - 1],
  ].map(([x, y]) => Array.from(context.getImageData(x, y, 1, 1).data).slice(0, 3))
  // Textures, borders and mixed colors are not safe to erase.
  if (corners.some((rgb) => rgb.some((channel, i) => Math.abs(channel - corners[0][i]) > 24))) {
    return null
  }
  return corners[0]
}

function fittedText(context, text, box) {
  const maxSize = Math.min(22, Math.floor(box.height - 2))
  const singleLineMin = Math.max(MIN_FONT_PX, Math.floor(maxSize * 0.78))
  // Prefer a slightly smaller single line for short labels, rather than
  // leaving one Chinese character on a line by itself.
  for (let size = maxSize; size >= singleLineMin; size -= 1) {
    context.font = size + 'px "Segoe UI", "Microsoft YaHei UI", sans-serif'
    if (size * 1.17 <= box.height && context.measureText(text).width <= box.width - 2) {
      return { lines: [text], lineHeight: size * 1.17, font: context.font }
    }
  }
  for (let size = maxSize; size >= MIN_FONT_PX; size -= 1) {
    context.font = size + 'px "Segoe UI", "Microsoft YaHei UI", sans-serif'
    const lines = []
    let current = ""
    // Break at word boundaries for spaced languages, but allow CJK to wrap.
    const tokens = text.match(/[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]|[^\s\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]+|\s+/gu) || []
    let tooWide = false
    for (const token of tokens) {
      if (context.measureText(current + token).width <= box.width - 2) {
        current += token
      } else {
        if (current.trim()) lines.push(current.trim())
        current = token.trimStart()
        if (context.measureText(current).width > box.width - 2) {
          tooWide = true
          break
        }
      }
    }
    if (current.trim()) lines.push(current.trim())
    const lineHeight = size * 1.17
    if (!tooWide && lines.length && lines.length * lineHeight <= box.height) {
      return { lines, lineHeight, font: context.font }
    }
  }
  return null
}

function preservesTechnicalText(source, translation) {
  const pattern = /\[[A-Z][A-Z0-9_]+\]|[A-Z][A-Z0-9]{1,}[+±−]?|\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?|[Ⅰ-Ⅻ]|(?<![A-Za-z])(?:kHz|MHz|GHz|Hz|ms|ns|µs|μs|us|clk|mA|mV|mm|cm)(?![A-Za-z])/g
  const expected = source.match(pattern) || []
  const actual = translation.match(pattern) || []
  // Compare tokens, not substrings: 10 must not match 100.
  for (const token of expected) {
    const index = actual.indexOf(token)
    if (index < 0) return false
    actual.splice(index, 1)
  }
  return true
}
function drawLabel(context, label, translated) {
  const { left, top, width, height, color } = label
  const fit = fittedText(context, translated, label)
  if (!fit) return false
  const luminance = color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114
  context.save()
  context.beginPath()
  context.rect(left, top, width, height)
  context.clip()
  context.fillStyle = "rgb(" + color.join(",") + ")"
  context.fillRect(left, top, width, height)
  context.fillStyle = luminance > 145 ? "#171624" : "#ffffff"
  context.font = fit.font
  context.textAlign = "left"
  context.textBaseline = "middle"
  const firstY = top + (height - (fit.lines.length - 1) * fit.lineHeight) / 2
  fit.lines.forEach((line, index) => context.fillText(line, left + 1, firstY + index * fit.lineHeight))
  context.restore()
  return true
}

export async function createTableOverlay(imagePNG, regions, translateLabel, isCurrent, onPaint = () => {}) {
  const image = new Image()
  image.src = "data:image/png;base64," + imagePNG
  await image.decode()
  const canvas = document.createElement("canvas")
  canvas.className = "screenshot-overlay"
  canvas.setAttribute("role", "img")
  canvas.setAttribute("aria-label", "截图分区译文")
  canvas.width = image.naturalWidth
  canvas.height = image.naturalHeight
  const context = canvas.getContext("2d", { willReadFrequently: true })
  context.drawImage(image, 0, 0)

  const cache = new Map()
  let count = 0
  for (const region of regions) {
    if (!isCurrent()) return null
    const label = getLabelBox(region, canvas.width, canvas.height)
    if (!label) continue
    label.color = sampleFlatBackground(context, label)
    if (!label.color) continue
    if (!cache.has(label.source)) {
      // One request at a time: the local model serializes inference anyway.
      try {
        cache.set(label.source, String((await translateLabel(label.source))?.result || "").trim())
      } catch {
        cache.set(label.source, "")
      }
    }
    if (!isCurrent()) return null
    const translated = cache.get(label.source)
    // Keep original values, units encoded in symbols and signal names verbatim.
    if (translated && translated !== label.source &&
        preservesTechnicalText(label.source, translated) &&
        drawLabel(context, label, translated)) {
      count += 1
      onPaint(canvas, count)
    }
  }
  return count ? { canvas, count } : null
}
