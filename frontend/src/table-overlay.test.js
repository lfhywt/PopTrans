import assert from "node:assert/strict"
import test from "node:test"
import { createTableOverlay } from "./table-overlay.js"

const box = { text: "Parameter", points: [[.1, .1], [.4, .1], [.4, .25], [.1, .25]] }

function useCanvas(background = [255, 255, 255, 255]) {
  const draws = []
  const context = {
    drawImage() {}, getImageData() { return { data: background } },
    measureText(text) { return { width: text.length * 7 } },
    save() {}, beginPath() {}, clip() {}, restore() {},
    rect(...args) { draws.push(["clip", ...args]) },
    fillRect(...args) { draws.push(["clear", ...args]) },
    fillText(...args) { draws.push(["text", ...args]) },
  }
  globalThis.Image = class { naturalWidth = 300; naturalHeight = 200; async decode() {} }
  globalThis.document = { createElement: () => ({ setAttribute() {}, getContext: () => context }) }
  return draws
}

test("draws a fitting label only inside its region", async () => {
  const draws = useCanvas()
  const overlay = await createTableOverlay("image", [box], async () => ({ result: "参数" }), () => true)
  assert.equal(overlay.count, 1)
  assert.deepEqual(draws[0], ["clip", 30, 20, 90, 30])
  assert.deepEqual(draws[1], ["clear", 30, 20, 90, 30])
  assert.equal(draws[2][1], "参数")
})

test("does not clear text that cannot fit", async () => {
  const draws = useCanvas()
  const overlay = await createTableOverlay("image", [box], async () => ({ result: "x".repeat(85) }), () => true)
  assert.equal(overlay, null)
  assert.deepEqual(draws, [])
})

test("closing the popup mid-translation prevents drawing", async () => {
  const draws = useCanvas()
  let visible = true
  const overlay = await createTableOverlay("image", [box], async () => {
    visible = false
    return { result: "参数" }
  }, () => visible)
  assert.equal(overlay, null)
  assert.deepEqual(draws, [])
})

test("keeps a cell if translation loses its technical symbol", async () => {
  const draws = useCanvas()
  const label = { ...box, text: "Clock [NCLK]" }
  const overlay = await createTableOverlay("image", [label], async () => ({ result: "时钟" }), () => true)
  assert.equal(overlay, null)
  assert.deepEqual(draws, [])
})


test("progressively paints a page with more than eight labels", async () => {
  useCanvas()
  const regions = Array.from({length: 22}, (_, i) => ({...box, text: "label " + (i + 1)}))
  const counts = []
  const overlay = await createTableOverlay("image", regions,
    async (source) => ({result: "译文 " + source.split(" ")[1]}),
    () => true, (_canvas, count) => counts.push(count))
  assert.equal(overlay.count, 22)
  assert.deepEqual(counts, regions.map((_, i) => i + 1))
})

test("does not paint when a numeric value drifts", async () => {
  const draws = useCanvas()
  const overlay = await createTableOverlay("image", [{...box, text: "Period 10 ms"}],
    async () => ({result: "周期 100 ms"}), () => true)
  assert.equal(overlay, null)
  assert.deepEqual(draws, [])
})
