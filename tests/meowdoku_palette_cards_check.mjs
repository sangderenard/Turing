// The Color game's cards: on every screen each card is whole, inside the field, and never under another one, so a round
// can be finished (it ends only when every card has been chosen).
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";

const source = readFileSync(new URL("../examples/meowdoku/web/palette.js", import.meta.url), "utf8").replaceAll("\r\n", "\n");
const from = source.indexOf("export function cardGrid"), to = source.indexOf("\n}\n", from) + 3;
const {cardGrid} = await import("data:text/javascript," + encodeURIComponent(source.slice(from, to)));

for (const [width, height] of [[320, 480], [351, 700], [360, 560], [812, 280], [768, 940], [1880, 960]]) {
  for (let count = 1; count <= 16; ++count) {
    const g = cardGrid(count, width, height), w = 156 * g.scale, h = 116 * g.scale;
    assert.ok(g.cols * g.rows >= count, `${count} cards have places`);
    assert.ok(w + g.looseX <= g.cellW && h + g.looseY <= g.cellH, `${count} on ${width}x${height}: a card stays in its place`);
    assert.ok(Math.abs(g.cellW * g.cols - width) < 1e-6 && Math.abs(g.cellH * g.rows - height) < 1e-6);
    if (count <= 10) assert.ok(w >= 60 && h >= 44, `${count} on ${width}x${height}: large enough to tap (${w.toFixed(0)}x${h.toFixed(0)})`);
  }
}
console.log("palette cards ok");
