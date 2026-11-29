// Exercise the first-party listener with synthetic browser event records.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
const host = readFileSync(new URL('../examples/meowdoku/web/product-frame-host.js', import.meta.url), 'utf8');
const expected = 'https://products.example';
function shell(src = expected + '/p/release/', fit = 'content', flags = ['allow-scripts']) {
  const frame = {src, dataset: {productOrigin: expected, fit}, sandbox: {contains: key => flags.includes(key)},
                 contentWindow: {}, style: {}, setAttribute() {}};
  let listener; const paint = [];
  vm.runInNewContext(host, {URL, document: {querySelector: () => frame},
    window: {addEventListener: (_, fn) => { listener = fn; }}, requestAnimationFrame: fn => paint.push(fn)});
  function send(data, source = frame.contentWindow, origin = 'null') {
    listener?.({source, origin, data});
    while (paint.length) paint.shift()();
  }
  return {frame, send};
}
const type = 'meowdoku.page.v1/frame', ready = {type, event: 'ready'};
const {frame, send} = shell();
send(ready, {}); send(ready, frame.contentWindow, expected);
send({...ready, source_page_id: 'private'}); send({type, event: 'publish'}); send(null);
assert.equal(frame.dataset.productReady, undefined);
send(ready); assert.equal(frame.dataset.productReady, 'true');
const size = height => ({type, event: 'size', height});
for (const h of [0, -4, NaN, Infinity, '400', 3.4]) send(size(h));
assert.equal(frame.style.height, undefined);
send(size(50)); assert.equal(frame.style.height, '240px');
send(size(620)); assert.equal(frame.style.height, '620px');
send(size(999999)); assert.equal(frame.style.height, '960px');
for (const fixture of [shell('https://other.example/'), shell(undefined, 'content', ['allow-scripts','allow-same-origin'])]) {
  fixture.send(ready); assert.equal(fixture.frame.dataset.productReady, undefined);
}
const full = shell(undefined, 'viewport');
full.send(size(370)); assert.equal(full.frame.style.height, undefined);
console.log('Passed product frame origin, source, message shape and bounded sizing checks');
