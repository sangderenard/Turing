import {reportProductFrame} from "./product-frame-client.js";
import {timeWgsl} from "./mathlab_wgsl_timing.js";

const byId = id => document.getElementById(id);

// First-party workspaces use their ordinary signed-in page and capability checks.
// An inventoried public product has only its own relative files.
if (location.pathname === "/compiler.html") {
  byId("workspaces").hidden = false;
  for (const link of document.querySelectorAll("a[target=workspace]")) {
    link.addEventListener("click", () => {
      byId("workspace").hidden = false;
      byId("workspace").title = link.textContent;
    });
  }
}

async function loadProduct() {
  const response = await fetch(new URL("./mathlab_wgsl_sample.json", import.meta.url));
  if (!response.ok) throw new Error("The saved shader and ABI could not be read.");
  const product = await response.json();
  byId("shader").textContent = product.shader;
  byId("abi").textContent = JSON.stringify(product.abi, null, 2);
  const run = byId("run");
  byId("status").textContent = "Ready";
  run.disabled = false;
  reportProductFrame(document.querySelector("main"));
  run.addEventListener("click", async () => {
    run.disabled = true;
    byId("status").textContent = "Running…";
    try {
      const inputs = {x: [3], y: [4]};
      const reference = {rows: 1, inputs, outputs: {r: [5]}};
      const result = await timeWgsl(product, inputs, product.abi.count, {reference});
      byId("status").textContent = result.ok
        ? result.rows + " rows · " + result.ns_per_row.toFixed(1) + " ns/row · reference error " + result.max_abs_err
        : result.reason;
    } catch (error) {
      byId("status").textContent = error.message;
    } finally { run.disabled = false; }
  });
}

loadProduct().catch(error => { byId("status").textContent = error.message; });
