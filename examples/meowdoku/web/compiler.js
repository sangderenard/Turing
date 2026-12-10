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
  if (document.querySelector("main[data-compiled-products]")) {
    const response = await fetch(new URL("compiled-products.json", import.meta.url));
    if (!response.ok) throw new Error("The published file inventory could not be read.");
    let inventory;
    try { inventory = await response.json(); } catch { throw new Error("The published file inventory was not JSON."); }
    if (!Array.isArray(inventory)) throw new Error("The published file inventory was empty.");
    for (const file of inventory) {
      const item = document.createElement("li");
      const name = document.createElement("a");
      name.href = file.path.split("/").map(encodeURIComponent).join("/");
      name.textContent = file.path;
      item.append(name, " · " + file.kind + " · " + file.bytes.toLocaleString() + " bytes");
      byId("output-files").append(item);
    }
    byId("compiled").hidden = false;
  }
  const response = await fetch(new URL("./mathlab_wgsl_sample.json", import.meta.url));
  if (!response.ok) throw new Error("The saved shader and ABI could not be read.");
  let product;
  try { product = await response.json(); } catch { throw new Error("The saved shader and ABI were not JSON."); }
  if (!product || typeof product !== "object" || Array.isArray(product)) throw new Error("The saved shader and ABI were empty.");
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
