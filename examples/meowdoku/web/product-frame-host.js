// Inline on the first-party page under its hash-pinned script policy.
(() => {
  const frame = document.querySelector("iframe[data-product-origin]");
  if (!frame || new URL(frame.src).origin !== frame.dataset.productOrigin ||
      !frame.sandbox.contains("allow-scripts") || frame.sandbox.contains("allow-same-origin")) return;
  let scheduled = false, height = 0;
  window.addEventListener("message", event => {
    // A sandboxed document has an opaque origin. The host also pins frame-src to the product host.
    if (event.source !== frame.contentWindow || event.origin !== "null") return;
    const data = event.data;
    if (!data || typeof data !== "object" || data.type !== "meowdoku.page.v1/frame") return;
    const keys = Object.keys(data);
    if (data.event === "ready" && keys.length === 2) {
      frame.dataset.productReady = "true";
      frame.setAttribute("aria-busy", "false");
    } else if (data.event === "size" && keys.length === 3 && keys.includes("height") &&
               frame.dataset.fit === "content" && Number.isSafeInteger(data.height) && data.height > 0) {
      height = Math.max(240, Math.min(960, data.height));
      if (!scheduled) {
        scheduled = true;
        requestAnimationFrame(() => {
          frame.style.height = height + "px";
          scheduled = false;
        });
      }
    }
  });
})();
