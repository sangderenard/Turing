// Only presentation metadata leaves the frame.
export function reportProductFrame(content) {
  if (window.parent === window || !content) return;
  const type = "meowdoku.page.v1/frame";
  window.parent.postMessage({type, event: "ready"}, "*");
  let previousHeight = 0;
  const reportSize = () => {
    const height = Math.ceil(content.getBoundingClientRect().height);
    if (height > 0 && height !== previousHeight) {
      previousHeight = height;
      window.parent.postMessage({type, event: "size", height}, "*");
    }
  };
  reportSize();
  const observer = new ResizeObserver(reportSize);
  observer.observe(content);
  window.addEventListener("pagehide", () => observer.disconnect(), {once: true});
}
