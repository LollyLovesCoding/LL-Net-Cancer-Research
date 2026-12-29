"use strict";

document.querySelectorAll(".cstl-gallery").forEach((panel) => {
  const select = panel.querySelector(".cstl-select");
  if (!select) return;
  const image = panel.querySelector(".cstl-image");
  const placeholder = panel.querySelector(".cstl-placeholder");
  const error = panel.querySelector(".cstl-error");
  const previous = panel.querySelector(".cstl-prev");
  const next = panel.querySelector(".cstl-next");
  const boxes = panel.querySelector(".cstl-boxes");
  const variant = panel.querySelector(".cstl-variant");
  const options = Array.from(select.options);
  let request = null;
  let version = 0;
  let objectUrl = null;

  async function render() {
    const currentVersion = ++version;
    if (request) request.abort();
    request = new AbortController();
    error.hidden = true;
    image.hidden = true;
    placeholder.hidden = false;
    placeholder.textContent = "Loading image…";
    const option = select.selectedOptions[0];
    previous.disabled = select.selectedIndex <= 0;
    next.disabled = select.selectedIndex >= select.options.length - 1;
    if (!option) {
      placeholder.textContent = "No images match the filters.";
      return;
    }
    for (const kind of ["bmp", "xml", "yolo"]) {
      const link = panel.querySelector(`.cstl-${kind}`);
      link.hidden = !option.dataset[kind];
      if (!link.hidden) link.href = option.dataset[kind];
      else link.removeAttribute("href");
    }
    try {
      const url = new URL(option.dataset.image, location.origin);
      url.searchParams.set("boxes", boxes && boxes.checked ? "1" : "0");
      const response = await checkedFetch(url, request.signal);
      const blob = await response.blob();
      if (currentVersion !== version) return;
      const nextUrl = URL.createObjectURL(blob);
      const preload = new Image();
      preload.src = nextUrl;
      try {
        await preload.decode();
      } catch (exc) {
        URL.revokeObjectURL(nextUrl);
        throw exc;
      }
      if (currentVersion !== version) {
        URL.revokeObjectURL(nextUrl);
        return;
      }
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = nextUrl;
      image.src = objectUrl;
      image.hidden = false;
      placeholder.hidden = true;
      panel.querySelector(".cstl-info").textContent =
        `${select.selectedIndex + 1}/${select.options.length} · ${option.textContent} · 8-bit display image, not HU`;
    } catch (exc) {
      if (exc.name !== "AbortError" && currentVersion === version) {
        error.textContent = exc.message;
        error.hidden = false;
        placeholder.textContent = "Image unavailable. See error details.";
      }
    }
  }
  select.addEventListener("change", render);
  if (boxes) boxes.addEventListener("change", render);
  previous.addEventListener("click", () => { select.selectedIndex -= 1; render(); });
  next.addEventListener("click", () => { select.selectedIndex += 1; render(); });
  function filter() {
    const selected = select.value;
    select.replaceChildren(...options.filter((option) => !variant || variant.value === "all"
      || option.dataset.variant === variant.value).map((option) => option.cloneNode(true)));
    if (Array.from(select.options).some((option) => option.value === selected)) select.value = selected;
    render();
  }
  if (variant) variant.addEventListener("change", filter);
  filter();
});
