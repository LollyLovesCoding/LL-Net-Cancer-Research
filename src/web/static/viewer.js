"use strict";

async function checkedFetch(url, signal) {
  const response = await fetch(url, { signal, cache: "no-store" });
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.error || `Request failed: HTTP ${response.status}`);
  }
  return response;
}

document.querySelectorAll(".viewer").forEach((panel) => {
  const select = panel.querySelector(".series-select");
  if (!select) return;
  const find = (selector) => panel.querySelector(selector);
  const img = find(".dicom-image");
  const placeholder = find(".image-placeholder");
  const errorBox = find(".viewer-error");
  const slider = find(".slice-range");
  const number = find(".slice-number");
  const preset = find(".window-preset");
  const center = find(".window-center");
  const width = find(".window-width");
  let details = null;
  let current = 0;
  let metadataRequest = null;
  let imageRequest = null;
  let imageVersion = 0;
  let seriesVersion = 0;
  let objectUrl = null;
  let timer = null;
  const isColor = () => select.selectedOptions[0].dataset.color === "1";

  function error(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
    placeholder.textContent = "Image unavailable. See the error message.";
    placeholder.hidden = false;
    img.hidden = true;
  }

  function controls() {
    const ready = Boolean(details);
    slider.disabled = number.disabled = !ready;
    find(".slice-prev").disabled = !ready || current === 0;
    find(".slice-next").disabled = !ready || current === details.count - 1;
    const annotated = ready && details.annotated_indices.length > 0;
    find(".annotation-prev").disabled = find(".annotation-next").disabled = !annotated;
    const representativeButton = find(".representative-slice");
    if (representativeButton) {
      const available = ready && details.representative_indices.length > 0;
      representativeButton.hidden = !available;
      representativeButton.disabled = !available;
    }
  }

  async function render() {
    if (!details) return;
    const version = ++imageVersion;
    if (imageRequest) imageRequest.abort();
    imageRequest = new AbortController();
    errorBox.hidden = true;
    img.hidden = true;
    placeholder.hidden = false;
    placeholder.textContent = "Loading slice…";
    slider.value = current;
    number.value = current + 1;
    controls();
    const params = new URLSearchParams({ dataset: panel.dataset.dataset, boxes: find(".show-boxes").checked ? "1" : "0" });
    if (find(".annotation-group").value) params.set("group", find(".annotation-group").value);
    if (!isColor() && preset.value !== "auto") {
      if (!Number.isFinite(Number(center.value)) || center.value.trim() === "" ||
          !Number.isFinite(Number(width.value)) || width.value.trim() === "" ||
          Number(width.value) < 1) {
        error("Enter a valid center and a width of at least 1.");
        return;
      }
      params.set("center", center.value);
      params.set("width", width.value);
    }
    const index = current;
    const uid = select.value;
    try {
      const response = await checkedFetch(
        `/api/patients/${panel.dataset.pid}/series/${uid}/slices/${index}.png?${params}`,
        imageRequest.signal
      );
      const blob = await response.blob();
      if (version !== imageVersion) return;
      const nextUrl = URL.createObjectURL(blob);
      const preload = new Image();
      preload.src = nextUrl;
      try {
        await preload.decode();
      } catch (exc) {
        URL.revokeObjectURL(nextUrl);
        throw exc;
      }
      if (version !== imageVersion) {
        URL.revokeObjectURL(nextUrl);
        return;
      }
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = nextUrl;
      img.src = objectUrl;
      img.hidden = false;
      placeholder.hidden = true;
      const slice = details.slices[index];
      const selectedGroup = find(".annotation-group").value;
      const visibleMarks = (slice.marks || []).filter((mark) => !selectedGroup || mark.group === selectedGroup);
      const position = slice.position.length === 3
        ? `Patient coordinates [${slice.position.map((v) => v.toFixed(1)).join(", ")}] mm`
        : "No spatial coordinates";
      const units = response.headers.get("X-Pixel-Units");
      const wc = Number(response.headers.get("X-Window-Center"));
      const ww = Number(response.headers.get("X-Window-Width"));
      const color = response.headers.get("X-Display-Type") === "color";
      if (!color && preset.value === "auto") {
        center.value = wc.toFixed(2);
        width.value = ww.toFixed(2);
      }
      const metaimage = ["mha", "mhd", "nifti", "crop", "seg"].includes(details.format);
      const maskRegions = response.headers.get("X-Mask-Regions");
      find(".slice-info").textContent =
        `Slice ${index + 1} of ${details.count} · ${metaimage ? `${details.format.toUpperCase()} ${details.format === "seg" ? "frame" : "z"} index ${index} (0-based)` : `Instance ${slice.instance}`} · ${position}\n` +
        (color ? "RGB secondary capture · not HU · " : `Center ${wc.toFixed(1)} / Width ${ww.toFixed(1)} · Units ${units} · `) +
        `This slice: ${slice.boxes.length} boxes / ${visibleMarks.length} contours or points` +
        (maskRegions === null ? "\n" : ` / ${maskRegions} mask regions\n`) +
        visibleMarks.map((mark) => mark.label + (mark.excluded ? " [excluded]" : "")).join(" · ") +
        (metaimage ? `\n${details.format === "mha" ? "Source SeriesInstanceUID" : "Series / volume ID"}: ${details.uid}` : `\nSOP UID: ${slice.sop_uid}`);
    } catch (exc) {
      if (exc.name !== "AbortError" && version === imageVersion) error(exc.message);
    }
  }

  function go(index) {
    if (!details || !Number.isInteger(index)) return;
    current = Math.min(Math.max(index, 0), details.count - 1);
    slider.value = current;
    number.value = current + 1;
    ++imageVersion;
    if (imageRequest) imageRequest.abort();
    img.hidden = true;
    placeholder.hidden = false;
    placeholder.textContent = "Loading slice…";
    clearTimeout(timer);
    timer = setTimeout(render, 60);
  }

  async function loadSeries() {
    const version = ++seriesVersion;
    ++imageVersion;
    clearTimeout(timer);
    if (metadataRequest) metadataRequest.abort();
    if (imageRequest) imageRequest.abort();
    metadataRequest = new AbortController();
    details = null;
    controls();
    errorBox.hidden = true;
    img.hidden = true;
    placeholder.hidden = false;
    placeholder.textContent = "Loading series and annotations…";
    find(".slice-info").textContent = "";
    find(".ordering").textContent = "";
    find(".annotation-count").textContent = "Matching…";
    find(".annotation-warning").hidden = true;
    if (find(".representative-status")) find(".representative-status").textContent = "";
    const uid = select.value;
    preset.disabled = find(".apply-window").disabled = isColor();
    center.disabled = width.disabled = isColor() || preset.value !== "custom";
    panel.querySelectorAll(".series-metadata").forEach((item) => {
      item.hidden = item.dataset.uid !== uid;
    });
    const pageUrl = new URL(location.href);
    pageUrl.searchParams.set(panel.dataset.modality.toLowerCase(), uid);
    history.replaceState(null, "", pageUrl);
    try {
      const response = await checkedFetch(
        `/api/patients/${panel.dataset.pid}/series/${uid}?dataset=${encodeURIComponent(panel.dataset.dataset)}`, metadataRequest.signal
      );
      const result = await response.json();
      if (version !== seriesVersion) return;
      details = result;
      if (details.color !== undefined) {
        select.selectedOptions[0].dataset.color = details.color ? "1" : "0";
        preset.disabled = find(".apply-window").disabled = isColor();
        center.disabled = width.disabled = isColor() || preset.value !== "custom";
      }
      details.all_annotated_indices = details.annotated_indices;
      const groupSelect = find(".annotation-group");
      groupSelect.replaceChildren(new Option("All groups", ""));
      for (const [value, label] of Object.entries(details.annotation_groups || {})) {
        groupSelect.add(new Option(label, value));
      }
      if (details.annotation_warnings.length) {
        find(".annotation-warning").textContent = details.annotation_warnings.join("\n");
        find(".annotation-warning").hidden = false;
      }
      if (find(".representative-status")) {
        find(".representative-status").textContent = details.representative_warnings.length
          ? details.representative_warnings.join("\n")
          : (details.representative_indices.length
            ? "Representative slice matched by SOP UID. This does not indicate a tumor box or mask."
            : "No representative slice reference for this case.");
      }
      current = details.representative_indices.length ? details.representative_indices[0]
        : (details.annotated_indices.length ? details.annotated_indices[0] : Math.floor(details.count / 2));
      const observation = pageUrl.searchParams.get("observation");
      if (["mha", "mhd"].includes(details.format) && observation && details.annotation_groups[observation]) {
        groupSelect.value = observation;
        details.annotated_indices = details.slices.flatMap((slice, index) =>
          slice.marks.some((mark) => mark.group === observation) ? [index] : []);
        if (details.annotated_indices.length) current = details.annotated_indices[0];
      }
      slider.max = details.count - 1;
      number.max = details.count;
      find(".slice-count").textContent = `/ ${details.count}`;
      find(".ordering").textContent = details.ordering;
      find(".annotation-count").textContent = `${details.annotated_indices.length} annotated slices`;
      await render();
    } catch (exc) {
      if (exc.name !== "AbortError" && version === seriesVersion) {
        find(".annotation-count").textContent = "Match failed";
        error(exc.message);
      }
    }
  }

  select.addEventListener("change", loadSeries);
  if (find(".representative-slice")) {
    find(".representative-slice").addEventListener("click", () => {
      if (details && details.representative_indices.length) go(details.representative_indices[0]);
    });
  }
  slider.addEventListener("input", () => go(Number(slider.value)));
  number.addEventListener("change", () => go(Number(number.value) - 1));
  find(".slice-prev").addEventListener("click", () => go(current - 1));
  find(".slice-next").addEventListener("click", () => go(current + 1));
  find(".show-boxes").addEventListener("change", render);
  find(".annotation-group").addEventListener("change", () => {
    if (!details) return;
    const group = find(".annotation-group").value;
    if (["mha", "mhd"].includes(details.format)) {
      const pageUrl = new URL(location.href);
      if (group) pageUrl.searchParams.set("observation", group);
      else pageUrl.searchParams.delete("observation");
      history.replaceState(null, "", pageUrl);
    }
    details.annotated_indices = group
      ? details.slices.flatMap((slice, index) => (slice.marks || []).some((m) => m.group === group) ? [index] : [])
      : details.all_annotated_indices;
    if (details.annotated_indices.length && !details.annotated_indices.includes(current)) {
      current = details.annotated_indices[0];
    }
    find(".annotation-count").textContent = `${details.annotated_indices.length} annotated slices`;
    render();
  });
  find(".apply-window").addEventListener("click", render);
  preset.addEventListener("change", () => {
    const custom = preset.value === "custom";
    center.disabled = width.disabled = !custom;
    if (preset.value !== "auto" && !custom) {
      [center.value, width.value] = preset.value.split(",");
    }
    render();
  });
  for (const direction of ["prev", "next"]) {
    find(`.annotation-${direction}`).addEventListener("click", () => {
      if (!details || !details.annotated_indices.length) return;
      const indices = details.annotated_indices;
      const target = direction === "next"
        ? indices.find((v) => v > current) ?? indices[0]
        : [...indices].reverse().find((v) => v < current) ?? indices[indices.length - 1];
      go(target);
    });
  }
  find(".image-stage").addEventListener("wheel", (event) => {
    if (!details || event.deltaY === 0) return;
    event.preventDefault();
    go(current + (event.deltaY > 0 ? 1 : -1));
  }, { passive: false });
  if (preset.value !== "auto" && preset.value !== "custom") {
    [center.value, width.value] = preset.value.split(",");
  }
  loadSeries();
});
