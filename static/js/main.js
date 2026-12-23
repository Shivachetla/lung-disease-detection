// Live slider value labels + fill color
document.querySelectorAll("input[type=range]").forEach((slider) => {
  const output = document.querySelector(`[data-value-for="${slider.id}"]`);

  const update = () => {
    const min = Number(slider.min || 0);
    const max = Number(slider.max || 100);
    const pct = ((Number(slider.value) - min) / (max - min)) * 100;
    slider.style.setProperty("--fill", `${pct}%`);
    if (output) output.textContent = slider.value;
  };

  slider.addEventListener("input", update);
  update();
});

// Drag-and-drop image upload with preview
document.querySelectorAll(".dropzone").forEach((zone) => {
  const input = zone.querySelector("input[type=file]");
  const preview = document.querySelector(zone.dataset.previewTarget || "");

  const showPreview = (file) => {
    if (!file || !preview) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      preview.querySelector("img").src = event.target.result;
      preview.hidden = false;
      zone.querySelector(".dropzone-title").textContent = file.name;
    };
    reader.readAsDataURL(file);
  };

  input?.addEventListener("change", () => showPreview(input.files[0]));

  ["dragenter", "dragover"].forEach((eventName) => {
    zone.addEventListener(eventName, (event) => {
      event.preventDefault();
      zone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    zone.addEventListener(eventName, (event) => {
      event.preventDefault();
      zone.classList.remove("dragover");
    });
  });

  zone.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files[0];
    if (file && input) {
      input.files = event.dataTransfer.files;
      showPreview(file);
    }
  });
});
