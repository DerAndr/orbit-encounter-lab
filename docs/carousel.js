(() => {
  const section = document.querySelector("#asteroid-carousel");
  const copy = window.carouselCopy;
  if (!section || !copy) return;

  const slides = [...section.querySelectorAll("figure")];
  const controls = section.querySelector("[data-carousel-controls]");
  const position = section.querySelector("[data-carousel-position]");
  const status = section.querySelector("[data-carousel-status]");
  let activeIndex = 0;

  function show(index) {
    activeIndex = (index + slides.length) % slides.length;
    slides.forEach((slide, i) => { slide.hidden = i !== activeIndex; });
    const language = document.documentElement.lang;
    const number = new Intl.NumberFormat(language);
    const currentCopy = copy[language] ?? copy.en;
    const label = currentCopy.position
      .replace("{current}", number.format(activeIndex + 1))
      .replace("{total}", number.format(slides.length));
    const name = slides[activeIndex].querySelector("a").textContent.trim();
    position.textContent = label;
    status.textContent = name + " · " + label;
  }

  function localize() {
    const currentCopy = copy[document.documentElement.lang] ?? copy.en;
    for (const element of section.querySelectorAll("[data-carousel-text]")) {
      element.textContent = currentCopy[element.dataset.carouselText];
    }
    show(activeIndex);
  }

  controls.querySelector('[data-carousel-text="previous"]').addEventListener("click", () => show(activeIndex - 1));
  controls.querySelector('[data-carousel-text="next"]').addEventListener("click", () => show(activeIndex + 1));
  controls.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    show(activeIndex + (event.key === "ArrowLeft" ? -1 : 1));
  });

  localize();
  section.classList.add("is-interactive");
  controls.hidden = false;
  new MutationObserver(localize).observe(document.documentElement, { attributeFilter: ["lang"] });
})();
