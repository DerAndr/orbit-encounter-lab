(() => {
  const selector = document.querySelector("#lang");
  const params = new URLSearchParams(location.search);
  const requested = params.get("lang");
  let language = ["en", "ru", "de"].includes(requested) ? requested : "en";
  const copies = window.wave3Copy ?? {};
  const views = {
    encounters: ["encounters"],
    methods: ["method", "apophis-clock", "sampling", "math", "flow"],
    archive: ["turnover", "wave2"],
    data: ["sources"],
    log: ["versions"],
  };
  const filenames = {
    encounters: "encounters.html",
    methods: "methods.html",
    archive: "archive.html",
    data: "data.html",
    log: "log.html",
  };
  const view = document.body.dataset.library;
  const home = !!document.querySelector(".hero");
  const fragmentView = new Map();
  const englishSource = new WeakMap();
  const titles = document.querySelector("[data-site-title]");

  function localized(node, key, readSource) {
    if (!englishSource.has(node)) englishSource.set(node, readSource());
    return copies[language]?.[key] ?? englishSource.get(node);
  }

  function localize() {
    document.documentElement.lang = language;
    for (const node of document.querySelectorAll("[data-lab-log-lang]")) {
      node.hidden = node.lang !== language;
    }
    for (const node of document.querySelectorAll("[data-wave-text]")) {
      node.textContent = localized(node, node.dataset.waveText, () => node.textContent);
    }
    for (const node of document.querySelectorAll("[data-wave-alt]")) {
      node.alt = localized(node, node.dataset.waveAlt, () => node.alt);
    }
    for (const node of document.querySelectorAll("[data-number]")) {
      const options = {maximumFractionDigits: Number(node.dataset.digits ?? 3)};
      node.textContent = new Intl.NumberFormat(language, options).format(Number(node.dataset.number));
    }
    if (titles) document.title = titles.textContent + " · Orbit Encounter Lab";
  }

  function showHome() {
    // Historic fragment URLs retain the original in-page archive.
    const overview = !location.hash || ["#main", "#results", "#milestones", "#latest"].includes(location.hash);
    for (const ids of Object.values(views)) {
      for (const id of ids) {
        const section = document.getElementById(id);
        if (section) section.hidden = overview;
      }
    }
    const compactFooter = document.querySelector("#overview-footer");
    if (compactFooter) compactFooter.hidden = !overview;
  }

  function indexFragments(source) {
    for (const [page, ids] of Object.entries(views)) {
      for (const id of ids) {
        const section = source.getElementById(id);
        if (!section) continue;
        fragmentView.set(id, page);
        for (const child of section.querySelectorAll("[id]")) fragmentView.set(child.id, page);
      }
    }
  }

  function adaptLinks(container, currentView) {
    for (const link of container.querySelectorAll('a[href^="#"]')) {
      const fragment = link.getAttribute("href");
      const page = fragmentView.get(fragment.slice(1));
      if (page && page !== currentView) link.href = filenames[page] + fragment;
    }
  }

  function enableLegacyLinks() {
    const links = document.querySelectorAll("a[data-page]");
    for (const link of links) {
      const page = link.dataset.page;
      const original = link.getAttribute("href");
      if (filenames[page] && original.startsWith("#")) link.href = filenames[page] + original;
    }
  }

  document.addEventListener("click", event => {
    const anchor = event.target.closest("a[href]");
    if (!anchor || anchor.hasAttribute("download")) return;
    const url = new URL(anchor.href);
    if (url.origin !== location.origin || url.pathname === location.pathname ||
        (!url.pathname.endsWith("/") && !url.pathname.endsWith(".html"))) return;
    url.searchParams.set("lang", language);
    anchor.href = url.href;
  }, true);

  if (selector) {
    selector.value = language;
    selector.addEventListener("change", () => {
      language = selector.value;
      const url = new URL(location.href);
      url.searchParams.set("lang", language);
      history.replaceState(null, "", url);
      localize();
    });
  }
  localize();

  if (home) {
    showHome();
    window.addEventListener("hashchange", showHome);
    enableLegacyLinks();
    if (!location.hash || ["#main", "#results", "#milestones", "#latest"].includes(location.hash)) {
      indexFragments(document);
      for (const section of document.querySelectorAll(".masthead nav, #results, #milestones")) {
        adaptLinks(section);
      }
    }
  }

  async function loadLibrary() {
    const target = document.querySelector("#library-content");
    try {
      const response = await fetch("index.html");
      if (!response.ok) throw new Error("Cannot load archived sections");
      const doc = new DOMParser().parseFromString(await response.text(), "text/html");
      indexFragments(doc);
      const fragment = document.createDocumentFragment();
      for (const id of views[view]) {
        const section = doc.getElementById(id);
        if (!section) throw new Error("Missing archived section " + id);
        fragment.append(section);
      }
      adaptLinks(fragment, view);
      target.replaceChildren(fragment);
      localize();
      for (const name of ["measurements.js?v=8", "gpu-content.js?v=8", "apophis-clock-content.js?v=9",
                          "apophis-clock.js?v=3", "app.js?v=5"]) {
        const script = document.createElement("script");
        script.src = name;
        script.async = false;
        document.head.append(script);
      }
      const hashTarget = document.getElementById(location.hash.slice(1));
      if (hashTarget) hashTarget.scrollIntoView();
    } catch (error) {
      target.querySelector("[data-library-status]").hidden = true;
      target.querySelector("[data-library-fallback]").hidden = false;
    }
  }

  if (view) loadLibrary();
})();
