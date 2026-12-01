(() => {
  "use strict";

  const oldSlideAnchors = [
    "notes", "composition-note", "affiliation", "question", "scope", "citations", "coordinates",
    "patterns", "field", "spread", "career", "validation", "outcomes", "hypothesis",
  ];

  function downloadPdf(pdf) {
    const bytes = Uint8Array.from(atob(pdf), (character) => character.charCodeAt(0));
    const url = URL.createObjectURL(new Blob([bytes], {type: "application/pdf"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "2026-12-05-연구논의-연구노트.pdf";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30_000);
  }

  function setupPrint(note, pdf) {
    let closed = [];
    window.addEventListener("beforeprint", () => {
      closed = [...note.querySelectorAll(".note-detail:not([open])")];
      for (const item of closed) item.open = true;
    });
    window.addEventListener("afterprint", () => {
      for (const item of closed) item.open = false;
      closed = [];
    });
    document.getElementById("export-notes").addEventListener("click", async () => {
      if (pdf) downloadPdf(pdf);
      else {
        const images = [...note.querySelectorAll("img")];
        for (const image of images) image.loading = "eager";
        await Promise.allSettled(images.map((image) => image.decode()));
        await document.fonts.ready;
        window.print();
      }
    });
  }

  function setupViewer(note) {
    const dialog = document.getElementById("source-viewer");
    const title = document.getElementById("source-viewer-title");
    const preview = dialog.querySelector("img");

    note.addEventListener("click", (event) => {
      const button = event.target.closest(".figure-zoom");
      if (!button) return;
      const figure = button.closest(".source-figure");
      const original = figure.querySelector("img");
      title.textContent = `Figma 슬라이드 ${figure.dataset.slideNumber}`;
      preview.alt = original.alt;
      preview.src = original.src;
      dialog.showModal();
    });
    dialog.addEventListener("close", () => preview.removeAttribute("src"));
  }

  function setupOutline(main, manuallyUnlocked) {
    const outline = main.querySelector(".outline-panel");
    const locationLabel = outline.querySelector(".outline-location");
    const links = [...outline.querySelectorAll("nav a")];
    const chapters = links.map((link) => document.getElementById(link.hash.slice(1)));
    const compact = matchMedia("(max-width: 56.25rem)");
    const header = document.querySelector(".top");
    let active = -1;
    let frame = 0;
    locationLabel.textContent = "개요";

    function highlightChapter() {
      frame = 0;
      const offset = header.offsetHeight + (compact.matches ? outline.querySelector("summary").offsetHeight : 0) + 24;
      let current = -1;
      chapters.forEach((chapter, index) => {
        if (chapter.getBoundingClientRect().top <= offset) current = index;
      });
      if (document.documentElement.scrollHeight - innerHeight - scrollY <= 2) current = chapters.length - 1;
      if (current === active) return;
      if (active >= 0) links[active].removeAttribute("aria-current");
      active = current;
      if (active >= 0) links[active].setAttribute("aria-current", "location");
      locationLabel.textContent = active >= 0 ? links[active].textContent : "개요";
    }

    function scheduleHighlight() {
      if (!frame) frame = requestAnimationFrame(highlightChapter);
    }

    function route(focus = false) {
      let id = location.hash.slice(1);
      const formerSlide = id.match(/^slide-(\d+)$/);
      if (formerSlide) {
        id = oldSlideAnchors[Number(formerSlide[1]) - 1];
        if (id) history.replaceState(null, "", "#" + id);
      }
      const target = id && document.getElementById(id);
      if (target && main.contains(target)) {
        const details = target.closest(".note-detail");
        if (details) details.open = true;
        if (focus) {
          target.tabIndex = -1;
          target.focus({preventScroll: true});
        }
        target.scrollIntoView();
      } else if (focus) {
        main.focus({preventScroll: true});
      }
      scheduleHighlight();
    }

    function matchLayout() {
      outline.open = !compact.matches;
      scheduleHighlight();
    }

    outline.addEventListener("click", (event) => {
      const link = event.target.closest("nav a");
      if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      if (compact.matches) outline.open = false;
      if (link.hash === location.hash) route(true);
    });
    window.addEventListener("hashchange", () => route(true));
    window.addEventListener("scroll", scheduleHighlight, {passive: true});
    window.addEventListener("resize", scheduleHighlight);
    compact.addEventListener("change", matchLayout);
    matchLayout();
    route(manuallyUnlocked);
  }

  function show({html, pdf}, manuallyUnlocked) {
    const main = document.getElementById("main");
    const lock = document.createElement("button");
    lock.type = "button";
    lock.className = "page-lock";
    lock.textContent = "잠그기";
    lock.addEventListener("click", window.topicNotes.lock);
    document.querySelector(".page-actions").append(lock);

    main.classList.replace("lock", "reading-main");
    main.innerHTML = html;
    const note = main.querySelector(".research-note");
    setupViewer(note);
    setupPrint(note, pdf);
    setupOutline(main, manuallyUnlocked);
  }

  window.topicNotes.unlock("content.json?v=source-note-1", show);
})();
