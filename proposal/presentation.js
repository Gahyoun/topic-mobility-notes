(() => {
  "use strict";

  const pad = (number) => String(number).padStart(2, "0");
  const slideHash = (index) => `#slide-${pad(index + 1)}`;

  function node(tag, className, text) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text) item.textContent = text;
    return item;
  }

  function artwork(slide, detailed = false) {
    const image = node("img");
    image.width = 1600;
    image.height = 900;
    image.alt = detailed ? slide.alt : "";
    image.src = "data:image/png;base64," + slide.image;
    return image;
  }

  function notesSheet(page, total, title) {
    const sheet = node("article", "note-sheet");
    const header = node("header", "note-page-header");
    header.append(node("p", "", "26.12.05. 연구논의"), node("span", "", `${pad(page)} / ${pad(total)}`));
    sheet.append(header, node("h3", "", title));
    return sheet;
  }

  function noteEntry(slide, index) {
    const entry = node("section", "note-entry");
    const heading = node("h4", "", `${pad(index + 1)}  ${slide.title}`);
    if (slide.time) heading.append(node("span", "note-time", slide.time));
    const body = node("div", "note-entry-body");
    const text = node("div");
    for (const paragraph of slide.notes) text.append(node("p", "", paragraph));
    body.append(artwork(slide), text);
    entry.append(heading, body);
    return entry;
  }

  function fillNotes(target, slides, appendix) {
    const total = Math.ceil(slides.length / 2) + 1;
    for (let i = 0; i < slides.length; i += 2) {
      const sheet = notesSheet(i / 2 + 1, total, i === 0 ? slides[0].title : "슬라이드 연구노트");
      slides.slice(i, i + 2).forEach((slide, offset) => sheet.append(noteEntry(slide, i + offset)));
      target.append(sheet);
    }
    const sheet = notesSheet(total, total, "논의 후보와 참고문헌");
    const body = node("div", "notes-appendix");
    body.innerHTML = appendix;
    sheet.append(body);
    target.append(sheet);
  }

  function highlightInteraction(wrapper, slide, states) {
    const visual = node("div", "highlight-art");
    const highlight = node("div", "highlight-window");
    visual.append(artwork(slide, true), highlight);
    const panel = node("div", "highlight-body");
    const group = node("div", "highlight-controls");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", "그림에서 강조할 항목");
    const caption = node("p", "highlight-caption");
    caption.setAttribute("aria-live", "polite");
    const buttons = states.map(({label}, index) => {
      const button = node("button", "", label);
      button.type = "button";
      button.dataset.step = index;
      group.append(button);
      return button;
    });

    function choose(index) {
      const {box, text} = states[index];
      const [left, top, width, height] = box.map((value) => value + "%");
      Object.assign(highlight.style, {left, top, width, height});
      caption.textContent = text;
      buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(index === i)));
    }

    buttons.forEach((button, index) => button.addEventListener("click", () => choose(index)));
    panel.append(group, caption);
    wrapper.append(visual, panel);
    choose(0);
  }

  async function exportNotes(pdf, sheets) {
    if (!pdf) {
      const images = [...sheets.querySelectorAll("img")];
      await Promise.allSettled(images.map((image) => image.decode()));
      await document.fonts.ready;
      window.print();
      return;
    }

    const bytes = Uint8Array.from(atob(pdf), (character) => character.charCodeAt(0));
    const url = URL.createObjectURL(new Blob([bytes], {type: "application/pdf"}));
    const link = node("a");
    link.href = url;
    link.download = "2026-12-05-연구논의-연구노트.pdf";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30_000);
  }

  function show({slides, figures, appendix, pdf}, focus) {
    const get = (id) => document.getElementById(id);
    get("main").replaceWith(get("deck-layout").content.cloneNode(true));
    const main = get("main");
    const navigation = get("slide-nav");
    const slideList = navigation.querySelector("ol");
    const mobile = matchMedia("(max-width: 1023px)");
    const fullscreen = get("fullscreen");
    const player = main.querySelector(".player");
    const position = get("slide-position");
    const image = get("slide-image");
    const interaction = get("interactive-slide");
    const figureToggle = get("interactive-toggle");
    const prev = get("previous-slide");
    const next = get("next-slide");
    const notes = get("notes");
    const notesToggle = get("notes-toggle");
    const sheets = get("note-sheets");
    let active = -1;
    let cleanUp;

    const lock = node("button", "page-lock", "잠그기");
    lock.type = "button";
    lock.addEventListener("click", window.topicNotes.lock);
    document.querySelector(".page-actions").append(lock);

    const slideLinks = slides.map(({title}, index) => {
      const item = node("li");
      const link = node("a");
      link.href = slideHash(index);
      link.append(node("span", "", pad(index + 1)), title);
      item.append(link);
      slideList.append(item);
      return link;
    });

    function showInteraction(open) {
      cleanUp?.();
      cleanUp = undefined;
      interaction.replaceChildren();
      figureToggle.setAttribute("aria-pressed", String(open));
      figureToggle.textContent = open ? "원본 슬라이드 보기" : "그림 조작";
      interaction.hidden = !open;
      image.hidden = open;
      if (!open) return;

      const slide = slides[active];
      const {type, initial, states, choices} = slide.interaction;
      if (type === "highlight") {
        highlightInteraction(interaction, slide, states);
      } else {
        interaction.innerHTML = figures[type];
        const figure = interaction.querySelector("figure");
        if (type === "trajectory") {
          if (choices) {
            figure.querySelectorAll("[data-series]").forEach((option, index) => {
              option.hidden = !choices.includes(index);
            });
          }
          cleanUp = window.proposalFigures.setupTrajectory(figure, initial);
        } else {
          window.proposalFigures.setupComposition(figure);
        }
      }
    }

    function setSlide(index) {
      if (active === index) return;
      showInteraction(false);
      if (active >= 0) slideLinks[active].removeAttribute("aria-current");
      active = index;
      const slide = slides[active];
      slideLinks[active].setAttribute("aria-current", "page");
      position.replaceChildren(node("span", "", `${pad(active + 1)} / ${pad(slides.length)}`), slide.title);
      image.alt = slide.alt;
      image.src = "data:image/png;base64," + slide.image;
      prev.disabled = active === 0;
      next.disabled = active === slides.length - 1;
      figureToggle.hidden = !slide.interaction;
    }

    function setNotes(open, scroll = false) {
      if (open && !sheets.hasChildNodes()) fillNotes(sheets, slides, appendix);
      notes.hidden = !open;
      notesToggle.setAttribute("aria-expanded", String(open));
      notesToggle.textContent = open ? "A4 연구노트 접기 ↑" : "A4 연구노트 펼치기 ↓";
      const noteLink = navigation.querySelector('a[href="#notes"]');
      if (open) noteLink.setAttribute("aria-current", "location");
      else noteLink.removeAttribute("aria-current");
      if (open && scroll) {
        get("notes-title").focus({preventScroll: true});
        notes.scrollIntoView();
      }
    }

    function route() {
      if (location.hash === "#notes") {
        if (active === -1) setSlide(0);
        setNotes(true, true);
        return;
      }
      const match = location.hash.match(/^#slide-(\d+)$/);
      if (match) setSlide(Math.max(0, Math.min(slides.length - 1, Number(match[1]) - 1)));
      else if (active === -1) setSlide(0);
    }

    function go(index) {
      if (index < 0 || index >= slides.length || index === active) return;
      location.hash = slideHash(index);
    }

    prev.addEventListener("click", () => go(active - 1));
    next.addEventListener("click", () => go(active + 1));
    figureToggle.addEventListener("click", () => showInteraction(interaction.hidden));
    notesToggle.addEventListener("click", () => {
      if (notes.hidden) {
        if (location.hash !== "#notes") history.pushState(null, "", "#notes");
        setNotes(true, true);
      } else {
        setNotes(false);
        if (location.hash === "#notes") history.replaceState(null, "", slideHash(active));
      }
    });
    get("export-notes").addEventListener("click", () => exportNotes(pdf, sheets));

    fullscreen.hidden = !document.fullscreenEnabled;
    fullscreen.addEventListener("click", async () => {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await player.requestFullscreen();
    });
    document.addEventListener("fullscreenchange", () => {
      const open = document.fullscreenElement === player;
      fullscreen.setAttribute("aria-pressed", String(open));
      fullscreen.textContent = open ? "전체 화면 종료" : "전체 화면";
    });
    document.addEventListener("keydown", (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.defaultPrevented ||
          event.target.closest?.("#interactive-slide, #notes, input, select, textarea, [contenteditable]")) return;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        go(active + (event.key === "ArrowRight" ? 1 : -1));
      }
      if ((event.key === "Home" || event.key === "End") && player.contains(event.target)) {
        event.preventDefault();
        go(event.key === "Home" ? 0 : slides.length - 1);
      }
    });

    navigation.open = !mobile.matches;
    mobile.addEventListener("change", () => { navigation.open = !mobile.matches; });
    navigation.addEventListener("click", (event) => {
      const link = event.target.closest("a");
      if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      if (mobile.matches) navigation.open = false;
      if (link.hash === "#notes") {
        if (link.hash === location.hash) setNotes(true, true);
      } else {
        player.scrollIntoView();
      }
    });

    window.addEventListener("hashchange", route);
    route();
    if (focus && notes.hidden) main.focus({preventScroll: true});
  }

  window.topicNotes.unlock("content.json?v=discussion-20261205", show);
})();
