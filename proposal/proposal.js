(() => {
  "use strict";

  function setupTrajectory(figure) {
    const canvas = figure.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    const chooser = [...figure.querySelectorAll("[data-series]")];
    const legend = [...figure.querySelectorAll("[data-key]")];
    const slider = figure.querySelector("input");
    const output = figure.querySelector("output");
    const play = figure.querySelector("#play");
    const caption = figure.querySelector("figcaption");
    const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
    const style = getComputedStyle(figure);
    const colors = Object.fromEntries(["line", "x", "y", "joint", "peer"].map(
      (name) => [name, style.getPropertyValue("--chart-" + name).trim()]));
    const last = Number(slider.max);
    const duration = 4600;
    let spread;
    let tracks;
    let width = 0;
    let height = 0;
    let time = last;
    let visibleIndex = -1;
    let frame = 0;

    const x = (index) => 16 + (width - 32) * index / last;
    const y = (value) => 8 + (height - 16) * (1 - value);

    function rule(x0, y0, x1, y1) {
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }

    function drawBand(values, center) {
      const segment = (index, sign) => {
        const whole = Math.floor(index);
        const next = Math.min(last, whole + 1);
        const base = center[whole] + sign * values[whole];
        const end = center[next] + sign * values[next];
        ctx.lineTo(x(index), y(base + (end - base) * (index - whole)));
      };
      ctx.beginPath();
      ctx.moveTo(x(0), y(center[0] + values[0]));
      for (let i = 1; i <= Math.floor(time); i += 1) segment(i, 1);
      segment(time, 1);
      segment(time, -1);
      for (let i = Math.floor(time); i >= 0; i -= 1) segment(i, -1);
      ctx.closePath();
      ctx.fillStyle = "#79a78d38";
      ctx.fill();
    }

    function drawPoint(index, value, kind) {
      const px = x(index);
      const py = y(value);
      ctx.beginPath();
      if (kind === "joint") {
        ctx.moveTo(px, py - 6);
        ctx.lineTo(px + 6, py);
        ctx.lineTo(px, py + 6);
        ctx.lineTo(px - 6, py);
        ctx.closePath();
      } else if (kind === "y") {
        ctx.rect(px - 3.5, py - 3.5, 7, 7);
      } else {
        ctx.arc(px, py, kind === "peer" ? 3 : 3.6, 0, Math.PI * 2);
      }
      if (kind === "peer") ctx.stroke();
      else ctx.fill();
    }

    function drawTrack({kind, values}) {
      const complete = Math.floor(time);
      ctx.strokeStyle = colors[kind];
      ctx.fillStyle = colors[kind];
      ctx.lineWidth = kind === "peer" ? 1.25 : 1.85;
      ctx.setLineDash(kind === "peer" ? [4, 5] : []);
      for (let index = 1; index <= Math.min(last, Math.ceil(time)); index += 1) {
        const before = values[index - 1];
        const after = values[index];
        if (before === null || after === null) continue;
        const fraction = Math.min(1, time - (index - 1));
        rule(x(index - 1), y(before), x(index - 1 + fraction), y(before + (after - before) * fraction));
      }
      ctx.setLineDash([]);
      for (let index = 0; index <= complete; index += 1) {
        if (values[index] !== null) drawPoint(index, values[index], kind);
      }
    }

    function render() {
      if (!ctx || !width || !height) return;
      ctx.clearRect(0, 0, width, height);
      ctx.strokeStyle = colors.line;
      ctx.lineWidth = 1;
      for (let index = 0; index <= last; index += 1) rule(x(index), 0, x(index), height);
      for (const value of [.2, .4, .6, .8]) rule(0, y(value), width, y(value));
      ctx.strokeStyle = "#7e9f90";
      ctx.setLineDash([4, 5]);
      rule(x(Math.floor(last / 2)), 0, x(Math.floor(last / 2)), height);
      ctx.setLineDash([]);
      if (spread) drawBand(spread.values, tracks[0].values);
      tracks.forEach(drawTrack);
    }

    function seek(value) {
      time = value;
      const index = Math.floor(value);
      if (visibleIndex !== index) {
        visibleIndex = index;
        slider.value = index;
        slider.setAttribute("aria-valuetext", `${last + 1}개 구간 중 ${index + 1}번째`);
        output.value = `${index + 1} / ${last + 1}`;
      }
      render();
    }

    function stop() {
      cancelAnimationFrame(frame);
      frame = 0;
      play.textContent = "재생 ▷";
    }

    function start() {
      const offset = time === last ? 0 : time / last * duration;
      const from = performance.now() - offset;
      play.textContent = "정지 Ⅱ";
      function step(now) {
        seek(Math.min(last, (now - from) * last / duration));
        if (time === last) stop();
        else frame = requestAnimationFrame(step);
      }
      frame = requestAnimationFrame(step);
    }

    function select(button) {
      stop();
      const series = JSON.parse(button.dataset.series);
      spread = series.find(({kind}) => kind === "spread");
      tracks = series.filter(({kind}) => kind !== "spread");
      for (const option of chooser) option.setAttribute("aria-pressed", String(option === button));
      for (const item of legend) item.hidden = !series.some(({kind}) => kind === item.dataset.key);
      caption.textContent = button.dataset.caption;
      seek(last);
    }

    function setMotion() {
      stop();
      play.hidden = reduceMotion.matches || !ctx;
      seek(Math.floor(time));
    }

    select(chooser[0]);
    setMotion();
    for (const option of chooser) option.addEventListener("click", () => select(option));
    slider.addEventListener("input", () => {
      stop();
      seek(slider.valueAsNumber);
    });
    play.addEventListener("click", () => frame ? stop() : start());
    reduceMotion.addEventListener("change", setMotion);

    if (ctx) {
      const resize = new ResizeObserver(([entry]) => {
        ({width, height} = entry.contentRect);
        const scale = devicePixelRatio || 1;
        canvas.width = Math.round(width * scale);
        canvas.height = Math.round(height * scale);
        ctx.setTransform(scale, 0, 0, scale, 0, 0);
        render();
      });
      resize.observe(canvas);
    }
  }

  function setupComposition(figure) {
    const controls = [...figure.querySelectorAll("[data-view]")];
    const layers = [...figure.querySelectorAll("[data-layer]")];
    const caption = figure.querySelector("figcaption");
    for (const control of controls) {
      control.addEventListener("click", () => {
        const mode = control.dataset.view;
        for (const button of controls) button.setAttribute("aria-pressed", String(button === control));
        for (const layer of layers) layer.hidden = layer.dataset.layer !== mode;
        caption.textContent = caption.dataset[mode];
      });
    }
  }

  function show({html}, focus) {
    const main = document.getElementById("main");
    const lock = document.createElement("button");
    lock.type = "button";
    lock.className = "lock-button";
    lock.textContent = "잠그기";
    lock.addEventListener("click", window.topicNotes.lock);
    document.querySelector(".header-row").append(lock);
    main.classList.remove("lock-main", "frame");
    main.innerHTML = html;
    document.title = main.querySelector("h1").innerText.replace(/\s+/g, " ").trim() + " · 연구 제안서";
    setupTrajectory(main.querySelector(".trajectory"));
    setupComposition(main.querySelector(".composition"));

    const target = document.getElementById(location.hash.slice(1));
    if (target && main.contains(target)) {
      if (focus) {
        target.tabIndex = -1;
        target.focus({preventScroll: true});
      }
      target.scrollIntoView();
    } else if (focus) {
      main.focus({preventScroll: true});
    }
  }

  window.topicNotes.unlock("content.json", show);
})();
