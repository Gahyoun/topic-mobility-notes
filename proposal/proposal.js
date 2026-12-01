(() => {
  "use strict";

  const canvas = document.getElementById("trajectory");
  const context = canvas.getContext("2d");
  if (!context) return;

  const plot = document.getElementById("plot");
  const controls = document.getElementById("trajectory-controls");
  const slider = document.getElementById("window");
  const output = document.getElementById("window-count");
  const play = document.getElementById("play");
  const playIcon = document.getElementById("play-icon");
  const caption = document.getElementById("trajectory-caption");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const style = getComputedStyle(canvas);
  const fieldColor = style.getPropertyValue("--field").trim();
  const authorColor = style.getPropertyValue("--author").trim();
  const gapColor = style.getPropertyValue("--gap").trim();
  const field = [[0.14, 0.23], [0.31, 0.37], [0.47, 0.37], [0.64, 0.49], [0.81, 0.56]];
  const author = [[0.14, 0.23], [0.28, 0.42], [0.43, 0.58], [0.65, 0.70], [0.79, 0.88]];
  const last = field.length - 1;
  const duration = 4400;
  let width = 0;
  let height = 0;
  let position = last;
  let displayedWindow = null;
  let frame = null;

  function updateText(value) {
    if (value === displayedWindow) return;
    displayedWindow = value;
    const count = `${value + 1} / ${last + 1}`;
    output.value = count;
    slider.setAttribute("aria-valuetext", `${count} 구간`);
    if (value === 0) {
      caption.textContent = "두 궤적이 같은 좌표에서 출발한다. 이후 같은 출발점에서 분야의 변위와 연구자의 변위를 비교한다.";
      return;
    }
    const distance = Math.hypot(author[value][0] - field[value][0], author[value][1] - field[value][1]);
    caption.textContent = `가상 구간 ${value + 1}의 점선은 분야의 이동을 기준으로 남는 변위다. 잔차 길이는 ${distance.toFixed(2)} 좌표 단위다.`;
  }

  function screen([x, y]) {
    const inset = 15;
    return [inset + x * (width - 2 * inset), height - inset - y * (height - 2 * inset)];
  }

  function line(from, to, color, thickness, dash = []) {
    context.beginPath();
    context.moveTo(...from);
    context.lineTo(...to);
    context.strokeStyle = color;
    context.lineWidth = thickness;
    context.setLineDash(dash);
    context.stroke();
    context.setLineDash([]);
  }

  function dot(point, color, radius) {
    context.beginPath();
    context.arc(...point, radius, 0, 2 * Math.PI);
    context.fillStyle = color;
    context.fill();
  }

  function drawSeries(points, color) {
    const completed = Math.floor(position);
    const next = Math.min(completed + 1, last);
    const progress = position - completed;
    const end = points[completed].map((coordinate, axis) =>
      coordinate + progress * (points[next][axis] - coordinate));
    for (let index = 1; index <= completed; index += 1) {
      line(screen(points[index - 1]), screen(points[index]), color, 2.5);
    }
    line(screen(points[completed]), screen(end), color, 2.5);
    for (let index = 0; index <= completed; index += 1) {
      dot(screen(points[index]), color, 3.3);
    }
    return screen(end);
  }

  function render() {
    if (!width || !height) return;
    context.clearRect(0, 0, width, height);
    context.lineCap = "round";
    for (let fraction = 0; fraction <= 1.01; fraction += 0.2) {
      line(screen([fraction, 0]), screen([fraction, 1]), "#dadcd2", 1);
      line(screen([0, fraction]), screen([1, fraction]), "#dadcd2", 1);
    }
    const fieldPoint = drawSeries(field, fieldColor);
    const authorPoint = drawSeries(author, authorColor);
    if (position > 0) line(fieldPoint, authorPoint, gapColor, 1.5, [4, 5]);
    dot(fieldPoint, fieldColor, 6);
    dot(authorPoint, authorColor, 6);
  }

  function seek(value) {
    position = value;
    const currentWindow = Math.round(value);
    slider.value = currentWindow;
    updateText(currentWindow);
    render();
  }

  function stop() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    play.setAttribute("aria-label", "궤적 재생");
    playIcon.textContent = "▶";
  }

  function start() {
    const offset = (position >= last ? 0 : position) / last * duration;
    const started = performance.now() - offset;
    play.setAttribute("aria-label", "궤적 일시 정지");
    playIcon.textContent = "Ⅱ";
    function step(now) {
      const value = Math.min(last, (now - started) / duration * last);
      seek(value);
      if (value >= last) stop();
      else frame = requestAnimationFrame(step);
    }
    frame = requestAnimationFrame(step);
  }

  function updateMotionPreference() {
    stop();
    play.hidden = motion.matches;
    controls.classList.toggle("manual-only", motion.matches);
    seek(motion.matches ? Math.round(position) : position);
  }

  const resize = new ResizeObserver(([entry]) => {
    ({ width, height } = entry.contentRect);
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.setTransform(scale, 0, 0, scale, 0, 0);
    render();
  });

  plot.hidden = false;
  document.getElementById("trajectory-legend").hidden = false;
  controls.hidden = false;
  resize.observe(plot);
  updateMotionPreference();
  motion.addEventListener("change", updateMotionPreference);
  slider.addEventListener("input", () => {
    stop();
    seek(slider.valueAsNumber);
  });
  play.addEventListener("click", () => {
    if (frame === null) start();
    else stop();
  });
})();
