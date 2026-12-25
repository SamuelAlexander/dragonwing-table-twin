// The page only shows what the server decides: the camera as MJPEG, the rest as server-sent events.
import { drawTwin, el, text } from "./twin.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const TABLE = { x: -450, y: 250 };                      // the drawn table's top left corner, mm
const asked = new URLSearchParams(location.search);     // ?shape=4x3|4x5|9x16 for videos; ?still: the recorder feeds it
const [WIDE, HIGH] = { "4x3": [1440, 1080], "4x5": [1080, 1350], "9x16": [1080, 1920] }[asked.get("shape")] || [1920, 1080];
document.body.dataset.shape = asked.get("shape") || "16x9";
document.body.classList.toggle("still", asked.has("still"));
stage.style.width = `${WIDE}px`;
stage.style.height = `${HIGH}px`;

function fit() {
  const k = Math.min(innerWidth / WIDE, innerHeight / HIGH);
  stage.style.transform = `translate(${(innerWidth - WIDE * k) / 2}px, ${(innerHeight - HIGH * k) / 2}px) scale(${k})`;
}
addEventListener("resize", fit);
fit();

function say(id, words) {
  if ($(id).textContent !== (words || "")) $(id).textContent = words || "";
  $(id).hidden = !words;
}

// A red box on the object, in camera pixels. In the rewind its spot is named beside it.
function markCamera(state, on, rewind) {
  const svg = $("marks"), [w, h] = state.size;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.replaceChildren();
  if (!on) return;
  const k = w / 1920, [x, y, bw, bh] = state.alert.box;
  svg.append(el("rect", { x, y, width: bw, height: bh, fill: "none", stroke: "#F0343A", "stroke-width": (rewind ? 11 : 8) * k }));
  if (rewind) svg.append(plate(x + bw / 2, y - 14 * k, state.alert.spot, 46 * k));
}

function plate(x, foot, words, size) {
  const w = words.length * size * 0.62 + size * 0.7;
  return el("g", {}, [
    el("rect", { x: x - w / 2, y: foot - size * 1.35, width: w, height: size * 1.35, fill: "#0D1715" }),
    text(x, foot - size * 0.35, words, size, 700, "#F2F4EE")]);
}

function liveChip(state, on) {
  const chip = $("live-chip");
  chip.hidden = !on;
  if (!on) return;
  chip.textContent = state.alert.live;
  const wide = $("camera").offsetWidth, k = wide / state.size[0], [x, y, , h] = state.alert.box.map((v) => v * k);
  const top = y - 66 >= 0 ? y - 66 : y + h + 4;         // no room above: below the box
  const inset = $("table"), beside = inset.offsetTop < $("camera").offsetHeight && top < inset.offsetTop + inset.offsetHeight;
  const right = beside ? inset.offsetLeft - 12 : wide;
  chip.style.left = `${Math.max(0, Math.min(x - 4, right - chip.offsetWidth))}px`;
  chip.style.top = `${top}px`;
}

// First card, the moment, the alert, and where the rewind is, all to scale.
function timeline(alert, mode) {
  const svg = $("timeline"), { start, end, first_card, event, alert: raised } = alert.timeline;
  const wide = svg.clientWidth || 1920, foot = wide - 60;
  svg.setAttribute("viewBox", `0 0 ${wide} 160`);
  const at = (t) => 60 + (foot - 60) * Math.max(0, Math.min(1, (t - start) / (end - start)));
  const bar = (x0, x1, fill) => el("rect", { x: x0, y: 60, width: x1 - x0, height: 6, fill });
  const tick = (x, fill) => el("rect", { x: x - 2, y: 46, width: 4, height: 34, fill });
  const gap = at(raised) - at(event), close = gap < 230;
  svg.replaceChildren(bar(60, foot, "#314A45"), bar(at(event), at(raised), "#F0343A"));
  if (first_card != null) {
    svg.append(tick(at(first_card), "#ACBEB9"));
    if (at(event) - at(first_card) > 230) svg.append(text(Math.max(60, at(first_card) - 53), 111, "First card", 22, 600, "#ACBEB9", "start"));
    else svg.append(text(at(first_card), 34, "First card", 22, 600, "#ACBEB9"));
  }
  svg.append(tick(at(raised), "#ACBEB9"), tick(at(event), "#F0343A"));
  svg.append(text(at(event) + (close ? 2 : 0), 111, alert.tick, 22, 700, "#F2F4EE", close ? "end" : "middle"));
  svg.append(text(Math.min(at(raised), foot), 111, "Alert", 22, 600, "#ACBEB9", at(raised) > foot - 50 ? "end" : "middle"));
  svg.append(el("circle", { cx: at(alert.t), cy: 63, r: mode === "hold" ? 13 : 10, fill: "#F2F4EE" }));
}

// The object before and after. The side camera sees a stack that a hand hides from above.
let closeId = null;
function closeUps(alert) {
  $("close").hidden = !alert.close.length;
  stage.classList.toggle("close", alert.close.length > 0);
  if (!alert.close.length || closeId === alert.id) return;
  closeId = alert.id;
  ["before", "after"].forEach((name, i) => {
    $(name).src = `/${name}.jpg?${alert.id}`;
    $(`${name}-words`).textContent = alert.close[i];
  });
}

let drawn = "";
function show(state) {
  const { mode, alert, picture } = state;
  const rewind = mode === "rewind" || mode === "hold";
  stage.className = rewind ? "rewind" : "";
  say("camera-tag", rewind ? "Camera" : state.label);
  say("input", state.notes.join(". "));
  say("note", picture.note);
  say("question", state.question);
  $("replay").hidden = !state.can_replay || mode === "alert";
  markCamera(state, mode === "alert" || mode === "hold", rewind);
  liveChip(state, mode === "alert");
  if (rewind) {
    say("title", alert.title);
    say("sentence", alert.sentence);
    say("chip", alert.chip);
    say("pace", mode === "hold" ? "Stopped at the moment" : "Rewind at half speed");
    timeline(alert, mode);
    closeUps(alert);
  }
  const key = JSON.stringify([picture.cards, picture.stacks, picture.spots, picture.dealer, mode === "hold"]);
  if (key !== drawn) {
    drawn = key;
    drawTwin($("twin"), picture, { quiet: !rewind });
    if (mode === "hold") {
      const { kind, x, y, h } = alert.place;                // above the card, or above the amounts
      const foot = kind === "card" ? -y - h / 2 - 4 : -picture.spots[0].y - (kind === "payout" ? 110 : 90);
      $("twin").append(plate(Math.max(TABLE.x + 60, x), Math.max(foot, 32 - TABLE.y), alert.spot, 22));
    }
  }
  document.body.dataset.mode = mode;                    // last, so a screenshot script sees a finished page
}

const post = (path) => fetch(path, { method: "POST" });
$("replay").onclick = () => post("/replay");
$("back").onclick = () => post("/live");
addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  if (e.key === "r" || e.key === "R") post("/replay");
  if (e.key === "n" || e.key === "N") post("/table");
  if (e.key === "l" || e.key === "L" || e.key === "Escape") post("/live");
});

const live = !asked.has("still");
if (live) new EventSource("/events").onmessage = (e) => { window.state = JSON.parse(e.data); show(window.state); };
// The recorder's way in: one state with its own pictures, done when everything has been drawn.
window.still = async (state, camera, close) => {
  $("stream").src = camera;
  show(state);
  if (close) ["before", "after"].forEach((name, i) => { $(name).src = close[i]; });
  await Promise.all([...document.images].filter((i) => i.src).map((i) => i.decode().catch(() => 0)));
  await document.fonts.ready;
};
// The stream never ends, so it starts after the page has loaded, and again if the server restarts.
const connect = () => { $("stream").src = `/stream.mjpg?${Date.now()}`; };
if (live) $("stream").onerror = () => setTimeout(connect, 1000);
if (live) addEventListener("load", connect);
