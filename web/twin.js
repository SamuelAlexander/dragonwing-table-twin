// Draws the table's state as a flat, top-down picture. One function, no libraries.
// Table units are millimeters, x right, y up from the table's center; SVG's y runs down, so y flips.
// scripts/app/picture.py makes the state it draws. looks/look.html uses an older, smaller one.
const SUIT = {
  S: "M0-10C3-5 9-2 9 3 9 7 4 8 1.4 5.2 1.6 8 2.6 9.4 4 10H-4C-2.6 9.4-1.6 8-1.4 5.2-4 8-9 7-9 3-9-2-3-5 0-10Z",
  H: "M0 10C-3 5-9 1-9-4-9-8-3-10 0-5 3-10 9-8 9-4 9 1 3 5 0 10Z",
  D: "M0-10L7.4 0 0 10-7.4 0Z",
  C: "M0-10A4.5 4.5 0 0 1 3.6-2.8 4.5 4.5 0 1 1 1.2 4.6C1.4 7.6 2.4 9.3 4 10H-4C-2.4 9.3-1.4 7.6-1.2 4.6A4.5 4.5 0 1 1-3.6-2.8 4.5 4.5 0 0 1 0-10Z",
};
const CHIP = {
  red: ["#B8582C", "#F2F4EE"], green: ["#2F7A5B", "#F2F4EE"], black: ["#0D1715", "#ACBEB9"],
};
const VALUE = { red: 5, green: 25, black: 100 };
export const el = (n, a = {}, kids = []) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", n);
  for (const [k, v] of Object.entries(a)) e.setAttribute(k, v);
  for (const c of [].concat(kids)) e.append(c);
  return e;
};
export const text = (x, y, s, size, weight = 600, fill = "var(--text)", anchor = "middle") =>
  el("text", { x, y, "font-size": size, "font-weight": weight, fill, "text-anchor": anchor }, [s]);

function card(c) {
  const g = el("g", { transform: `translate(${c.x} ${-c.y}) rotate(${c.rot || 0})` });
  if (c.face === "back") {
    g.append(el("rect", { x: -31.5, y: -44, width: 63, height: 88, rx: 4, fill: "#224A44", stroke: "#ACBEB9", "stroke-width": 1.4 }));
    g.append(el("path", { d: "M-22-33H22V33H-22Z", fill: "none", stroke: "#6F908A", "stroke-width": 1.2 }));
    return g;
  }
  const rank = c.face.slice(0, -1), suit = c.face.slice(-1);
  const ink = suit === "H" || suit === "D" ? "#A8521C" : "#172825";
  const warn = c.unsure;
  g.append(el("rect", { x: -31.5, y: -44, width: 63, height: 88, rx: 4, fill: warn ? "#C4CEC7" : "#F2F4EE" }));
  g.append(text(-28, -17, rank, 27, 800, ink, "start"));          // rank over suit at the left edge:
  g.append(el("path", { d: SUIT[suit], fill: ink, transform: "translate(-18 -1) scale(0.95)" })); // still seen when covered
  g.append(el("path", { d: SUIT[suit], fill: ink, transform: "translate(13 22) scale(1.35)" }));
  if (warn) g.append(el("rect", { x: -31.5, y: -44, width: 63, height: 88, rx: 4, fill: "none", stroke: "#FACA34", "stroke-width": 3 }));
  if (c.alert) g.append(el("rect", { x: -34, y: -46.5, width: 68, height: 93, rx: 5, fill: "none", stroke: "#F0343A", "stroke-width": 5 }));
  return g;
}

function stack(s) {
  const g = el("g", { transform: `translate(${s.x} ${-s.y})`, opacity: s.unsure ? 0.45 : 1 });
  s.chips.forEach((c, i) => {               // late: how many on top, or their places from the bottom
    const late = Array.isArray(s.late) ? s.late.includes(i) : s.late && i >= s.chips.length - s.late;
    const y = -i * 8;
    g.append(el("circle", { cx: 0, cy: y + 2.5, r: 19.6, fill: "#0D1715", opacity: 0.55 }));
    g.append(el("circle", { cx: 0, cy: y, r: 19.6, fill: CHIP[c][0], stroke: late ? "#F0343A" : "#0D1715", "stroke-width": late ? 4 : 1 }));
    g.append(el("circle", { cx: 0, cy: y, r: 15.6, fill: "none", stroke: CHIP[c][1], "stroke-width": 4.6, "stroke-dasharray": "8.17 8.17", opacity: 0.92 }));
    g.append(el("circle", { cx: 0, cy: y, r: 11.6, fill: CHIP[c][0] }));
    if (i === s.chips.length - 1) g.append(text(0, y + 4.6, String(VALUE[c]), 13, 800, "#F2F4EE"));
  });
  return g;
}

const circle = (x, y, alert) =>
  el("circle", { cx: x, cy: -y, r: 40, fill: "none", stroke: alert ? "#F0343A" : "#6F908A", "stroke-width": alert ? 5 : 2 });

// A hand's total, right of its cards. "Not sure" is calm: a quieter number and two words.
function total(h) {
  if (h.total == null || h.cards_right == null) return [];
  const under = h.unsure ? "not sure" : h.result;
  return [text(h.cards_right, -h.cards_y + 11, h.total, 36, 800, h.unsure ? "var(--text-2)" : "var(--text)", "start"),
    ...(under ? [text(h.cards_right + 1, -h.cards_y + 35, under, 20, 600, "var(--text-2)", "start")] : [])];
}

// The amounts above a spot's two circles: what is bet, and what it should be paid.
function amounts(s, stacks) {
  const out = [], y = -s.y - 66;
  const paid = stacks.find((k) => k.kind === "payout" && k.spot === s.number);
  if (s.bet_unsure) {
    out.push(text(s.x, y, "not sure", 20, 600, "var(--text-2)"));
    if (!stacks.some((k) => k.kind === "bet" && k.spot === s.number))         // chips, but never read
      out.push(el("circle", { cx: s.x, cy: -s.y, r: 19.6, fill: "none", stroke: "var(--text-2)", "stroke-width": 2.5, "stroke-dasharray": "6 5" }),
        text(s.x, -s.y + 7, "?", 20, 700, "var(--text-2)"));
  }
  else if (s.bet != null) out.push(text(s.x, y, s.bet, 26, 700, s.alert === "bet" ? "#F2F4EE" : "var(--text-2)"));
  const right = s.pays && !(paid && s.pays.includes(paid.value)) ? `pays ${s.pays.join(" or ")}` : null;
  const words = [right, paid && `paid ${paid.value}`].filter(Boolean);        // both only when they differ
  words.forEach((w, i) => {
    const [x, anchor] = w.length > 12 ? [s.px + 98, "end"] : [s.px, "middle"];
    out.push(text(x, y - 24 * i, w, 22, 700, i || (w !== right && !s.pays) ? "var(--text-2)" : "var(--text)", anchor));
  });
  return out;
}

export function drawTwin(svg, st, opt = {}) {
  svg.setAttribute("viewBox", "-450 -250 900 500");
  svg.replaceChildren();
  svg.append(el("rect", { x: -450, y: -250, width: 900, height: 500, fill: "#1D332E" }));
  svg.append(el("path", { d: "M-450 62H450", stroke: "#314A45", "stroke-width": 1.5, transform: "translate(0 -78)" }));
  for (const s of st.spots) {
    svg.append(circle(s.x, s.y, s.alert && s.alert !== "payout"));
    if (s.px != null) svg.append(circle(s.px, s.py, s.alert === "payout"));
  }
  for (const c of st.cards) svg.append(card(c));
  for (const s of st.stacks) svg.append(stack(s));
  for (const s of st.spots) {
    svg.append(...total(s));
    if (s.px != null) svg.append(...amounts(s, st.stacks));
    else if (s.bet != null) svg.append(text(s.x + 54, -s.y + 10, s.bet, 26, 700, s.alert ? "#F2F4EE" : "var(--text-2)", "start"));
  }
  const d = st.dealer;
  if (d.right != null) d.cards_right = d.right, d.cards_y = d.y;
  svg.append(...total(d));
  if (!opt.quiet) svg.append(text(-432, -222, "Dealer", 17, 600, "var(--text-2)", "start"));
}
