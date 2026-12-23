"use strict";
// Draws what the server computed. No recommending happens here.

const $ = (id) => document.getElementById(id);
const REPLAY = document.querySelector('meta[name="page-mode"]').content === "replay";
const ORDER = ["popular", "merged", "ranked", "final"];
const STAGES = {
  popular: { title: "1. Popular", tab: "Popular", about: "The most-rated films of the last five years. The same for everyone, minus films already rated." },
  merged: { title: "2. Candidates", tab: "Candidates", about: "Three searches are merged and the best 200 films go on. These are the first ten." },
  ranked: { title: "3. Ranked", tab: "Ranked", about: "A learned model weighs nine facts about each candidate." },
  final: { title: "4. Varied", tab: "Varied", about: "" },
};
const SEARCHES = { neighbours: "similar films", factors: "taste", popular: "popular" };
const REASONS = {
  neighbours: "Rated by the same people as their films",
  factors: "Fits their taste vector",
  recent: "Popular lately",
  all_time: "Popular over all time",
  rating: "Rated highly by everyone",
  genre_share: "In genres they rate often",
  genre_taste: "In genres they rate above their average",
  age: "Age of the film",
  year_gap: "Distance from the era they usually rate",
};
const RESULT_NAMES = {
  popular: "Popular films", neighbours: "Similar films only", factors: "Taste vector only", merged: "Merged, no learning",
  ranked: "Learned ranker", final: "Ranker plus variety",
};
let options, results, recording, person, strength, chosen, tab = "final", visible = 4, latestRequest = 0;

// ---------- data ----------
async function get(path) {
  if (REPLAY && path !== "replay.json") {
    if (!(path in recording.responses)) throw new Error("This recording does not include that person.");
    return recording.responses[path];
  }
  const response = await fetch(path);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `The server answered ${response.status}.`);
  return body;
}

async function during(work) {
  const request = ++latestRequest;
  document.body.dataset.state = "loading";
  $("problem").hidden = true;
  $("guide-next").disabled = true;
  try {
    await work(() => request === latestRequest);
    if (request !== latestRequest) return; // a newer choice replaced this one
    document.body.dataset.state = "ready";
  } catch (problem) {
    if (request !== latestRequest) return;
    document.body.dataset.state = "error";
    $("problem").textContent = `${problem.message} Choose a person again, or restart with "make demo" if this continues.`;
    $("problem").hidden = false;
  }
  $("guide-next").disabled = false;
}

const loadQuarter = (quarter) => during(async (current) => {
  const next = await get(quarter ? `api/options?quarter=${encodeURIComponent(quarter)}` : "api/options");
  if (!current()) return;
  options = next;
  strength ??= options.default_strength;
  fillControls();
  await showPerson(middlePerson(), current);
});

const loadPerson = (id) => during((current) => showPerson(id, current));

async function showPerson(id, current) {
  const next = await get(`api/person?quarter=${encodeURIComponent(options.quarter)}&user=${id}`);
  if (!current()) return;
  person = next;
  $("person").value = String(id);
  chosen = null;
  render();
}

/** The default is the person in the middle by films liked next, so it is not picked for a good result. */
function middlePerson() {
  const people = options.people.filter((p) => p.rated >= 5).sort((a, b) => a.liked_next - b.liked_next || a.id - b.id);
  return people.length ? people[Math.floor((people.length - 1) / 2)].id : options.new_person;
}

// ---------- text ----------
const count = (n) => n.toLocaleString("en-US");
const films = (n) => `${count(n)} film${n === 1 ? "" : "s"}`;
const percent = (value, digits = 0) => `${(value * 100).toFixed(digits)}%`;
const score = (value) => value.toFixed(3);
const signed = (value) => `${value < 0 ? "−" : "+"}${Math.abs(value).toFixed(3)}`;
function nth(n) {
  const tens = n % 100, one = n % 10;
  return n + (tens > 10 && tens < 14 ? "th" : ["th", "st", "nd", "rd"][one] || "th");
}
/** "Matrix, The (1999)" is how the data stores it. */
const tidy = (title) => title.replace(/^(.*), (The|A|An)(?= \()/, "$2 $1").replace(/^([^(]*), (The|A|An) \(/, "$2 $1 (");

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

// ---------- controls ----------
function fillControls() {
  $("quarter").replaceChildren(...options.quarters.map((name) => {
    const [year, q] = name.split(" Q");
    return new Option(`${["January", "April", "July", "October"][q - 1]} ${year}`, name, false, name === options.quarter);
  }));
  $("quarter").disabled = REPLAY;
  $("person").replaceChildren(
    ...options.people.map((p) => new Option(`Person ${p.id}: ${count(p.rated)} rated so far, ${p.liked_next} liked next`, p.id)),
    new Option("Someone new, with no ratings", options.new_person));
}

// ---------- the list at each stage ----------
const final = () => person.finals[person.personal ? String(strength) : "0"];
const listOf = (stage) => stage === "final" ? final().map((pick) => pick.film) : person.stages[stage] || [];
const before = (stage) => person.personal ? ORDER[ORDER.indexOf(stage) - 1] : undefined;
const hits = (stage) => listOf(stage).filter((id) => person.films[id].liked_next).length;

function render() {
  const h = person.history, next = person.next;
  $("history").textContent = person.personal || h.rated
    ? `Person ${person.id} had rated ${films(h.rated)} by then, ${count(h.liked)} of them 4 stars or more, mostly ${h.genres.join(", ").toLowerCase()}. Recent likes: ${h.recent_likes.slice(0, 4).map(tidy).join("; ") || "none"}.`
    : "This person has not rated anything yet.";
  $("answer").textContent = next.liked
    ? `In the next three months they liked ${films(next.liked)}.` + (person.personal ? ` ${next.in_candidates} of those reached the 200 candidates.` : "")
      + (next.unknown ? ` ${next.unknown} had never been rated by anyone before, so no stage could suggest ${next.unknown === 1 ? "it" : "them"}.` : "")
    : "";
  if (!person.personal) $("answer").textContent += " With fewer than 5 ratings the system does not guess at a taste. It shows the popular list and stops there.";
  $("tabs").replaceChildren(...ORDER.map((stage) => {
    const button = element("button", STAGES[stage].tab);
    button.type = "button";
    button.disabled = !person.personal && stage !== "popular";
    button.setAttribute("aria-pressed", String(stage === shownTab()));
    button.onclick = () => { tab = stage; render(); };
    return button;
  }));
  $("columns").replaceChildren(...ORDER.map(column));
  chosen ??= listOf(shownTab())[0];
  renderFilm();
}

const shownTab = () => person.personal ? tab : "popular";

function column(stage) {
  const box = element("div", undefined, "stage"), list = element("ol"), head = element("div");
  box.classList.toggle("shown", stage === shownTab());
  box.dataset.stage = stage;
  head.append(element("h2", STAGES[stage].title));
  if (!person.personal && stage !== "popular") {
    head.append(element("p", "Not run: there is no history to work from.", "about"));
    box.append(head, list);
    return box;
  }
  const found = hits(stage);
  if (stage === "final") head.append(varietyControl());
  else head.append(element("p", STAGES[stage].about, "about"));
  const waiting = ORDER.indexOf(stage) >= visible;
  if (person.next.liked && !waiting) head.append(element("p", found ? `★ ${found} of 10 liked next` : "None of these 10 liked next", found ? "star about" : "about"));
  box.classList.toggle("waiting", waiting);
  list.append(...listOf(stage).map((id, k) => {
    const item = element("li");
    item.append(row(stage, id, k));
    return item;
  }));
  box.append(head, list);
  if (before(stage)) box.lastChild.after(leftOut(stage));
  return box;
}

function varietyControl() {
  const label = element("label", undefined, "variety"), input = element("input"), value = element("output", String(strength));
  Object.assign(input, { type: "range", id: "strength", min: 0, max: options.strengths.length - 1, step: 1 });
  input.value = options.strengths.indexOf(strength);
  input.setAttribute("aria-valuetext", `Variety ${strength}`);
  input.oninput = () => {
    strength = options.strengths[input.value];
    if (!person.films[chosen]) chosen = null;
    render();
    $("strength").focus();
  };
  label.append(element("span", "Variety"), input, value);
  const box = element("div");
  box.append(element("p", "Takes points off films whose genres repeat.", "about"), label);
  return box;
}

function movement(stage, id, k) {
  const earlier = before(stage);
  if (!earlier) return "";
  const was = listOf(earlier).indexOf(id);
  if (was < 0) return `new, was ${nth(person.films[id].ranks[earlier])}`;
  if (was === k) return "same place";
  return was > k ? `▲ ${was - k}` : `▼ ${k - was}`;
}

function why(stage, id, k) {
  const film = person.films[id];
  if (stage === "popular") return film.genres.slice(0, 3).join(", ");
  if (stage === "merged") {
    const best = Object.keys(SEARCHES).sort((a, b) => film.ranks[a] - film.ranks[b]).slice(0, 2);
    return best.map((name) => `${nth(film.ranks[name])} ${SEARCHES[name]}`).join(", ");
  }
  if (stage === "ranked") {
    const [name] = Object.entries(film.reasons).sort((a, b) => b[1] - a[1])[0];
    return REASONS[name].toLowerCase();
  }
  const overlap = final()[k].overlap;
  return k === 0 ? "first pick" : overlap ? `${percent(overlap)} genre overlap` : "no genre repeated";
}

function row(stage, id, k) {
  const film = person.films[id], button = element("button", undefined, "row"), move = movement(stage, id, k);
  button.type = "button";
  button.dataset.film = id;
  button.classList.toggle("liked", film.liked_next);
  button.setAttribute("aria-pressed", String(id === chosen));
  const name = element("span", tidy(film.title), "name"), detail = element("span", undefined, "why");
  button.title = tidy(film.title);
  if (film.liked_next) detail.append(element("b", "★ liked next", "star"), ", ");
  if (move) detail.append(element("span", move, "move"), ", ");
  detail.append(why(stage, id, k));
  button.append(element("span", String(k + 1), "place"), name, detail);
  button.onclick = () => {
    chosen = id;
    document.querySelectorAll(".row").forEach((other) => other.setAttribute("aria-pressed", String(Number(other.dataset.film) === id)));
    renderFilm();
  };
  return button;
}

function leftOut(stage) {
  const now = new Set(listOf(stage)), gone = listOf(before(stage)).filter((id) => !now.has(id));
  const place = (id) => {
    if (stage === "final") return "set aside for variety";
    const rank = person.films[id].ranks[stage];
    return rank ? `now ${nth(rank)}` : "not a candidate";
  };
  return element("p", gone.length ? `Left the ten: ${gone.map((id) => `${tidy(person.films[id].title)} (${place(id)})`).join("; ")}.` : "Nothing left the ten.", "left");
}

function drawThreads() {
  const svg = $("threads"), origin = svg.getBoundingClientRect(), paths = [];
  svg.replaceChildren();
  if (!person?.personal || !origin.width) return;
  const spots = {};
  for (const stage of ORDER) {
    spots[stage] = new Map([...document.querySelectorAll(`[data-stage=${stage}] .row`)].map((node) => [Number(node.dataset.film), node.getBoundingClientRect()]));
  }
  for (const stage of ORDER.slice(1, visible)) {
    for (const [id, to] of spots[stage]) {
      const from = spots[before(stage)].get(id);
      if (!from) continue;
      const x1 = from.right - origin.left, x2 = to.left - origin.left, middle = (x1 + x2) / 2;
      const y1 = from.top + from.height / 2 - origin.top, y2 = to.top + to.height / 2 - origin.top;
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", `M${x1} ${y1}C${middle} ${y1} ${middle} ${y2} ${x2} ${y2}`);
      path.setAttribute("class", id === chosen ? "chosen" : person.films[id].liked_next ? "liked" : "");
      paths.push(path);
    }
  }
  paths.sort((a, b) => (a.getAttribute("class") === "chosen") - (b.getAttribute("class") === "chosen"));
  svg.append(...paths);
}

// ---------- one film ----------
function renderFilm() {
  const film = person.films[chosen];
  $("film-title").textContent = `Why ${tidy(film.title)}?`;
  if (!person.personal) {
    $("film-path").textContent = `It is ${nth(film.ranks.popular)} by number of ratings in the last five years. Nothing about this person was used.`;
    $("film-why").replaceChildren();
    drawThreads();
    return;
  }
  const last = listOf("final").indexOf(chosen);
  $("film-path").textContent = `${nth(film.ranks.popular)} in popular, ${nth(film.ranks.merged)} after merging, `
    + (film.ranks.ranked ? `${nth(film.ranks.ranked)} after ranking, ${last < 0 ? "not in the final ten" : `${nth(last + 1)} in the final ten`}.` : `so it missed the ${options.budget} candidates and was never ranked.`);
  const reasons = element("div"), because = element("div");
  if (film.reasons) {
    const rows = Object.entries(film.reasons).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])), widest = Math.abs(rows[0][1]) || 1;
    const grid = element("div", undefined, "reasons");
    for (const [name, value] of rows) {
      const bar = element("span", undefined, "bar"), fill = element("i"), width = `${Math.abs(value) / widest * 50}%`;
      fill.className = value < 0 ? "minus" : "";
      Object.assign(fill.style, { width, [value < 0 ? "right" : "left"]: "50%" });
      bar.append(fill);
      grid.append(element("span", REASONS[name]), bar, element("b", `${value < 0 ? "−" : "+"}${Math.abs(value).toFixed(2)}`));
    }
    const sum = rows.reduce((total, [, value]) => total + value, 0);
    reasons.append(element("p", `The ranker's score is ${sum < 0 ? "−" : "+"}${Math.abs(sum).toFixed(2)}, where 0 is the average candidate. These parts add up to it exactly:`), grid);
  } else reasons.append(element("p", "No score to explain, because the ranker never saw it."));
  because.append(element("p", film.because.length ? "Films in their history with the most viewers in common:" : "No film in their history shares viewers with it."));
  const list = element("ul");
  list.append(...film.because.map((title) => element("li", tidy(title))));
  if (film.because.length) because.append(list);
  because.append(element("p", `Genres: ${film.genres.join(", ").toLowerCase() || "none listed"}.`));
  $("film-why").replaceChildren(reasons, because);
  drawThreads();
}

// ---------- results over everyone ----------
const comparison = (first, second) => results.comparisons.find((c) => c.first === first && c.second === second);
const clear = (c) => c.difference[1] > 0 ? "better" : c.difference[2] < 0 ? "worse" : "no clear difference";

function renderResults() {
  const { test, stages, candidates, usual_split: usual, latency } = results;
  const main = comparison("ranked", "popular"), second = comparison("ranked", "merged"), merged = comparison("merged", "popular");
  const said = (c) => `${signed(c.difference[0])}, 95% interval ${signed(c.difference[1])} to ${signed(c.difference[2])}`;
  $("results-title").textContent = [main, merged].some((c) => clear(c) === "better")
    ? "A personal list beats the popular one" : "No personal list clearly beats the popular one";
  $("results-text").textContent = `Tested on ${count(test.people)} returning people over ${test.quarters} quarters, 2010 to 2018. Learned ranker against popular films: ${clear(main)} (${said(main)}). Learned ranker against the merged list, which needs no training: ${clear(second)} (${said(second)}).`;
  const top = Math.max(...Object.values(stages).map((s) => s.ndcg[2]));
  const head = element("tr");
  head.append(...["Stage", "Ranking score", "95% interval over people", "Liked films found", "Variety", "Different films shown"].map((t) => element("th", t)));
  $("scores").replaceChildren(head, ...Object.entries(RESULT_NAMES).map(([name, label]) => {
    const s = stages[name], line = element("tr"), plot = element("td", undefined, "plot"), range = element("div", undefined, "range");
    const bar = element("i"), dot = element("b");
    Object.assign(bar.style, { left: percent(s.ndcg[1] / top, 1), width: percent((s.ndcg[2] - s.ndcg[1]) / top, 1) });
    dot.style.left = percent(s.ndcg[0] / top, 1);
    range.title = `${score(s.ndcg[1])} to ${score(s.ndcg[2])}`;
    range.append(bar, dot);
    plot.append(range, element("small", `${score(s.ndcg[1])} to ${score(s.ndcg[2])}`));
    line.append(element("td", label), element("td", score(s.ndcg[0])), plot, element("td", percent(s.recall10[0], 1)), element("td", s.variety[0].toFixed(2)), element("td", count(s.distinct_films)));
    return line;
  }));
  $("results-note").textContent = `Ranking score is NDCG@10: 1 means all ten films were liked next. Liked films found is Recall@10. Every film known at the time was ranked, ${count(test.catalogue_first_and_last[0])} to ${count(test.catalogue_first_and_last[1])} of them. One request takes ${latency.milliseconds["whole pipeline"].p50.toFixed(0)} ms (median, on a laptop).`;

  const at = candidates.depths.indexOf(candidates.budget), ceiling = candidates.ceiling_known_films[0];
  $("recall-text").textContent = `A film that misses the ${candidates.budget} candidates can never be recommended. Share of liked films that got in, by search:`;
  $("recall").replaceChildren(...[...["popular", "neighbours", "factors", "merged"].map((name) => [RESULT_NAMES[name], candidates.recall[name][at][0], ""]), ["Known at the time (the limit)", ceiling, "limit"]].flatMap(([label, value, kind]) => {
    const track = element("div", undefined, `track ${kind}`), fill = element("i");
    fill.style.width = percent(value, 1);
    track.append(fill);
    return [element("span", label), track, element("b", percent(value))];
  }));
  const all = usual.everyone, same = usual.same_people_as_main_test;
  $("usual-text").textContent = `Many projects hide each person's last 20% of ratings instead of splitting by date. On this data, ${percent(all.test_ratings_in_a_training_sitting)} of those hidden ratings were made in the same sitting as training ratings. That test says the merged list beats popular films: ${said(all.over_popular.merged)}, over ${all.people} people. For the ${same.people} of them who came back in a later quarter, the same test shows ${clear(same.over_popular.merged)} (${said(same.over_popular.merged)}). The whole gain comes from the other ${all.people - same.people}.`;
}

// ---------- guided demo ----------
const EXAMPLE_QUARTER = "2018 Q2", WORSE_PERSON = 62; // the largest drop from merged to ranked in that quarter; a test checks it
const inTen = (stage) => `${hits(stage) || "none"} of these ten`;
const newcomers = (stage) => listOf(stage).filter((id) => !listOf(before(stage)).includes(id)).length;
const STEPS = [
  { who: middlePerson, show: 1, tab: "popular", at: "known", title: "Start with what is known on the day",
    text: () => `It is April 2018. Person ${person.id} has rated ${films(person.history.rated)}. We picked the person in the middle by films liked next, not a good result. The simplest list is the most-rated films: they went on to like ${inTen("popular")}.` },
  { who: middlePerson, show: 2, tab: "merged", at: "journey", title: "Find 200 candidates",
    text: () => `Two personal searches join the popular one, and the best 200 of ${count(options.films)} films go on. Of ${person.next.liked} films liked next, ${person.next.in_candidates} are in. The other ${person.next.liked - person.next.in_candidates} are lost for good.` },
  { who: middlePerson, show: 3, tab: "ranked", at: "journey", title: "Rank them",
    text: () => `${newcomers("ranked")} of the ten films are new. They liked ${inTen("ranked")}. Below, the score is split into its parts for the chosen film.` },
  { who: middlePerson, show: 4, tab: "final", at: "journey", title: "Add variety",
    text: () => `Films lose points when their genres repeat, so ${newcomers("final") || "no"} new ${newcomers("final") === 1 ? "film enters" : "films enter"} the ten. Move the variety slider to change how strongly.` },
  { who: () => WORSE_PERSON, show: 4, tab: "ranked", at: "journey", title: "Ranking can also make it worse",
    text: () => `For person ${person.id} the merged list had ${hits("merged")} films they liked next. The learned ranker kept ${hits("ranked") || "none"}. One person proves nothing either way, which is why the last step counts everyone.` },
  { who: () => options.new_person, show: 4, tab: "popular", at: "journey", title: "Someone new: no guessing",
    text: () => "With no ratings there is no taste to work from. The system says so, shows the popular list and skips the other stages." },
  { who: null, show: 4, at: "results", title: "Does any of it help on average?",
    text: () => {
      const main = comparison("ranked", "popular");
      return `Across ${count(results.test.people)} people, the learned ranker scores ${score(results.stages.ranked.ndcg[0])} and the popular list ${score(results.stages.popular.ndcg[0])}. Verdict: ${clear(main)}. The extra stages did not earn their place on this data.`;
    } },
];
let step = -1;

async function showStep(number) {
  step = number;
  const now = STEPS[step];
  document.body.classList.add("guided");
  $("guide").hidden = false;
  $("guide-count").textContent = `${REPLAY ? "Recorded replay. " : ""}Step ${step + 1} of ${STEPS.length}`;
  $("guide-title").textContent = now.title;
  $("guide-text").textContent = "Working…";
  $("guide-next").textContent = step === STEPS.length - 1 ? "Finish" : "Next";
  visible = now.show;
  if (now.tab) tab = now.tab;
  strength = options.default_strength;
  if (options.quarter !== EXAMPLE_QUARTER) await loadQuarter(EXAMPLE_QUARTER);
  if (now.who) await loadPerson(now.who());
  if (step !== number || document.body.dataset.state === "error") {
    if (step === number) $("guide-text").textContent = "This step could not load. See the message at the top, then close the demo and try again.";
    return;
  }
  $("guide-text").textContent = now.text();
  $("guide-title").focus({ preventScroll: true });
  $(now.at).scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

function closeGuide() {
  step = -1;
  visible = 4;
  $("guide").hidden = true;
  document.body.classList.remove("guided");
  if (person) render();
  $("guide-start").focus({ preventScroll: true });
}

$("guide-start").onclick = () => showStep(0);
$("guide-next").onclick = () => step === STEPS.length - 1 ? closeGuide() : showStep(step + 1);
$("guide-close").onclick = closeGuide;

// ---------- start ----------
$("quarter").onchange = (event) => loadQuarter(event.target.value);
$("person").onchange = (event) => loadPerson(event.target.value);
new ResizeObserver(drawThreads).observe($("stages"));

(async () => {
  try {
    if (REPLAY) {
      recording = await get("replay.json");
      $("replay-notice").textContent = `Recorded replay: results saved on ${recording.recorded_at.slice(0, 10)}. Nothing is being computed on this page.`;
    }
    results = await get("api/results");
    renderResults();
  } catch (problem) {
    document.body.dataset.state = "error";
    $("problem").textContent = `${problem.message} Reload the page, or restart with "make demo".`;
    $("problem").hidden = false;
    return;
  }
  await loadQuarter();
})();
