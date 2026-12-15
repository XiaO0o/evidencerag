// The web page of EvidenceRAG: find a paper, ask about it, read the answer and what it
// cites; in English or French, light or dark. It talks only to this server's JSON API.
// Every text from a paper or an answer is inserted as text (textContent), never as HTML.
// The page's own words come from strings.js, in the language chosen.

"use strict";

const STRINGS = window.EVIDENCERAG_STRINGS;
const MAX_RESULTS = 8;
const MAX_QUESTION = 1000;
const OUTCOMES = {
  answered: ["answered", "ok"],
  answered_uncited: ["answeredUncited", "ok"],
  declined: ["declined", "warn"],
};
const UNUSABLE = ["unusable", "error"];
const LOCALES = { en: "en-US", fr: "fr-FR" };
const THEME_KEY = "evidencerag-theme";
const LANGUAGE_KEY = "evidencerag-lang";

const root = document.documentElement;
const state = {
  language: root.lang in STRINGS ? root.lang : "en",
  papers: [],
  papersError: null,
  health: null, // the last reply of GET /health, or {error}
  paper: null,
  paragraphs: new Map(),
  view: null, // what the reply card shows: {reply}, or {error, titleKey, hintKey}
  busy: false,
};

// Words and numbers in the language chosen

function t(key, values = {}) {
  const text = STRINGS[state.language][key] ?? STRINGS.en[key] ?? key;
  return text.replace(/\{(\w+)\}/g, (match, name) =>
    name in values ? String(values[name]) : match,
  );
}

function formatNumber(value) {
  return new Intl.NumberFormat(LOCALES[state.language]).format(value);
}

function formatMoney(value, digits) {
  return new Intl.NumberFormat(LOCALES[state.language], {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value);
}

function formatSeconds(value) {
  const number = new Intl.NumberFormat(LOCALES[state.language], {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(value);
  return `${number} s`;
}

function remember(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Storage can be refused; the choice then lasts until the page is closed.
  }
}

function remembered(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

// Building the page

function byId(id) {
  return document.getElementById(id);
}

function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined) node.textContent = options.text;
  for (const [name, value] of Object.entries(options.attrs || {})) {
    node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function describe(detail) {
  if (Array.isArray(detail)) return detail.map((item) => item.msg).join("; ");
  return String(detail);
}

async function api(path, options) {
  const response = await fetch(path, options);
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const detail = body && body.detail !== undefined ? body.detail : response.statusText;
    throw new ApiError(response.status, describe(detail));
  }
  return body;
}

// The bar at the top: the server, the language, the appearance

async function loadHealth() {
  try {
    state.health = await api("/health");
  } catch (error) {
    state.health = { error };
  }
  renderHealth();
}

function renderHealth() {
  const health = state.health;
  if (!health) return;
  const status = byId("status");
  if (health.error) {
    status.className = "status down";
    byId("status-text").textContent = t(
      health.error.status === 503 ? "databaseDown" : "serverDown",
    );
    return;
  }
  status.className = `status ${health.offline ? "offline" : "online"}`;
  byId("status-text").textContent = health.offline
    ? t("offline")
    : t("online", {
        spent: formatMoney(health.spent_usd, 2),
        budget: formatMoney(health.budget_usd, 2),
      });
  byId("footer").textContent = t("footer", {
    papers: formatNumber(health.papers),
    experiment: health.experiment,
  });
}

function setLanguage(language) {
  if (!(language in STRINGS)) return;
  state.language = language;
  root.lang = language;
  remember(LANGUAGE_KEY, language);
  renderAll();
}

function theme() {
  return root.dataset.theme === "dark" ? "dark" : "light";
}

function renderTheme() {
  const label = t(theme() === "dark" ? "toLight" : "toDark");
  byId("theme").setAttribute("aria-label", label);
  byId("theme").title = label;
}

function toggleTheme() {
  root.dataset.theme = theme() === "dark" ? "light" : "dark";
  remember(THEME_KEY, root.dataset.theme);
  renderTheme();
}

// Finding a paper

async function loadPapers() {
  try {
    state.papers = await api("/papers");
    state.papersError = null;
  } catch (error) {
    state.papers = [];
    state.papersError = error;
  }
  renderSearchPlaceholder();
}

function renderSearchPlaceholder() {
  const search = byId("search");
  if (state.papersError) {
    search.placeholder = t("papersFailed", { message: state.papersError.message });
  } else if (state.papers.length > 0) {
    search.placeholder = t("searchCount", { papers: formatNumber(state.papers.length) });
  } else {
    search.placeholder = t("searchPapers");
  }
}

function matches(query) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  const found = [];
  for (const paper of state.papers) {
    const id = paper.paper_id.toLowerCase();
    const title = paper.title.toLowerCase();
    if (words.length === 1 && id.startsWith(words[0])) {
      found.push([0, paper]);
    } else if (words.every((word) => title.includes(word) || id.includes(word))) {
      found.push([title.startsWith(words[0]) ? 1 : 2, paper]);
    }
  }
  found.sort((a, b) => a[0] - b[0] || a[1].title.localeCompare(b[1].title));
  return found.slice(0, MAX_RESULTS).map(([, paper]) => paper);
}

function paperLine(paper) {
  const parts = [paper.paper_id, t(paper.split)];
  if (paper.questions === 1) parts.push(t("questionsOne"));
  if (paper.questions > 1) {
    parts.push(t("questionsMany", { count: formatNumber(paper.questions) }));
  }
  return parts.join(" · ");
}

function showResults() {
  const list = byId("results");
  const query = byId("search").value;
  list.replaceChildren();
  if (!query.trim()) {
    list.hidden = true;
    return;
  }
  const found = matches(query);
  if (found.length === 0) {
    list.append(el("li", { className: "empty", text: t("noMatch") }));
  }
  for (const paper of found) {
    const button = el("button", { attrs: { type: "button" } }, [
      el("span", { className: "title", text: paper.title, attrs: { lang: "en" } }),
      el("span", { className: "meta", text: paperLine(paper) }),
    ]);
    button.addEventListener("click", () => choose(paper.paper_id));
    list.append(el("li", {}, [button]));
  }
  list.hidden = false;
}

function choose(paperId) {
  byId("results").hidden = true;
  byId("search").value = "";
  if (decodeURIComponent(location.hash.slice(1)) === paperId) {
    openPaper(paperId);
  } else {
    location.hash = encodeURIComponent(paperId);
  }
}

function resultButtons() {
  return [...byId("results").querySelectorAll("button")];
}

// The paper

async function openPaper(paperId) {
  let paper;
  try {
    paper = await api(`/papers/${encodeURIComponent(paperId)}`);
  } catch (error) {
    state.paper = null;
    byId("paper").hidden = true;
    document.title = "EvidenceRAG";
    showError(error, error.status === 404 ? "error404" : "paperFailed");
    return;
  }
  state.paper = paper;
  state.paragraphs = new Map(paper.paragraphs.map((p) => [p.paragraph_id, p]));
  state.view = null;
  byId("question").value = "";
  renderPaper();
  renderCounter();
  renderView();
  byId("paper").hidden = false;
  document.title = `${paper.title} · EvidenceRAG`;
  byId("paper").scrollIntoView({ behavior: "smooth", block: "start" });
}

function openFromHash() {
  const paperId = decodeURIComponent(location.hash.slice(1));
  if (paperId) openPaper(paperId);
}

function exampleChip(example) {
  const chip = el("button", {
    className: "chip",
    text: example.question,
    attrs: { type: "button" },
  });
  chip.disabled = state.busy;
  // The question is sent exactly as QASPER has it: a space more or less would make
  // another request, whose answer is not stored.
  chip.addEventListener("click", () => {
    byId("question").value = example.question;
    renderCounter();
    ask(example.question);
  });
  return chip;
}

function renderPaper() {
  const paper = state.paper;
  if (!paper) return;
  byId("paper-meta").textContent = `${paper.paper_id} · ${t(paper.split)}`;
  byId("paper-title").textContent = paper.title;
  byId("paper-abstract").textContent = paper.abstract || "";
  byId("paper-abstract").hidden = !paper.abstract;
  byId("examples").replaceChildren(...paper.questions.map(exampleChip));
  byId("examples-block").hidden = paper.questions.length === 0;
  byId("dev-note").hidden = paper.questions.length > 0;
}

// Asking

function renderCounter() {
  const used = byId("question").value.length;
  byId("counter").textContent = `${formatNumber(used)} / ${formatNumber(MAX_QUESTION)}`;
}

function setBusy(busy) {
  state.busy = busy;
  const button = byId("ask-button");
  button.disabled = busy;
  button.textContent = t(busy ? "asking" : "ask");
  for (const chip of byId("examples").children) chip.disabled = busy;
}

async function ask(question = byId("question").value) {
  if (!state.paper || !question.trim() || state.busy) return;
  setBusy(true);
  try {
    const reply = await api("/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ paper_id: state.paper.paper_id, question }),
    });
    state.view = { reply };
    renderView();
    byId("reply").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    const offline = error.status === 503 && error.message.includes("offline");
    showError(error, null, offline ? "offlineHint" : null);
  } finally {
    setBusy(false);
    loadHealth();
  }
}

// The reply

function outcomeLine(text, tone) {
  return el("p", { className: `outcome ${tone}` }, [
    el("span", { className: "dot", attrs: { "aria-hidden": "true" } }),
    el("span", { text }),
  ]);
}

function paragraphItem(paragraph) {
  return el("li", { className: "citation" }, [
    el("p", { className: "section" }, [
      el("span", { text: paragraph.section || t("noSection") }),
      el("span", { className: "id", text: paragraph.paragraph_id }),
    ]),
    el("p", { text: paragraph.text, attrs: { lang: "en" } }),
  ]);
}

function replyParts(reply) {
  const [labelKey, tone] = OUTCOMES[reply.outcome] || UNUSABLE;
  const parts = [outcomeLine(t(labelKey), tone)];
  if (reply.answer !== null) {
    parts.push(el("p", { className: "answer", text: reply.answer, attrs: { lang: "en" } }));
  }
  const count = reply.citations.length;
  if (count > 0) {
    parts.push(
      el("h3", {
        text: count === 1 ? t("citedOne") : t("citedMany", { count: formatNumber(count) }),
      }),
      el("ol", { className: "citations" }, reply.citations.map(paragraphItem)),
    );
  }
  const given = reply.context.map(
    (id) => state.paragraphs.get(id) || { paragraph_id: id, section: null, text: "" },
  );
  parts.push(
    el("details", { className: "given" }, [
      el("summary", { text: t("given", { count: formatNumber(given.length) }) }),
      el("ol", { className: "citations" }, given.map(paragraphItem)),
    ]),
    el("p", {
      className: "meta",
      text: [
        t(reply.stored ? "storedAnswer" : "newAnswer"),
        formatMoney(reply.cost_usd, 4),
        t("retrieval", { seconds: formatSeconds(reply.retrieval_seconds) }),
        t("answering", { seconds: formatSeconds(reply.answer_seconds) }),
      ].join(" · "),
    }),
  );
  return parts;
}

function errorParts(view) {
  const parts = [
    outcomeLine(t(view.titleKey), "error"),
    el("p", { className: "detail", text: t("serverDetail", { detail: view.error.message }) }),
  ];
  if (view.hintKey) parts.push(el("p", { className: "note", text: t(view.hintKey) }));
  return parts;
}

function showError(error, titleKey = null, hintKey = null) {
  const known = `error${error.status}` in STRINGS.en;
  state.view = {
    error: { status: error.status, message: error.message },
    titleKey: titleKey || (known ? `error${error.status}` : "notAnswered"),
    hintKey,
  };
  renderView();
}

function renderView() {
  const box = byId("reply");
  const view = state.view;
  if (!view) {
    box.hidden = true;
    return;
  }
  const open = box.querySelector("details")?.open === true;
  box.replaceChildren(...(view.reply ? replyParts(view.reply) : errorParts(view)));
  const details = box.querySelector("details");
  if (details) details.open = open;
  box.hidden = false;
}

// Everything in the language chosen

function renderAll() {
  for (const node of document.querySelectorAll("[data-i18n]")) {
    node.textContent = t(node.dataset.i18n);
  }
  for (const node of document.querySelectorAll("[data-i18n-placeholder]")) {
    node.placeholder = t(node.dataset.i18nPlaceholder);
  }
  for (const node of document.querySelectorAll("[data-i18n-label]")) {
    node.setAttribute("aria-label", t(node.dataset.i18nLabel));
  }
  for (const button of document.querySelectorAll("[data-language]")) {
    button.setAttribute("aria-pressed", String(button.dataset.language === state.language));
  }
  renderTheme();
  renderHealth();
  renderSearchPlaceholder();
  if (!byId("results").hidden) showResults();
  renderPaper();
  renderCounter();
  renderView();
  setBusy(state.busy);
}

// Wiring

byId("search").addEventListener("input", showResults);
byId("search").addEventListener("keydown", (event) => {
  const buttons = resultButtons();
  if (event.key === "ArrowDown" && buttons.length > 0) {
    event.preventDefault();
    buttons[0].focus();
  } else if (event.key === "Enter" && buttons.length > 0) {
    event.preventDefault();
    buttons[0].click();
  } else if (event.key === "Escape") {
    byId("results").hidden = true;
  }
});
byId("results").addEventListener("keydown", (event) => {
  const buttons = resultButtons();
  const at = buttons.indexOf(document.activeElement);
  if (event.key === "ArrowDown") {
    event.preventDefault();
    buttons[Math.min(at + 1, buttons.length - 1)].focus();
  } else if (event.key === "ArrowUp") {
    event.preventDefault();
    if (at <= 0) byId("search").focus();
    else buttons[at - 1].focus();
  } else if (event.key === "Escape") {
    byId("results").hidden = true;
    byId("search").focus();
  }
});
document.addEventListener("click", (event) => {
  if (!event.target.closest(".search")) byId("results").hidden = true;
});

byId("question").addEventListener("input", renderCounter);
byId("question").addEventListener("keydown", (event) => {
  // Enter asks; Shift+Enter starts a new line. Not while an input method composes.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId("ask").requestSubmit();
  }
});
byId("ask").addEventListener("submit", (event) => {
  event.preventDefault();
  ask();
});

for (const button of document.querySelectorAll("[data-language]")) {
  button.addEventListener("click", () => setLanguage(button.dataset.language));
}
byId("theme").addEventListener("click", toggleTheme);
// The system's appearance is followed until one is chosen here.
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (event) => {
  if (remembered(THEME_KEY)) return;
  root.dataset.theme = event.matches ? "dark" : "light";
  renderTheme();
});

window.addEventListener("hashchange", openFromHash);

renderAll();
loadHealth();
loadPapers().then(openFromHash);
