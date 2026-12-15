// Applies the appearance and the language before the page is drawn, so that it does
// not flash: the ones chosen on this page before, else the system's. app.js keeps
// them up to date when they are switched.

"use strict";

(() => {
  const root = document.documentElement;
  let theme = null;
  let language = null;
  try {
    theme = localStorage.getItem("evidencerag-theme");
    language = localStorage.getItem("evidencerag-lang");
  } catch {
    // Storage can be refused; the system's appearance and language are used.
  }
  if (theme !== "light" && theme !== "dark") {
    theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  if (language !== "en" && language !== "fr") {
    language = (navigator.language || "en").toLowerCase().startsWith("fr") ? "fr" : "en";
  }
  root.dataset.theme = theme;
  root.lang = language;
})();
