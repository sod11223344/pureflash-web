// Runs before the first paint: theme and direction from the last visit.
(function () {
  var theme = "system", lang = "";
  try { theme = localStorage.getItem("pf.theme") || "system"; lang = localStorage.getItem("pf.lang") || ""; } catch (e) {}
  if (theme === "system") theme = matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  if (!lang) lang = (navigator.language || "ar").startsWith("ar") ? "ar" : "en";
  var h = document.documentElement;
  h.dataset.theme = theme; h.lang = lang; h.dir = lang === "ar" ? "rtl" : "ltr";
})();
