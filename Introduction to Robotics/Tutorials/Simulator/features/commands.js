/* Feature: the tab Commands. The text is in data/commands.js.   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("commands", S => {
  "use strict";
  const esc = S.ui.esc,
    page = S.ui.tab({ id: "help", label: "Commands", order: 90 });
  const row = ([code, text, sim]) =>
    `<tr><td><code>${esc(code).replace(/ {3}/g, "<br>")}</code></td><td>${text}${sim ? ' <span class="sim">simulator</span>' : ""}</td></tr>`;
  page.innerHTML =
    `<p>Every command also works on your laptop. Commands marked <span class="sim">simulator</span> do not exist on the real robot, because it has no map of the room.</p>` +
    window.SIM_COMMANDS.map(([title, rows]) => `<h3>${title}</h3><table>${rows.map(row).join("")}</table>`).join("");
});
