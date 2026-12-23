/* Feature: about and copyright. The text is in Robot_Simulator.html.   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("about", S => {
  "use strict";
  const open = () => S.$("box").showModal();
  S.ui.menu({ label: "About and copyright", order: 99, run: open });
  S.$("about2").onclick = open;
});
