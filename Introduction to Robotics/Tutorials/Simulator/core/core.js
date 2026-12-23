/* Robot Simulator: the core. Events, storage, files, tabs, menu. Every other script builds on this one.
   © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const S = (window.Sim = window.Sim || {}),
    $ = (S.$ = id => document.getElementById(id));
  S.params = new URLSearchParams(location.search);

  // ------------------------------------------------------------ events: parts talk to each other only through these
  const ears = {};
  S.on = (event, fn) => ((ears[event] = ears[event] || []).push(fn), fn);
  S.emit = (event, data) => {
    let answer;
    for (const fn of ears[event] || [])
      try {
        const a = fn(data);
        if (a !== undefined) answer = a;
      } catch (e) {
        console.error("Event " + event, e);
      }
    return answer;
  };

  // ------------------------------------------------------------ features: one file each, and a broken one does not stop the others
  S.features = {};
  S.feature = (id, start) => {
    S.features[id] = start;
  };
  S.startFeatures = () => {
    for (const id in S.features)
      try {
        S.features[id](S);
      } catch (e) {
        console.error("The feature " + id + " did not start", e);
      }
  };

  // ------------------------------------------------------------ storage in this browser (may be switched off)
  S.store = {
    get(key, otherwise = null) {
      try {
        const v = localStorage.getItem("jetank:" + key);
        return v === null ? otherwise : v;
      } catch (e) {
        return otherwise;
      }
    },
    set(key, value) {
      try {
        if (value === null || value === undefined) localStorage.removeItem("jetank:" + key);
        else localStorage.setItem("jetank:" + key, value);
        return true;
      } catch (e) {
        return false;
      }
    },
    json(key, otherwise) {
      try {
        return JSON.parse(S.store.get(key)) || otherwise;
      } catch (e) {
        return otherwise;
      }
    },
  };

  // ------------------------------------------------------------ files: from the web, or from the bundle when the page is opened from a folder
  S.file = async path => {
    const all = window.SIM_FILES;
    if (all) {
      const t = all[path + "#1"] ? all[path + "#1"] + all[path + "#2"] : all[path];
      if (t === undefined) throw new Error(path + " is not in the offline files");
      return t;
    }
    const r = await fetch(path, { cache: "no-cache" });
    if (!r.ok) throw new Error(path + ": " + r.status);
    return r.text();
  };
  S.download = (name, content, type) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      content instanceof Blob ? content : new Blob([content], { type: type || "text/plain" }),
    );
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  };

  // ------------------------------------------------------------ building the page
  const ui = (S.ui = {});
  ui.esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  ui.el = (tag, props = {}, ...children) => {
    const e = document.createElement(tag);
    for (const k in props)
      if (k.startsWith("on") || k in e) e[k] = props[k];
      else e.setAttribute(k, props[k]);
    e.append(...children.filter(c => c !== null && c !== undefined));
    return e;
  };
  let hintTimer;
  ui.hint = (text, seconds) => {
    clearTimeout(hintTimer);
    $("hint").hidden = !text;
    $("hint").textContent = text || "";
    if (text && seconds) hintTimer = setTimeout(() => ($("hint").hidden = true), seconds * 1000);
  };
  ui.announce = text => ($("live").textContent = text); // for screen readers

  // Tabs. {id, label, order, code: also show the editor, stay: do not leave this tab when a program runs, enter, leave}
  const tabs = {};
  ui.tab = t => {
    t.page = $("p-" + t.id) || $("pages").appendChild(ui.el("div", { id: "p-" + t.id, className: "page panel" }));
    t.page.hidden = true;
    t.page.setAttribute("role", "tabpanel");
    t.page.setAttribute("aria-labelledby", "tab-" + t.id);
    t.button = ui.el("button", { id: "tab-" + t.id, textContent: t.label, onclick: () => S.tab(t.id) });
    t.button.setAttribute("role", "tab");
    t.button.setAttribute("aria-controls", "p-" + t.id);
    tabs[t.id] = t;
    const row = Object.values(tabs).sort((a, b) => a.order - b.order);
    $("tabs").replaceChildren(...row.map(x => x.button));
    return t.page;
  };
  S.tab = id => {
    const old = tabs[S.tab.now],
      t = tabs[id];
    if (!t) return;
    if (old && old != t && old.leave) old.leave();
    S.tab.now = id;
    for (const x of Object.values(tabs)) {
      const on = x == t;
      x.button.classList.toggle("on", on);
      x.button.setAttribute("aria-selected", on);
      x.button.tabIndex = on ? 0 : -1;
      x.page.hidden = !on && !(x.id == "code" && t.code);
    }
    $("pages").classList.toggle("two", !!t.code && id != "code");
    if (t.enter && old != t) t.enter();
    if (id == "code" || t.code) S.editor && S.editor.refresh();
  };
  S.tab.get = id => tabs[id];
  $("tabs").addEventListener("keydown", e => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const row = [...$("tabs").children],
      b = row[(row.indexOf(document.activeElement) + step + row.length) % row.length];
    b.focus();
    b.click();
  });

  // The menu "More". {label, order, run}
  const items = [];
  ui.menu = item => {
    items.push(item);
    items.sort((a, b) => a.order - b.order);
    $("menu").replaceChildren(
      ...items.map(i => {
        const b = ui.el("button", {
          textContent: i.label,
          onclick: () => {
            closeMenu();
            i.run();
          },
        });
        b.setAttribute("role", "menuitem");
        return b;
      }),
    );
    return item;
  };
  const closeMenu = () => {
    $("menu").hidden = true;
    $("more").setAttribute("aria-expanded", false);
  };
  $("more").onclick = e => {
    const open = $("menu").hidden;
    $("menu").hidden = !open;
    $("more").setAttribute("aria-expanded", open);
    if (open) $("menu").firstChild.focus();
    e.stopPropagation();
  };
  document.addEventListener("click", e => !$("menu").contains(e.target) && closeMenu());
  $("menu").addEventListener("keydown", e => {
    const row = [...$("menu").children],
      step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (step) {
      e.preventDefault();
      row[(row.indexOf(document.activeElement) + step + row.length) % row.length].focus();
    }
    if (e.key == "Escape") {
      closeMenu();
      $("more").focus();
    }
  });

  // A window over the page. Returns {box, body, close}
  ui.dialog = (title, ...content) => {
    const body = ui.el("div", {}, ...content),
      box = ui.el("dialog", { className: "window" }, ui.el("h2", { textContent: title }), body);
    box.append(ui.el("form", { method: "dialog" }, ui.el("button", { textContent: "Close" })));
    document.body.append(box);
    box.addEventListener("close", () => box.remove());
    box.showModal();
    return { box, body, close: () => box.close() };
  };
})();
