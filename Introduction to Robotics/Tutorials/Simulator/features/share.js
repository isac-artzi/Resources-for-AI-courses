/* Feature: a link that contains the program, for a Padlet post or an email. Programs from a link never start by themselves.
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("share", S => {
  "use strict";
  const { el, dialog } = S.ui,
    P = S.programs;

  async function share() {
    const source = S.editor.getValue(),
      same = source == P.original && P.now != "mine.py" && P.now != "link.py",
      url = await S.link(same ? { program: P.now } : { source, title: P.title() });
    const field = el("textarea", { readOnly: true, value: url, rows: 3, onfocus: () => field.select() });
    field.setAttribute("aria-label", "Link");
    const done = el("span", { className: "dim" });
    done.setAttribute("role", "status");
    dialog(
      "Share your program",
      el("p", {
        textContent: same
          ? "This link opens the original program “" + P.title() + "”."
          : "The link contains your whole program and its scene. Whoever opens it can read and run it. It is not stored anywhere else.",
      }),
      field,
      el(
        "div",
        { className: "row" },
        el("button", {
          className: "go",
          textContent: "Copy the link",
          onclick: async () => {
            try {
              await navigator.clipboard.writeText(url);
              done.textContent = "Copied. Paste it into your Padlet post.";
            } catch (e) {
              field.focus();
              done.textContent = "Press Ctrl+C or Cmd+C to copy.";
            }
          },
        }),
        done,
      ),
      url.length > 7500
        ? el("p", {
            textContent: `This link is long (${url.length} characters), and some websites cut long links. If it does not open, share the .py file instead.`,
          })
        : null,
    );
    field.focus();
  }
  S.$("share").onclick = share;

  // ------------------------------------------------------------ opening such a link
  const note = el("div", { className: "note", hidden: true });
  S.$("edit").before(note);
  S.on("program", ({ name }) => (note.hidden = name != "link.py"));
  async function open() {
    let got;
    try {
      got = await S.unpack(location.hash.slice(3));
      if (typeof got.source != "string") throw new Error("no program");
    } catch (e) {
      S.ui.hint("This link is damaged. Ask for a new one.", 6);
      return false;
    }
    P.add({
      name: "link.py",
      title: "From a link: " + String(got.title || "a program").slice(0, 60),
      group: "",
      keep: false,
      text: got.source,
    });
    await P.load("link.py");
    note.replaceChildren(
      el("span", {
        textContent: "This program came from a link. Read it before you press Run. Your own programs are not changed. ",
      }),
      el("button", {
        textContent: "Copy it into “My own program”",
        onclick: () => {
          const b = note.querySelector("button");
          if (P.hasOwn() && !b.sure) {
            b.sure = true;
            b.textContent = "This replaces “My own program”. Click again";
            return;
          }
          const t = S.editor.getValue();
          P.own();
          S.store.set("mine.py", t);
          P.load("mine.py");
        },
      }),
    );
    return true;
  }
  if (location.hash.startsWith("#p=")) S.on("open", open);
  addEventListener("hashchange", () => location.hash.startsWith("#p=") && open());
});
