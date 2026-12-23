/* Robot Simulator: the voice. world.narrate("...") speaks with subtitles, marks lines of the program, and the replay waits for it.
   The tour has a recorded voice (folder voice). Without the recording, and for all other programs, the browser speaks.     © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const S = window.Sim,
    V = S.view,
    say = window.speechSynthesis,
    I = window.SIM_VOICE_INDEX || { clips: {}, parts: 0 };
  const el = new Audio();
  let cues = [],
    i = -1,
    now = null,
    last = 0,
    loading = null,
    urls = {},
    unlocked = false;
  const X = (S.voice = { on: true, blocked: false, has: () => cues.length > 0 });
  X.spoken = t => t.replace(/([A-Za-z_])\.(?=[A-Za-z_])/g, "$1 dot ").replace(/_/g, " ");
  const guess = t => t.length / 15.5 + 0.6,
    live = () => X.on && !X.blocked && V.speed <= 2;

  // browsers only allow sound after a click: use the first one
  const SILENT = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";
  X.unlock = () => {
    if (unlocked) return;
    unlocked = true;
    if (!now || !now.clip) {
      el.src = SILENT;
      el.play().catch(() => {});
    }
    if (X.blocked) {
      X.blocked = false;
      X.onchange && X.onchange();
      if (now) begin(i);
    }
  };
  for (const e of ["pointerdown", "keydown"]) addEventListener(e, X.unlock, { capture: true });

  // the recordings: one long base64 text in several small files
  function load() {
    if (loading) return loading;
    const n = I.parts;
    let k = 0;
    return (loading = (async () => {
      window.SIM_VOICE = window.SIM_VOICE || [];
      await Promise.all(
        Array.from(
          { length: n },
          (_, j) =>
            new Promise((ok, no) => {
              const s = document.createElement("script");
              s.src = "voice/voice_" + (j + 1) + ".js";
              s.onload = () => {
                k++;
                ok();
              };
              s.onerror = no;
              document.body.appendChild(s);
            }),
        ),
      );
      const all = window.SIM_VOICE.join("");
      for (const t in I.clips) {
        const [a, b] = I.clips[t],
          raw = atob(all.slice(a, b)),
          u = new Uint8Array(raw.length);
        for (let j = 0; j < u.length; j++) u[j] = raw.charCodeAt(j);
        urls[t] = URL.createObjectURL(new Blob([u], { type: "audio/mpeg" }));
      }
    })().catch(() => {
      loading = null;
      I.clips = {};
    }));
  }
  X.recorded = () => Object.keys(urls).length > 0;
  function best() {
    const v = say ? say.getVoices().filter(q => /^en/i.test(q.lang)) : [],
      rank = q =>
        (/natural|neural|premium|enhanced/i.test(q.name) ? 4 : 0) +
        (/google us|samantha|aria|jenny|ava/i.test(q.name) ? 2 : 0) +
        (/en.US/i.test(q.lang) ? 1 : 0);
    return v.sort((a, b) => rank(b) - rank(a))[0];
  }

  function mark(c) {
    const L = c && c[2] ? S.editor.getValue().split("\n") : [],
      a = L.findIndex(l => l.includes(c[2]) && !/narrate\(|show=/.test(l));
    S.mark("say-line", a < 0 ? [] : Array.from({ length: c[3] }, (_, k) => a + k), true);
  }
  function quiet() {
    el.pause();
    if (say && now && now.browser) say.cancel();
  }
  function begin(k) {
    quiet();
    i = k;
    const t = cues[k][1],
      c = (now = {
        text: t,
        t0: V.t,
        dur: guess(t),
        wall: performance.now(),
        done: false,
        clip: false,
        browser: false,
      });
    mark(cues[k]);
    if (!live()) return;
    if (urls[t]) {
      c.clip = true;
      el.src = urls[t];
      el.playbackRate = Math.max(0.5, V.speed);
      el.onended = () => {
        c.done = true;
      };
      el.onloadedmetadata = () => {
        if (isFinite(el.duration)) c.dur = el.duration;
      };
      el.play().catch(e => {
        if (e.name == "NotAllowedError") {
          X.blocked = true;
          unlocked = false;
          X.onchange && X.onchange();
        } else if (e.name != "AbortError") c.done = true;
      });
    } else if (say) {
      c.browser = true;
      say.cancel();
      const u = new SpeechSynthesisUtterance(X.spoken(t)),
        v = best();
      if (v) {
        u.voice = v;
        u.lang = v.lang;
      } else u.lang = "en-US";
      u.rate = Math.min(1.6, V.speed);
      u.onend = () => {
        c.done = true;
      };
      u.onerror = e => {
        if (e.error == "not-allowed") {
          X.blocked = true;
          unlocked = false;
          X.onchange && X.onchange();
        } else if (e.error != "canceled" && e.error != "interrupted") c.browser = false;
        c.done = true;
      };
      say.speak(u);
    } else c.done = true;
  }
  const speaking = () =>
    now &&
    live() &&
    (now.clip || now.browser) &&
    !now.done &&
    performance.now() - now.wall < ((now.dur / Math.max(0.5, V.speed)) * 1.7 + 4) * 1000;

  X.reset = run => {
    quiet();
    mark(null);
    now = null;
    i = -1;
    last = 0;
    cues = (run && run.voice) || [];
    if (cues.some(c => I.clips[c[1]])) load();
    X.onchange && X.onchange();
  };
  X.hold = () => {
    // called for every picture. true: the clock of the replay waits
    if (!cues.length) return false;
    if (live() && loading && !Object.keys(urls).length && Object.keys(I.clips).length) return true;
    if (V.t < last - 0.05 || V.t > last + 1.2) {
      quiet();
      now = null;
      mark(null);
      i = -1;
      while (i + 1 < cues.length && cues[i + 1][0] < V.t - 0.6) i++;
    }
    last = V.t;
    if (now && now.paused) {
      now.paused = false;
      now.wall = performance.now() - now.at;
      if (now.clip) el.play().catch(() => {});
      else if (now.browser) say.resume();
    }
    const busy = speaking();
    if (i + 1 < cues.length && cues[i + 1][0] <= V.t + 0.001) {
      if (busy) return true;
      begin(i + 1);
      return false;
    }
    return busy && V.t >= V.end - 0.05;
  };
  X.pause = () => {
    if (now && !now.paused) {
      now.paused = true;
      now.at = performance.now() - now.wall;
      el.pause();
      if (now.browser && say) say.pause();
    }
  };
  X.toggle = () => {
    X.on = !X.on;
    if (!X.on) quiet();
    else if (now && !now.done && V.playing) begin(i);
    X.onchange && X.onchange();
  };
  X.speed = () => {
    if (now && now.clip) {
      el.playbackRate = Math.max(0.5, V.speed);
      if (!live()) quiet();
    }
  };
  X.subtitle = () => {
    // the sentence of this moment
    if (!now) return "";
    const f =
      live() && now.clip
        ? el.currentTime / now.dur
        : live() && now.browser
          ? ((now.paused ? now.at : performance.now() - now.wall) / 1000 / now.dur) * Math.min(1.6, V.speed)
          : (V.t - now.t0) / now.dur;
    if (now.clip || now.browser ? now.done && live() : f > 1.05) return "";
    if (f > 1.6) return "";
    const P = now.text.match(/[^.?!]+(?:[.?!](?!\s|$)[^.?!]*)*[.?!]*\s*/g) || [now.text];
    let n = 0;
    for (const p of P) {
      n += p.length;
      if (Math.min(f, 1) * now.text.length <= n + 1) return p.trim();
    }
    return P[P.length - 1].trim();
  };
  if (say) say.getVoices();

  // the two buttons
  const $ = S.$;
  if (S.store.get("voice") == "off") X.on = false;
  X.onchange = () => {
    $("voice").hidden = !X.has();
    $("voice").textContent = X.on ? "Voice on" : "Voice off";
    $("voice").setAttribute("aria-pressed", X.on);
    $("sound").hidden = !(X.on && X.blocked && X.has());
  };
  $("voice").onclick = () => {
    X.toggle();
    S.store.set("voice", X.on ? null : "off");
  };
  $("sound").onclick = () => X.unlock();
})();
