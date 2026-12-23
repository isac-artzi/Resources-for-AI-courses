/* Robot Simulator: Python in its own thread, so that the page never freezes and Stop always works.
   Sim.python.call(name, options) asks core/harness.py and returns a promise.
   © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const S = window.Sim,
    CDN = "https://cdn.jsdelivr.net/pyodide/v0.27.0/full/",
    LIBRARY = ["jetank_lab.py", "jetank_eye.py", "jetank_world.py", "jetank_challenges.py"];
  const WORKER = `
importScripts("${CDN}pyodide.js");
let py;
const post = (kind, value) => postMessage([kind, value]);
onmessage = async e => {
  const [kind, v] = e.data;
  try {
    if (kind == "boot") {
      py = await loadPyodide({ indexURL: "${CDN}" });
      post("status", "Loading numpy…");
      await py.loadPackage(["numpy", "pillow", "matplotlib"], { messageCallback() {} });
      for (const n in v.files) py.FS.writeFile(n, v.files[n]);
      py.setStdout({ batched: m => post("out", m + "\\n") });
      py.setStderr({ batched: m => post("err", m + "\\n") });
      await py.runPythonAsync(v.harness);
      post("ready");
    } else post("answer", py.globals.get("_call")(kind, JSON.stringify(v)));
  } catch (x) {
    post("fail", String(x));
  }
};`;
  let worker = null,
    files = null,
    waiting = null; // {done, fail} of the question that Python is working on
  const P = (S.python = {
    ready: false,
    get busy() {
      return !!waiting;
    },
  });

  P.boot = async () => {
    P.ready = false;
    S.emit("python", "Loading Python…");
    try {
      if (!files) {
        files = {};
        for (const n of LIBRARY) files[n] = await S.file("../inclass/" + n);
        files.harness = await S.file("core/harness.py");
      }
      const { harness, ...library } = files;
      worker = new Worker(URL.createObjectURL(new Blob([WORKER], { type: "text/javascript" })));
      worker.onmessage = e => hear(...e.data);
      worker.onerror = e => hear("fail", e.message || "The Python worker could not start.");
      worker.postMessage(["boot", { files: library, harness }]);
    } catch (e) {
      hear("fail", String(e));
    }
  };
  P.call = (name, options) =>
    new Promise((done, fail) => {
      if (!P.ready || waiting) return fail(new Error("Python is busy"));
      waiting = { done, fail };
      worker.postMessage([name, options || {}]);
    });
  P.stop = () => {
    worker.terminate();
    const w = waiting;
    waiting = null;
    if (w) w.fail(new Error("stopped"));
    P.boot();
  };
  function hear(kind, v) {
    if (kind == "status") S.emit("python", v);
    else if (kind == "out" || kind == "err") S.emit("print", { text: v, kind });
    else if (kind == "ready") {
      P.ready = window.simReady = true;
      S.emit("python", "Ready");
      S.emit("ready");
    } else {
      const w = waiting;
      waiting = null;
      if (kind == "answer") w && w.done(JSON.parse(v));
      else if (w) w.fail(new Error(v));
      else {
        S.emit("python", "Python did not load");
        S.emit("print", {
          text: "Python could not be loaded. Check your internet connection, then reload this page.\n" + v + "\n",
          kind: "err",
        });
      }
    }
  }
})();
