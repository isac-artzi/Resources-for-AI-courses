/* Feature: record a replay as a video. Everything happens in the browser; the video has no sound.
   © 2026 SenSym, LLC and Isac Artzi */
Sim.feature("video", S => {
  "use strict";
  const V = S.view,
    { el, dialog, hint } = S.ui,
    W = 1280,
    H = 720;
  const TYPES = ["video/mp4;codecs=avc1.42E01F", "video/mp4", "video/webm;codecs=vp9", "video/webm"],
    type = window.MediaRecorder && TYPES.find(t => MediaRecorder.isTypeSupported(t));
  let film = null;

  S.ui.menu({
    label: "Record a video of the replay",
    order: 30,
    run: () => {
      if (!type)
        return void dialog(
          "Record a video",
          el("p", {
            textContent: "This browser cannot record videos. Chrome, Edge, Firefox and newer versions of Safari can.",
          }),
        );
      if (!V.run)
        return void dialog("Record a video", el("p", { textContent: "Run a program first. Then record its replay." }));
      const seconds = Math.ceil(V.end / V.speed);
      const d = dialog(
        "Record a video",
        el("p", {
          textContent: `The replay runs once from the beginning with the camera and speed that you have chosen, about ${seconds} seconds. Keep this tab in front until it is finished. You can change the camera while it records. The video has no sound.`,
        }),
        el("button", {
          className: "go",
          textContent: "Start recording",
          onclick: () => {
            d.close();
            start();
          },
        }),
      );
    },
  });

  function start() {
    const canvas = el("canvas", { width: W, height: H }),
      chunks = [],
      recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 6e6 });
    film = { g: canvas.getContext("2d"), recorder, voice: S.voice.on };
    S.voice.on = false; // the replay must not wait for the voice
    recorder.ondataavailable = e => e.data.size && chunks.push(e.data);
    recorder.onstop = () => {
      const name = S.programs.now.replace(/\.py$/, "") + (type.includes("mp4") ? ".mp4" : ".webm");
      S.voice.on = film.voice;
      S.voice.onchange();
      film = null;
      const blob = new Blob(chunks, { type: type.split(";")[0] });
      S.emit("video", blob);
      S.download(name, blob);
      hint("The video is in your downloads: " + name, 6);
    };
    V.show(V.run);
    paint();
    recorder.start(500);
    hint("● Recording…");
  }
  // called right after every picture, while the 3D picture is still in the canvas
  function paint() {
    if (!film) return;
    const g = film.g,
      c = V.canvas,
      k = Math.max(W / c.width, H / c.height),
      w = W / k,
      h = H / k;
    g.drawImage(c, (c.width - w) / 2, (c.height - h) / 2, w, h, 0, 0, W, H);
    const plate = (text, x, y, size, align) => {
      g.font = `600 ${size}px system-ui, sans-serif`;
      g.textAlign = "left";
      const tw = Math.min(g.measureText(text).width, W - 80),
        left = align == "right" ? x - tw - 24 : align == "center" ? x - tw / 2 - 12 : x;
      g.fillStyle = "rgba(15,26,32,.82)";
      g.fillRect(left, y, tw + 24, size + 18);
      g.fillStyle = "#fff";
      g.fillText(text, left + 12, y + size + 5, W - 80);
    };
    plate(V.t.toFixed(1) + " s", 20, 20, 22);
    plate("SenSym Robot Simulator · sensym.ai", W - 20, H - 52, 17, "right");
    const cap = S.$("caption").textContent;
    if (cap) plate(cap, W / 2, H - 112, 26, "center");
  }
  S.on("tick", paint);
  const stop = () => film && film.recorder.state != "inactive" && film.recorder.stop();
  S.on("end", () => film && setTimeout(stop, 700));
  S.on("run", stop);
  document.addEventListener("visibilitychange", () => document.hidden && stop());
});
