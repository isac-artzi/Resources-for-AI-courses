/* Robot Simulator: a program in a link. Used by the simulator and by Instructor.html.
   The program is compressed and written behind the # of the address, so it never reaches a server.
   © 2026 SenSym, LLC and Isac Artzi */
(function () {
  "use strict";
  const S = (window.Sim = window.Sim || {});
  const text = u => {
    let s = "";
    for (let i = 0; i < u.length; i += 8192) s += String.fromCharCode(...u.subarray(i, i + 8192));
    return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  };
  const through = async (bytes, stream) =>
    new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer());
  S.pack = async data =>
    text(await through(new TextEncoder().encode(JSON.stringify(data)), new CompressionStream("deflate-raw")));
  S.unpack = async packed => {
    const s = atob(packed.replace(/-/g, "+").replace(/_/g, "/")),
      bytes = Uint8Array.from(s, c => c.charCodeAt(0));
    return JSON.parse(new TextDecoder().decode(await through(bytes, new DecompressionStream("deflate-raw"))));
  };
  /* The address of the simulator. A page that was opened from a folder gives the public address, because a link must work for others. */
  S.address = () =>
    location.protocol == "file:"
      ? window.SIM_HOME
      : location.href.replace(/[?#].*$/, "").replace(/[^/]*$/, "Robot_Simulator.html");
  /* {program: name of a program in the menu, or source + title; lock: [commands]; task: text} */
  S.link = async o => {
    const q = new URLSearchParams();
    if (o.program) q.set("program", o.program);
    if (o.lock && o.lock.length) q.set("lock", o.lock.join(","));
    if (o.task) q.set("task", o.task);
    const query = String(q).replace(/%2C/g, ",");
    return (
      S.address() +
      (query ? "?" + query : "") +
      (o.source === undefined ? "" : "#p=" + (await S.pack({ title: o.title, source: o.source })))
    );
  };
})();
