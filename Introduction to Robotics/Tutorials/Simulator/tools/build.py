"""
Run this after every change of a Python file, of an example, or of the list in modules.js:

    python3 tools/build.py            # writes the generated files
    python3 tools/build.py --check    # only says whether they are up to date (used by the tests)

It writes
    data/challenges.js     the texts of ../inclass/jetank_challenges.py
    data/programs.js       only the list of class activities, from the files ../inclass/w*.py
    offline/               copies of all texts, for when the page is opened from a folder

© 2026 SenSym, LLC and Isac Artzi
"""
import glob
import json
import os
import re
import sys

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCLASS = os.path.join(os.path.dirname(SIM), "inclass")
NOTE = "/* Made by tools/build.py. Do not change this file by hand.   © 2026 SenSym, LLC and Isac Artzi */\n"
LARGEST = 62000            # bytes per file: small files are easier to publish and to review
sys.path.insert(0, INCLASS)
sys.dont_write_bytecode = True


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def js(value, **kw):
    return json.dumps(value, ensure_ascii=False, **kw)


def challenges():
    import jetank_challenges
    return NOTE + "window.SIM_CHALLENGES = " + js(jetank_challenges.catalog(), indent=1) + ";\n"


def programs():
    """The activities say themselves what they are: line 2 of the file is the week, line 3 the title."""
    rows = []
    for f in sorted(glob.glob(os.path.join(INCLASS, "w[0-9]*.py"))):
        lines = read(f).split("\n")
        week = re.search(r"Week (\d+) (\w{3})", lines[1])
        rows.append("        %s,\n" % js([os.path.basename(f), "Week %s %s: %s" % (week[1], week[2], lines[2])]))
    text = read(os.path.join(SIM, "data", "programs.js"))
    return re.sub(r"/\*ACTIVITIES\*/.*?/\*END\*/", lambda m: "/*ACTIVITIES*/ [\n%s      ] /*END*/" % "".join(rows), text, flags=re.S)


def offline():
    """All texts that the page reads, as plain scripts. A page that was opened from a folder may not read other files."""
    texts = [("core/harness.py", os.path.join(SIM, "core", "harness.py"))]
    texts += [("../inclass/" + os.path.basename(f), f) for f in sorted(glob.glob(os.path.join(INCLASS, "*.py")))]
    texts += [("examples/" + os.path.basename(f), f) for f in sorted(glob.glob(os.path.join(SIM, "examples", "*.py")))]

    def script(d):
        return NOTE + "window.SIM_FILES = Object.assign(window.SIM_FILES || {}, " + js(d, indent=0) + ");\n"
    parts, now = [], {}
    for name, path in texts:
        t = read(path)
        pieces = [(name, t)]
        if len(t) > 50000:                    # a long file in two halves, core.js puts them together
            k = t.index("\n", len(t) // 2) + 1
            pieces = [(name + "#1", t[:k]), (name + "#2", t[k:])]
        for a, b in pieces:
            if now and len(script(dict(now, **{a: b})).encode()) > LARGEST:
                parts.append(now)
                now = {}
            now[a] = b
    parts.append(now)
    out = {"offline/files_%d.js" % (i + 1): script(p) for i, p in enumerate(parts)}
    out["offline/index.js"] = NOTE + "window.SIM_OFFLINE = " + js(sorted(out, key=lambda n: int(re.search(r"\d+", n)[0]))) + ";\n"
    return out


def main():
    made = {"data/challenges.js": challenges(), "data/programs.js": programs()}
    made.update(offline())
    old = [os.path.relpath(f, SIM).replace(os.sep, "/") for f in glob.glob(os.path.join(SIM, "offline", "*"))]
    wrong = [n for n, t in made.items() if not os.path.exists(os.path.join(SIM, n)) or read(os.path.join(SIM, n)) != t]
    extra = [n for n in old if n not in made]
    if "--check" in sys.argv:
        print("Up to date." if not wrong + extra else "Run python3 tools/build.py. Old: " + ", ".join(wrong + extra))
        raise SystemExit(bool(wrong + extra))
    for n in extra:
        os.remove(os.path.join(SIM, n))
    os.makedirs(os.path.join(SIM, "offline"), exist_ok=True)
    for n, t in made.items():
        with open(os.path.join(SIM, n), "w", encoding="utf-8", newline="\n") as f:
            f.write(t)
    print("Written: " + (", ".join(wrong) or "nothing new"))
    for f in re.findall(r'"([\w/]+\.js)"', read(os.path.join(SIM, "modules.js"))):
        if not os.path.exists(os.path.join(SIM, f)):
            print("MISSING: modules.js names %s, but this file does not exist." % f)


main()
