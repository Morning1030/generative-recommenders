#!/usr/bin/env python3
"""Let Xerxes keep its memory clock at the simulated time (clock_granu = 0).

Xerxes' main loop advances every memory by clock_granu ns per *event*, not per
ns of simulated time. With the default of 1, one 64 B request is 7 to 8 events,
so the DRAM clock runs about 7.8x too fast when requests are 1 ns apart and
about 14x too slow when they are 100 ns apart. Effects on our runs:
  - posted writes are acknowledged at the memory clock, so every write took
    about 8 ns (8 GB/s) whatever the link or the DRAM;
  - a saturated run offers DRAM less load than it should, and an unloaded run
    squeezes separate requests together, so both DRAM times are wrong.

This script adds a mode, clock_granu = 0, that clocks the memories up to the
time of the next event before running it. Any other value behaves exactly as
before, so the frozen golden/ configs (clock_granu = 1) still reproduce.

  python3 patch_xerxes_clock.py ~/Xerxes            # apply (keeps *.before-clock-sync)
  python3 patch_xerxes_clock.py ~/Xerxes --check    # only say whether it applies
  cmake --build ~/Xerxes/build --target Xerxes
"""

import argparse
import os
import re
import shutil
import sys

MARK = "next_event_tick"

SYNC = """    // clock_granu = 0: keep every memory at the time of the next event instead of
    // advancing it once per event. One tick per call, because a memory may
    // schedule a response that is earlier than the event seen here.
    std::vector<xerxes::Tick> mem_now(mems.size(), 0);
    auto sync_mems = [&mems, &mem_now, &config]() {
        if (config.clock_granu != 0)
            return false;
        bool ticked = false;
        auto next = xerxes::next_event_tick();
        for (size_t i = 0; i < mems.size(); ++i) {
            if (mem_now[i] < next) {
                mem_now[i] = mems[i]->clock();
                ticked = true;
            }
        }
        return ticked;
    };

"""

# file -> list of (regex for one whole line, how many times it occurs, text before it, text after it)
EDITS = {
    "xerxes_standalone.hh": [
        (r"Tick step\(\);", 1, "", """// Time of the next event, or the largest Tick if there is none.
Tick next_event_tick();
"""),
    ],
    "xerxes_standalone.cc": [
        (r"    bool empty\(\) \{ return events\.empty\(\); \}", 1, """    Tick next_tick() {
        return events.empty() ? std::numeric_limits<Tick>::max()
                              : events.begin()->first;
    }

""", ""),
        (r"Tick step\(\) \{ return glb_engine\.step\(\); \}", 1, "", """
Tick next_event_tick() { return glb_engine.next_tick(); }
"""),
        (r'#include "xerxes_standalone\.hh"', 1, "", "\n#include <limits>\n"),
    ],
    "main.cc": [
        (r"    // Simulation\.", 1, SYNC, ""),
        (r"        auto curt = xerxes::step\(\);", 2, """        if (sync_mems()) {
            clock_cnt++;
            continue;
        }
""", ""),
    ],
}


def patched(name, text):
    for pattern, count, before, after in EDITS[name]:
        rx = re.compile("^" + pattern + r"[ \t]*\n", re.M)
        found = len(rx.findall(text))
        if found != count:
            sys.exit(f"{name}: expected {count} line(s) matching {pattern!r}, found {found}; "
                     "nothing was changed")
        text = rx.sub(lambda m: before + m.group(0) + after, text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xerxes", help="Xerxes checkout")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    root = os.path.expanduser(args.xerxes)

    new, done = {}, 0
    for name in EDITS:
        with open(os.path.join(root, name), newline="") as f:
            raw = f.read()
        if MARK in raw:
            done += 1
            continue
        crlf = "\r\n" in raw
        text = patched(name, raw.replace("\r\n", "\n"))
        new[name] = text.replace("\n", "\r\n") if crlf else text
    if done == len(EDITS):
        print("already patched")
        return
    if done:
        sys.exit("only some files are patched; restore the *.before-clock-sync copies first")
    if args.check:
        print("the patch applies")
        return
    for name, text in new.items():
        path = os.path.join(root, name)
        shutil.copy2(path, path + ".before-clock-sync")
        with open(path, "w", newline="") as f:
            f.write(text)
        print(f"patched {name}")
    print("now rebuild: cmake --build build --target Xerxes")


if __name__ == "__main__":
    main()
