"""Lists floating-point instructions that exact functions reach outside of their guard.

    python3 guardscan.py LIBRARY OBJDUMP ENTRY_REGEX [SKIP_REGEX]

`in_default` reads the control register and compares it with the default value. The scan removes
the edge on which they are equal from the control flow. What an entry point still reaches runs in
the environment of the caller, except for the function that writes the register: everything that it
calls has the default environment. Functions whose address the code takes count as called.
"""
import collections, re, subprocess, sys

library, objdump, entry, *rest = sys.argv[1:]
skip = re.compile(rest[0]) if rest else None
text = subprocess.run([objdump, "-d", "-C", "-w", "--no-show-raw-insn", library],
                      stdout=subprocess.PIPE, text=True, errors="replace").stdout
arch = "arm" if "aarch64" in text[:300] else "x86"
wide = "x86-64" in text[:300]

functions, names, order = {}, {}, []
current = None
for line in text.splitlines():
    head = re.match(r"^([0-9a-f]+) <(.*)>:$", line)
    if head:
        current = int(head[1], 16)
        functions[current], names[current] = [], head[2]
        order.append(current)
        continue
    body = re.match(r"^\s*([0-9a-f]+):\t(\S+)\s*(.*)$", line)
    if body and current is not None:
        name, args = body[2], body[3]
        while name in ("lock", "rep", "repz", "repnz", "notrack", "bnd", "data16", "cs"):
            name, _, args = args.partition(" ")
            args = args.strip()
        functions[current].append((int(body[1], 16), name, args))
del text

FLOAT = re.compile(
    r"v?(add|sub|mul|div|sqrt|min|max|hadd|hsub|addsub|round|rcp|rsqrt|dp|rcp14|rsqrt14)(ss|sd|ps|pd|sh|ph)$"
    r"|vu?comis[sdh]$|u?comis[sd]$|v?cmp\w*(ss|sd|ps|pd|sh|ph)$|v?cvt\w+$|vf[n]?m\w+$"
    r"|v(rndscale|getexp|getmant|fixupimm|fpclass|range|reduce|scalef)\w+$"
    r"|f(ld|st|stp|ild|ist|istp|isttp|add|addp|iadd|sub|subr|subp|subrp|isub|mul|mulp|imul|div|divr|divp|divrp|idiv"
    r"|sqrt|rndint|com|comp|compp|ucom|ucomp|ucompp|comi|comip|ucomi|ucomip|tst|scale|prem|prem1|yl2x|patan|2xm1|ptan)(s|l|t|ll|q)?$"
) if arch == "x86" else re.compile(
    r"f(add|sub|mul|div|sqrt|madd|msub|nmadd|nmsub|nmul|mla|mls|mulx|abd|addp|cmp|cmpe|ccmp|ccmpe"
    r"|cmeq|cmgt|cmge|cmlt|cmle|acgt|acge|cvt\w*|rint\w*|max\w*|min\w*|recp\w*|rsqrt\w*|mlal\w*|mlsl\w*)$"
    r"|[su]cvtf$|bfcvt\w*$|fcadd$|fcmla$"
)
# Moves of the x87 unit. They change a signaling NaN, and round only to a narrower type.
MOVE = re.compile(r"f(ld|st|stp)(s|l|t)?$")
target = re.compile(r"^(?:[wx]\d+, )?(?:#\d+, )?([0-9a-f]+)(?: <|$)")

starts = set(functions)
# Slots of the table through which code of a shared library calls functions, also its own.
slots = {}
by_name = {name: at for at, name in names.items()}
relocations = subprocess.run([objdump, "-R", "-C", library], stdout=subprocess.PIPE, text=True,
                             errors="replace").stdout
for line in relocations.splitlines():
    found = re.match(r"^([0-9a-f]+)\s+R_\w+\s+(\S+)$", line)
    if found:
        own = re.match(r"\*ABS\*\+0x([0-9a-f]+)$", found[2])
        to = int(own[1], 16) if own else by_name.get(found[2].split("@")[0])
        # A name that is not from this library is no function here.
        slots[int(found[1], 16)] = to if to in starts else found[2]
base = None
if arch == "x86" and not wide:
    # The table of offsets of code that does not depend on its place.
    found = collections.Counter()
    for code in functions.values():
        for (_, a, x), (at, b, y) in zip(code, code[1:]):
            if a == "call" and "get_pc_thunk" in x and b == "add" and y.startswith("$0x"):
                found[(at + int(y[1:].split(",")[0], 16)) & 0xffffffff] += 1
    base = found.most_common(1)[0][0] if found else None


def slot(code, i):
    """What the slot of the table holds that this instruction reads, or nothing."""
    _, name, args = code[i]
    if arch == "x86":
        found = re.search(r"\(%rip\)\s+# ([0-9a-f]+)", args)
        return slots.get(int(found[1], 16)) if found else None
    now = re.match(r"(x\d+), \[(x\d+)(?:, #(\d+))?\]$", args) if name == "ldr" else None
    if now:
        for _, before, page in reversed(code[max(0, i - 40):i]):
            found = re.match(r"(x\d+), ([0-9a-f]+)", page) if before == "adrp" else None
            if found and found[1] == now[2]:
                return slots.get(int(found[2], 16) + int(now[3] or 0))
    return None


def taken(code, i):
    """The function whose address this instruction takes."""
    at, name, args = code[i]
    held = slot(code, i)
    if held in starts:
        return held
    if arch == "x86":
        if not name.startswith("lea") and name not in ("mov", "movl", "push"):
            return None
        where = re.search(r"# ([0-9a-f]+) <", args)
        if where and name.startswith("lea"):
            x = int(where[1], 16)
            return x if x in starts else None
        if base is not None:
            where = re.match(r"(-?)0x([0-9a-f]+)\(%e\w\w\)", args)
            if where and name.startswith("lea"):
                x = (base + (-1 if where[1] else 1) * int(where[2], 16)) & 0xffffffff
                return x if x in starts else None
        return None
    if name == "add":
        now = re.match(r"(x\d+), (x\d+), #0x([0-9a-f]+)$", args)
        if now:
            for _, before, page in reversed(code[max(0, i - 12):i]):
                found = re.match(r"(x\d+), ([0-9a-f]+)", page) if before == "adrp" else None
                if found and found[1] == now[2]:
                    x = int(found[2], 16) + int(now[3], 16)
                    return x if x in starts else None
    if name == "adr":
        found = re.match(r"x\d+, ([0-9a-f]+)", args)
        x = int(found[1], 16) if found else None
        return x if x in starts else None
    return None


def analyze(start):
    """The unguarded instructions of a function, and the functions that they call."""
    code = functions[start]
    index = {at: i for i, (at, _, _) in enumerate(code)}
    if any(name in ("ldmxcsr", "vldmxcsr") or (name == "msr" and "fpcr" in args) for _, name, args in code):
        return [], set(), ["writes the register"]
    remarks = []
    fast = set()
    for i, (at, name, args) in enumerate(code):
        if name in ("stmxcsr", "vstmxcsr"):
            for j in range(i + 1, min(i + 40, len(code))):
                if code[j][1].startswith("cmp") and "$0x1f80" in code[j][2]:
                    for t in range(j + 1, min(j + 12, len(code))):
                        if code[t][1] in ("je", "jne"):
                            fast.add((t, code[t][1] == "je"))
                            break
                    else:
                        remarks.append(f"{code[j][0]:x}: no jump after the comparison")
                    break
            else:
                remarks.append(f"{at:x}: no comparison after the register was read")
        if name == "mrs" and "fpcr" in args:
            register = args.split(",")[0].strip()
            for j in range(i + 1, min(i + 40, len(code))):
                if code[j][1] in ("cbz", "cbnz") and code[j][2].startswith(register + ","):
                    fast.add((j, code[j][1] == "cbz"))
                    break
            else:
                remarks.append(f"{at:x}: no comparison after the register was read")
    fast = dict(fast)
    targets = set()
    for at, name, args in code:
        if name.startswith("j") or name in ("b", "cbz", "cbnz", "tbz", "tbnz") or name.startswith("b."):
            found = target.match(args)
            if found:
                targets.add(int(found[1], 16))
    seen, work, out, calls = set(), [0], [], set()
    while work:
        i = work.pop()
        while i < len(code) and i not in seen:
            seen.add(i)
            at, name, args = code[i]
            if FLOAT.match(name):
                out.append((at, name, args))
            other = taken(code, i)
            if other is not None and other != start:
                calls.add(other)
            found = target.match(args)
            to = int(found[1], 16) if found else None
            if name in ("call", "bl"):
                if to is None:
                    if slot(code, i) is None:
                        remarks.append(f"{at:x}: {name} {args}")
                else:
                    calls.add(to)
            elif name == "blr":
                known = any(
                    code[t][2].startswith(args.strip() + ",") and slot(code, t) is not None
                    for t in range(max(0, i - 40), i)
                )
                if not known:
                    remarks.append(f"{at:x}: {name} {args}")
            elif name in ("jmp", "b"):
                if to is None and slot(code, i) is not None:
                    break
                if to is None:
                    # A table of jumps: blocks that no other jump reaches.
                    remarks.append(f"{at:x}: {name} {args}")
                    for t in range(1, len(code)):
                        ends = code[t - 1][1] in ("jmp", "ret", "ud2", "b", "br", "udf", "brk")
                        if ends and code[t][0] not in targets and t not in seen:
                            work.append(t)
                elif to in index:
                    work.append(index[to])
                else:
                    calls.add(to)
                break
            elif name == "br":
                remarks.append(f"{at:x}: {name} {args}")
                for t in range(1, len(code)):
                    ends = code[t - 1][1] in ("b", "ret", "br", "udf", "brk")
                    if ends and code[t][0] not in targets and t not in seen:
                        work.append(t)
                break
            elif name in ("ret", "retq", "ud2", "hlt", "udf", "brk"):
                break
            elif (name.startswith("j") or name in ("cbz", "cbnz", "tbz", "tbnz") or name.startswith("b.")):
                jump_is_fast = fast.get(i)
                if jump_is_fast is not True and to is not None:
                    if to in index:
                        work.append(index[to])
                    else:
                        calls.add(to)
                if jump_is_fast is False:
                    break
            i += 1
    return out, calls, remarks


entries = [at for at in order if re.search(entry, names[at]) and not (skip and skip.search(names[at]))]
print(f"{len(functions)} functions, {len(entries)} entry points, {arch}{' 64 bits' if wide else ''}")
done, parent, work = {}, {}, collections.deque()
for at in entries:
    parent[at] = None
    work.append(at)
while work:
    at = work.popleft()
    if at in done or at not in functions:
        continue
    done[at] = analyze(at)
    for other in done[at][1]:
        if other in functions and other not in parent:
            parent[other] = at
            work.append(other)


def path(at):
    out = []
    while at is not None:
        out.append(names[at][:90])
        at = parent[at]
    return " <- ".join(out[1:4])


guarded = sum("writes the register" in r for _, _, r in done.values())
print(f"{len(done)} functions reached outside a guard, {guarded} that write the register")
total = collections.Counter()
for at in sorted(done, key=lambda at: names[at]):
    out, _, remarks = done[at]
    real = [x for x in out if not MOVE.match(x[1])]
    moves = len(out) - len(real)
    if real or moves:
        print(f"\n{names[at][:150]} at {at:x}: {len(real)} instructions, {moves} moves of the x87 unit")
        print(f"    from {path(at)}")
        for x in sorted(real)[:12]:
            print(f"    {x[0]:x}: {x[1]} {x[2]}")
        total.update(x[1] for x in real)
print("\nall:", dict(total))
print("\nunknown calls and jumps outside a guard, without those of the standard library:")
other = re.compile(r"@plt|\b(core|std|alloc|rayon\w*|crossbeam\w*|gimli|addr2line|__rustc)::|^_|_plt$")
for at in sorted(done, key=lambda at: names[at]):
    remarks = done[at][2]
    if remarks and "writes the register" not in remarks and not other.search(names[at]):
        print(f"{names[at][:110]}: {'; '.join(remarks[:6])}")
