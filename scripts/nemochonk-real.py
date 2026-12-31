"""Two checks of the server on the real NemoChonk file; scripts/real-files.sh nemochonk runs both.

usage: nemochonk-real.py replies|slots STRATA_BINARY MODEL cpu|vulkan WORKDIR
(port 8099, 13.5 GB of the card or less, at least 6 GiB free, 7 for `replies`; WORKDIR gets the logs, and 520 MB for the time of `slots`)

replies: the greedy replies to a short prompt and to prompts of 2,624 and 7,024 tokens are the known ones, on every device; on a card
the experts have 6,000 MiB of it. There the short one again from a second server, which sizes that store itself (S27-R018).
slots: slot save, restore in a new process, and rewind (S26-R009, S10-R004), against uninterrupted and cold runs: three servers
one after the other. The prompt has 2,624 tokens, past the indexer's top_k of 2,048. Equality is judged on the reply and on the
sha256 of the slot file saved after each prompt, which holds the whole state and the logits: a wrong state can still give the
same reply. A slot holds the prompt's end, not the reply.
Exit code 1 when something differs or a follow-up did not use the slot."""
import glob, hashlib, json, os, socket, subprocess, sys, time, urllib.request

CHECK, BIN, MODEL, DEVICE, OUT = sys.argv[1:6]
URL = "http://127.0.0.1:8099"
SLOTS = os.path.join(os.path.abspath(OUT), "slots")
os.makedirs(SLOTS, exist_ok=True)
CONFIG = os.path.join(OUT, "slots.toml")
with open(CONFIG, "w") as f:
    cache = "" if DEVICE == "cpu" else "[device]\nexpert_cache_mib = 6000\n"
    f.write(f'{cache}[server]\nslot_save_path = "{SLOTS}"\n')
AUTOMATIC = os.path.join(OUT, "automatic.toml")
with open(AUTOMATIC, "w") as f:
    # the matrices and the store: with the driver's own memory (0.3 GiB) still under 13.5 GB
    f.write("[device]\nvram_budget_mib = 12288\n")


def items(n):
    text = " ".join(f"item {i} is stored in bin {(i * 37) % 101}." for i in range(n))
    return [{"role": "user", "content": text + " Which bin holds item 5? Explain."}]


SHORT = [{"role": "user", "content": "Count from one to fifty in words."}]
P, P_REPLY = items(260), "bdfbeb6fc90b"
F1 = P + [{"role": "assistant", "content": "Item 5 is in bin 84."}, {"role": "user", "content": "And item 7? Explain."}]
F2 = P + [{"role": "assistant", "content": "I do not know."}, {"role": "user", "content": "Then name three items of bin 0."}]
failed = []


def post(path, body):
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(r, timeout=1800) as answer:
        return json.loads(answer.read())


def ask(what, messages, n):
    """The reply's hash and how many prompt tokens came from the cache."""
    start = time.time()
    d = post("/v1/chat/completions", {"messages": messages, "max_tokens": n, "temperature": 0})
    m, u = d["choices"][0]["message"], d["usage"]
    text = (m.get("reasoning_content") or "") + (m.get("content") or "")
    reply, cached = hashlib.sha1(text.encode()).hexdigest()[:12], u["prompt_tokens_details"]["cached_tokens"]
    print(f"{what}: {u['prompt_tokens']} tokens, {cached} cached, reply {reply}, {time.time() - start:.1f} s", flush=True)
    return reply, cached


def save(name):
    """The tokens of the session and the hash of its file."""
    d = post("/slots/0?action=save", {"filename": name})
    path = os.path.join(SLOTS, name)
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]
    print(f"  {name}: {d['n_saved']} tokens, {d['n_written']} bytes, sha256 {sha}", flush=True)
    return d["n_saved"], sha


def same(what, a, b):
    print(f"{'equal ' if a == b else 'DIFFER'} {what}: {a} {b}", flush=True)
    if a != b:
        failed.append(what)


def card_free():
    """MiB free on the largest amdgpu card by the kernel's counters, or None without them."""
    cards = []
    for total in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
        with open(total) as t, open(total.replace("_total", "_used")) as u:
            size = int(t.read())
            cards.append((size, (size - int(u.read())) >> 20))
    return max(cards)[1] if cards else None


def check_card(need):
    """The matrices (4.5 GiB), the reserve (1 GiB) and the driver's own memory must fit; a store of automatic size leaves 0.5 GiB more free.
    An ended server gives its memory back a little later."""
    for _ in range(10):
        free = card_free()
        if free is None or free >= need:
            return
        time.sleep(1)
    raise SystemExit(f"only {free} MiB of the card are free, {need} are needed: scripts/unload.sh frees what strata.service holds")


class Server:
    def __init__(self, name, config=CONFIG):
        with open("/proc/meminfo") as f:
            free = int(next(l for l in f if l.startswith("MemAvailable")).split()[1]) >> 10
        if free < 8192:
            raise SystemExit(f"only {free} MiB of memory available")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", 8099)) == 0:
                raise SystemExit("another server listens on port 8099: its replies would be taken for this binary's")
        if DEVICE != "cpu":
            check_card(7168 if config == AUTOMATIC else 6144)
        self.log = open(os.path.join(OUT, f"{DEVICE}-{name}.log"), "w")
        args = ["serve", "--model", MODEL, "--port", "8099", "--context", "8192", "--device", DEVICE, "--config", config]
        self.child = subprocess.Popen([BIN, *args], stdout=self.log, stderr=subprocess.STDOUT)

    def __enter__(self):
        for _ in range(300):
            if self.child.poll() is not None:
                raise SystemExit(f"the server ended: {self.log.name}")
            try:
                with urllib.request.urlopen(URL + "/health", timeout=2) as answer:
                    health = json.loads(answer.read())
                # one that could not bind has ended: the answer is another server's
                if health.get("loaded") and self.child.poll() is None:
                    same("device", health["device"], DEVICE)
                    return self
            except OSError:
                pass
            time.sleep(1)
        self.stop()
        raise SystemExit(f"not loaded: {self.log.name}")

    def device_did_the_work(self):
        """A failed device call is made good by the CPU with the same reply, so the replies alone do not show it."""
        with urllib.request.urlopen(URL + "/metrics?format=prometheus", timeout=10) as answer:
            lines = [l.split() for l in answer.read().decode().splitlines() if l.startswith("strata:offload_")]
        count = {l[0].split("{")[0]: float(l[-1]) for l in lines}
        same("failed device calls", count.get("strata:offload_failed_calls_total"), 0.0)
        same("the device made products", count.get("strata:offload_products_total", 0.0) > 0, True)

    def __exit__(self, kind=None, *_):
        try:
            if kind is None and DEVICE != "cpu" and self.child.poll() is None:
                self.device_did_the_work()
        finally:
            self.stop()

    def stop(self):
        self.child.terminate()
        self.child.wait()
        self.log.close()


def replies():
    with Server("replies"):
        # the later prompts reuse the 13 tokens of the template's head
        same("short prompt", ask("short", SHORT, 128)[0], "651008b22b23")
        same("2,624 tokens", ask("260 items", P, 96)[0], P_REPLY)
        same("7,024 tokens", ask("700 items", items(700), 96)[0], "e92f6bccf1aa")
    if DEVICE == "cpu":
        return
    with Server("automatic", AUTOMATIC):
        same("short prompt, automatic size", ask("short", SHORT, 128)[0], "651008b22b23")
        with urllib.request.urlopen(URL + "/health", timeout=10) as answer:
            health = json.loads(answer.read())
        # "dropped" fails here too: another program needed the memory meanwhile, so run it again
        print(f"  the store is {health['expert_store']}: {health['expert_store_size']}", flush=True)
        same("a store of automatic size", (health["expert_store_size"] or {}).get("automatic"), True)


def slots():
    with Server("uninterrupted"):
        p, _ = ask("P", P, 96)
        same("the known reply", p, P_REPLY)
        p_slot = save("p.slot")
        f1, _ = ask("F1, continued", F1, 64)
        f1_slot = save("f1.slot")
    with Server("restored"):
        n = post("/slots/0?action=restore", {"filename": "p.slot"})["n_restored"]
        same("restored tokens", n, p_slot[0])
        same("saved again", save("p-again.slot"), p_slot)
        same("P from the slot", ask("P, restored", P, 96), (p, n))
        same("F1 from the slot", ask("F1, restored", F1, 64), (f1, n))
        same("state after F1", save("f1-restored.slot"), f1_slot)
        f2 = ask("F2, rewound to P", F2, 64)
        same("F2 from the slot", f2[1], n)
        f2_slot = save("f2-rewound.slot")
    with Server("cold"):
        same("F2 rewound and cold", ask("F2, cold", F2, 64), (f2[0], 0))
        same("state after F2", save("f2-cold.slot"), f2_slot)
    if p_slot[0] < 2048:
        failed.append("the prompt is not past top_k")
    for name in ["p", "f1", "p-again", "f1-restored", "f2-rewound", "f2-cold"]:
        path = os.path.join(SLOTS, name + ".slot")
        if os.path.exists(path):
            os.remove(path)


{"replies": replies, "slots": slots}[CHECK]()
print("FAILED: " + "; ".join(failed) if failed else "all equal")
sys.exit(bool(failed))
