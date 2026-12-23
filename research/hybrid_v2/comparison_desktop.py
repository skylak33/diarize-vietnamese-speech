"""Desktop comparison of Vietnamese diarization systems. No imports of model frameworks here."""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import uuid

from .comparison_config import (LEGACY, MODES, NAMES, OURS, PROJECT,
                                PROFILES, SETTINGS, dump, read_json, settings)


INK, MUTED, TEAL = "#172f44", "#4d657b", "#08736b"
BG, PANEL, EDGE = "#f1f5f8", "#ffffff", "#d9e3eb"
PARTS = (("miss", "Пропуск", "#537dbd"), ("fa", "Ложная тревога", "#e59340"),
         ("speaker_error", "Ошибка диктора", "#c65c73"))
DEVICES = {"cuda": "GPU", "cpu": "CPU"}
TABS = ("Системы", "Записи", "Журнал")
CORPUS = {"ALL": "Все корпуса", "ViNatural_manual_EAF": "ViNatural",
          "ELAN_review_rev2": "ELAN", "synthetic_clean": "Чистая синтетика",
          "ViMD_noise": "ViMD с шумом", "vi-sommelier-v0-oriA": "vi-sommelier"}


def display(x, pct=True, signed=False):
    if x is None:
        return "—"
    value = x * 100 if pct else x
    return format(value, "+.3f" if signed else ".3f").replace(".", ",").replace("-", "−")


def runs(cfg):
    home = Path(cfg["output"]) / "runs"
    entries = []
    for path in home.glob("*/status.json"):
        try:
            data = read_json(path)
            if data["state"] == "complete" and (path.parent / "aggregate.json").is_file():
                stamp = time.strftime("%d.%m %H:%M", time.localtime(data["finished"]))
                count = len(data["systems"])
                word = "система" if count == 1 else "системы" if count < 5 else "систем"
                label = f"{stamp}   ·   {PROFILES[data['profile']]}   ·   {count} {word}"
                entries.append((data["finished"], label, path.parent))
        except (OSError, KeyError, ValueError, TypeError):
            continue
    return sorted(entries, reverse=True)


def python_exe():
    exe = Path(sys.executable)
    return exe.with_name("python.exe") if exe.name.lower() == "pythonw.exe" else exe


def worker_env(cfg):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYANNOTE_METRICS_ENABLED="0",
               HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="1")
    if cfg.get("python_paths"):
        env["PYTHONPATH"] = cfg["python_paths"]
    return env


def availability(system, profile, mode, cfg):
    if system == "v2":
        return ""
    if system == "nemotron" and profile in ("full", "manual", "elan"):
        return "Для длинного ELAN нужен streaming"
    if mode == "archive":
        if system in OURS or (profile == "natural" and system in ("community", "nemotron")):
            return ""
        if profile == "sommelier" and system in LEGACY:
            return ""
        return "В исходном архиве нет полного набора"
    if system in OURS:
        return ""
    from . import legacy_runtime, modern_runtime
    return (legacy_runtime if system in LEGACY else modern_runtime).probe(system, cfg)


def table(parent, columns, height=6):
    frame = ttk.Frame(parent)
    frame.pack(fill="both", expand=True)
    view = ttk.Treeview(frame, columns=[key for key, *_ in columns], show="headings", height=height)
    bar = ttk.Scrollbar(frame, orient="vertical", command=view.yview)
    across = ttk.Scrollbar(frame, orient="horizontal", command=view.xview)
    view.configure(yscrollcommand=bar.set, xscrollcommand=across.set)
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    view.grid(row=0, column=0, sticky="nsew")
    bar.grid(row=0, column=1, sticky="ns")
    across.grid(row=1, column=0, sticky="ew")
    for key, name, width in columns:
        anchor = "w" if key in ("recording", "system") else "e"
        view.column(key, width=width, minwidth=width, stretch=anchor == "w", anchor=anchor)
        view.heading(key, text=name, anchor=anchor)
    view.tag_configure("ours", background="#e4f5f1", foreground="#085a55")
    view.tag_configure("alt", background="#f5f8fb")
    return view


class Benchmark:
    def __init__(self, root):
        self.root, self.cfg = root, settings()
        self.last_mode = None
        self.process, self.output, self.request = None, None, None
        self.queue = queue.Queue()
        self.data, self.files, self.pairs, self.history = [], [], [], []
        self.pending_close = self.cancelling = False
        root.title("Diarization Benchmark  ·  V2")
        root.geometry(f"{min(1260, root.winfo_screenwidth()-44)}x{min(824, root.winfo_screenheight()-95)}")
        root.minsize(1000, 665)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), foreground=INK, background=PANEL)
        style.configure("TButton", background="#edf2f6", padding=(9, 6), borderwidth=0)
        style.map("TButton", background=[("active", "#dbe6ef")])
        style.configure("Run.TButton", font=("Segoe UI", 11, "bold"), background=TEAL, foreground="white")
        style.map("Run.TButton", background=[("disabled", "#7c9a9b"), ("active", "#075c55")],
                  foreground=[("disabled", "white")])
        style.configure("TCombobox", arrowcolor=INK, padding=(7, 5), bordercolor=EDGE)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)])
        style.configure("TCheckbutton", padding=(0, 2), background=PANEL)
        style.map("TCheckbutton", background=[("active", "#e7f2f4")])
        style.configure("Treeview", rowheight=27, fieldbackground=PANEL, borderwidth=0)
        style.configure("Treeview.Heading", padding=(4, 5), background="#edf3f7", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(12, 6))
        style.map("TNotebook.Tab", foreground=[("selected", TEAL)], background=[("selected", PANEL)])
        style.configure("Horizontal.TProgressbar", background=TEAL, troughcolor="#dce8ee", thickness=6)

        head = tk.Frame(root, bg=INK, padx=19, pady=11)
        head.pack(fill="x")
        logo = tk.Canvas(head, width=43, height=34, bg=INK, highlightthickness=0)
        logo.pack(side="left", padx=(0, 10))
        for i, size in enumerate((5, 15, 25, 13, 30, 21, 8)):
            logo.create_line(4+i*6, 17-size/2, 4+i*6, 17+size/2, width=3, capstyle="round", fill="#65d2c2")
        tk.Label(head, text="Сравнение диаризации", bg=INK, fg="white",
                 font=("Segoe UI", 16, "bold")).pack(side="left")
        tk.Label(head, text="  V2   /   Вьетнамская речь", bg=INK, fg="#c1d5e6",
                 font=("Segoe UI", 10)).pack(side="left")
        self.setup = ttk.Button(head, text="Пути и модели", command=self.configure)
        self.setup.pack(side="right")
        footer = tk.Frame(root, bg=BG, padx=17, pady=8)
        footer.pack(side="bottom", fill="x")
        self.progress = ttk.Progressbar(footer)
        self.progress.pack(fill="x", side="bottom", pady=(6, 1))
        self.state = tk.StringVar(value="Выберите системы и профиль сравнения")
        tk.Label(footer, textvariable=self.state, anchor="w", bg=BG, fg=MUTED,
                 font=("Segoe UI", 10)).pack(fill="x", expand=True)
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=(13, 2))
        left = tk.Frame(body, bg=PANEL, padx=15, pady=11)
        left.pack(side="left", fill="y", padx=(0, 12))
        self.controls = []
        self.boxes = {}
        for title, opts in (("Записи", PROFILES), ("Режим", MODES)):
            self.subtitle(left, title)
            combo = ttk.Combobox(left, values=list(opts.values()), width=35, state="readonly")
            combo.pack(fill="x", pady=(0, 5))
            combo.current(0)
            combo.bind("<<ComboboxSelected>>", self.sync)
            self.controls.append(combo)
        self.profile, self.mode = self.controls
        self.subtitle(left, "Устройство")
        f = ttk.Frame(left)
        f.pack(fill="x")
        self.device = tk.StringVar(value="cuda")
        self.radios = []
        for value, label in DEVICES.items():
            radio = ttk.Radiobutton(f, text=label, variable=self.device, value=value)
            radio.pack(side="left", padx=(0, 12))
            self.radios.append(radio)
        self.subtitle(left, "Системы")
        self.enabled = {}
        for name, title in NAMES.items():
            v = self.enabled[name] = tk.BooleanVar(value=name in ("v2", "community", "stream"))
            box = self.boxes[name] = ttk.Checkbutton(left, text=title, variable=v)
            box.pack(fill="x")
        buttons = ttk.Frame(left)
        buttons.pack(side="bottom", fill="x", pady=(6, 0))
        self.stop_btn = ttk.Button(buttons, text="Стоп", state="disabled", command=self.stop)
        self.stop_btn.pack(side="right", padx=(8, 0))
        self.go = ttk.Button(buttons, text="Сравнить", style="Run.TButton", command=self.start)
        self.go.pack(side="left", fill="x", expand=True)
        self.hint = tk.StringVar()
        tk.Label(left, textvariable=self.hint, bg=PANEL, fg=MUTED, font=("Segoe UI", 9),
                 wraplength=265, justify="left", anchor="w").pack(fill="x", pady=(6, 0))

        right = tk.Frame(body, bg=PANEL, padx=15, pady=12)
        right.pack(side="left", fill="both", expand=True)
        top = ttk.Frame(right)
        top.pack(fill="x")
        self.pick = ttk.Combobox(top, state="readonly", width=28)
        self.pick.pack(side="left", fill="x", expand=True)
        self.pick.bind("<<ComboboxSelected>>", lambda _: self.show(self.history[self.pick.current()][2]))
        self.folder = ttk.Button(top, text="Папка", state="disabled", command=lambda: self.open(False))
        self.folder.pack(side="right", padx=(7, 0))
        self.report = ttk.Button(top, text="Отчёт HTML", state="disabled", command=lambda: self.open(True))
        self.report.pack(side="right", padx=(7, 0))
        filters = ttk.Frame(right)
        filters.pack(fill="x", pady=(12, 4))
        self.corpus = ttk.Combobox(filters, state="readonly", width=22)
        self.corpus.pack(side="left", padx=(0, 10))
        self.corpus.bind("<<ComboboxSelected>>", self.redraw)
        self.collar = tk.DoubleVar(value=.25)
        for label, c in (("Collar 0,25 с", .25), ("Без collar", 0.)):
            ttk.Radiobutton(filters, variable=self.collar, value=c, text=label,
                            command=self.redraw).pack(side="left", padx=(0, 8))
        self.note = ttk.Label(filters, foreground=MUTED)
        self.note.pack(side="right")
        legend = ttk.Frame(right)
        legend.pack(fill="x", pady=(7, 0))
        ttk.Label(legend, text="Micro DER", font=("Segoe UI", 12, "bold")).pack(side="left")
        for _, name, color in PARTS:
            ttk.Label(legend, text="●", foreground=color, font=("Segoe UI", 13)).pack(side="left", padx=(12, 1))
            ttk.Label(legend, text=name, foreground=MUTED, font=("Segoe UI", 9)).pack(side="left")
        self.chart = tk.Canvas(right, bg=PANEL, highlightthickness=0, height=198, width=350)
        self.chart.pack(fill="both", expand=True, pady=(0, 7))
        self.chart.bind("<Configure>", self.draw)
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)
        panels = [ttk.Frame(self.tabs) for _ in TABS]
        for panel, title in zip(panels, TABS):
            self.tabs.add(panel, text=title)
        columns = [("system", "Система", 178), ("micro_der", "DER, %", 74), ("delta", "Δ, п.п.", 70),
                   ("ci", "95% интервал, п.п.", 148), ("jer", "JER, %", 72), ("count_accuracy", "K, %", 65),
                   ("overlap_der", "DER пер., %", 100), ("overlap_f1", "F1 пер., %", 88), ("miss", "Miss, %", 72), ("fa", "FA, %", 70),
                   ("speaker_error", "Спикер, %", 88), ("macro_der", "Macro, %", 80)]
        self.system_table = table(panels[0], columns)
        self.record_table = table(panels[1], [("recording", "Запись", 258), ("system", "Система", 200),
                                             ("der", "DER, %", 80), ("miss", "Miss, %", 80),
                                             ("fa", "FA, %", 80), ("speaker_error", "Спикер, %", 88),
                                             ("ref_count", "K этал.", 72), ("hyp_count", "K прогн.", 75)])
        self.log = tk.Text(panels[2], font=("Consolas", 10), height=6, width=50, relief="flat",
                           wrap="word", padx=8, pady=6, foreground=INK, state="disabled")
        self.log.pack(fill="both", expand=True)
        self.sync()
        self.reload()
        root.after(160, self.poll)

    def subtitle(self, parent, title):
        ttk.Label(parent, text=title, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(5, 4))

    def selection(self):
        return list(PROFILES)[self.profile.current()], list(MODES)[self.mode.current()]

    def sync(self, event=None):
        profile, mode = self.selection()
        if self.last_mode == "archive" and mode != "archive":
            for name in LEGACY + ("nemotron",):
                self.enabled[name].set(False)
        for radio in self.radios:
            radio.configure(state="disabled" if mode == "archive" else "normal")
        missing = []
        for name, box in self.boxes.items():
            problem = availability(name, profile, mode, self.cfg)
            if problem:
                self.enabled[name].set(False)
                if "Не найден" in problem or "Отсутствует" in problem:
                    missing.append(NAMES[name])
            elif event and mode == "archive" and name not in OURS:
                self.enabled[name].set(True)
            elif event and self.last_mode == "archive" and mode == "compare" and name in ("community", "stream"):
                self.enabled[name].set(True)
            box.configure(state="disabled" if name == "v2" or problem else "normal")
        self.last_mode = mode
        hint = ("Выберите ViNatural или vi-sommelier для архивных внешних систем." if mode == "archive" else
                "GPU использует CUDA и Vulkan. Для pyannote 3.1 и Sortformer используйте CPU.")
        self.hint.set("Проверьте пути • " + ", ".join(missing) if missing else hint)

    def reload(self, wanted=None):
        self.history = runs(self.cfg)
        self.pick.configure(values=[x[1] for x in self.history])
        if self.history:
            index = next((i for i, (_, _, p) in enumerate(self.history) if p == wanted), 0)
            self.pick.current(index)
            self.show(self.history[index][2])
        else:
            self.pick.set("Завершённых сравнений пока нет")
            self.output = None
            self.data = self.files = self.pairs = []
            self.report.configure(state="disabled")
            self.folder.configure(state="disabled")
            self.redraw()

    def show(self, path):
        try:
            data, files, pairs = [read_json(path / (stem + ".json"))
                                  for stem in ("aggregate", "per_recording", "paired")]
        except (OSError, ValueError) as exc:
            messagebox.showerror("Не удалось открыть результаты", str(exc), parent=self.root)
            return
        self.output, self.data, self.files, self.pairs = path, data, files, pairs
        if not self.process:
            self.state.set("Δ DER относительно V2 · Old FT 10. Меньшее значение DER означает меньше ошибок.")
        self.corpora = sorted({r["corpus"] for r in data}, key=lambda v: (v != "ALL", v))
        self.corpus.configure(values=[CORPUS.get(c, c) for c in self.corpora])
        self.corpus.current(0)
        self.report.configure(state="normal" if (path / "report.html").is_file() else "disabled")
        self.folder.configure(state="normal")
        self.redraw()

    def selected_rows(self, rows):
        if not rows:
            return []
        corpus = self.corpora[self.corpus.current()]
        return [r for r in rows if r["collar"] == self.collar.get() and
                (r["corpus"] == corpus or (corpus == "ALL" and rows is self.files))]

    def redraw(self, event=None):
        def tags(i, key):
            return ("ours",) if key == "v2" else (("alt",) if i % 2 else ())
        for widget in (self.system_table, self.record_table):
            widget.delete(*widget.get_children())
        data = self.selected_rows(self.data)
        self.note.configure(text=f"{data[0]['n']} зап.  /  {data[0]['n_groups']} групп" if data else "")
        pairs = {r["system"]: r for r in self.selected_rows(self.pairs)}
        for i, row in enumerate(sorted(data, key=lambda x: (x["micro_der"] is None, x["micro_der"]))):
            key = row["system"]
            p = pairs.get(key, {})
            ci = "—" if p.get("ci_low") is None else (
                f"{display(p['ci_low'], signed=True)} … {display(p['ci_high'], signed=True)}")
            self.system_table.insert("", "end", tags=tags(i, key), values=(
                NAMES[key], display(row["micro_der"]), display(p.get("delta"), signed=True), ci,
                *(display(row[k]) for k in ("jer", "count_accuracy", "overlap_der", "overlap_f1", "miss",
                                           "fa", "speaker_error", "macro_der"))))
        files = sorted(self.selected_rows(self.files), key=lambda r: (r["recording"], r["system"] != "v2"))
        for i, row in enumerate(files):
            self.record_table.insert("", "end", tags=tags(i, row["system"]), values=(
                row["recording"], NAMES[row["system"]], *(display(row[k]) for k in
                ("der", "miss", "fa", "speaker_error")), row["ref_count"], row["hyp_count"]))
        self.draw()

    def draw(self, event=None):
        plot = self.chart
        plot.delete("all")
        data = self.selected_rows(self.data)
        w, h = plot.winfo_width(), plot.winfo_height()
        if not data:
            plot.create_text(w/2, h/2, text="Здесь появятся результаты сравнения", fill=MUTED,
                             font=("Segoe UI", 12))
            return
        scale = max(row["micro_der"] or 0 for row in data) or 1
        data.sort(key=lambda r: (r["micro_der"] is None, r["micro_der"]))
        gap = min(58, (h - 8) / len(data))
        edge = 215
        span = max(10, w - edge - 85)
        for i, row in enumerate(data):
            y, x = 4 + gap * (i + .5), edge
            key = row["system"]
            weight = "bold" if key == "v2" else "normal"
            face = ("Segoe UI", 10 if gap > 22 else 9, weight)
            plot.create_text(1, y, anchor="w", fill=TEAL if key == "v2" else INK,
                             text=NAMES[key], font=face)
            half = min(gap * .29, 11)
            plot.create_rectangle(x, y-half, x+span, y+half, fill=BG, outline="")
            for field, _, color in PARTS:
                width = (row[field] or 0) * span / scale
                if width:
                    plot.create_rectangle(x, y-half, x+width, y+half, fill=color, outline="")
                if width >= 45 and half > 8:
                    plot.create_text(x+width/2, y, fill="white", font=("Segoe UI", 9, "bold"),
                                     text=f"{row[field]*100:.2f}".replace(".", ","))
                x += width
            value = display(row["micro_der"]) + ("%" if row["micro_der"] is not None else "")
            plot.create_text(w-3, y, anchor="e", text=value, font=face, fill=INK)

    def log_line(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self):
        if self.process:
            return
        profile, mode = self.selection()
        choices = [k for k in NAMES if self.enabled[k].get()]
        device = self.device.get()
        if mode != "archive" and device == "cuda" and any(k in LEGACY for k in choices):
            messagebox.showinfo("Устройство", "Установленные pyannote 3.1 и Sortformer работают на CPU. "
                                "Для этого запуска выберите CPU.", parent=self.root)
            return
        uid = time.strftime("%Y%m%d-%H%M%S-") + profile + "-" + uuid.uuid4().hex[:6]
        self.request = Path(self.cfg["output"]) / "runs" / uid
        worker = [str(python_exe()), "-B", "-u", "-m", "research.hybrid_v2.comparison",
                  "--profile", profile, "--mode", mode, "--device", device,
                  "--out", str(self.request), "--systems", *choices]
        try:
            self.process = subprocess.Popen(worker, cwd=PROJECT, env=worker_env(self.cfg),
                                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                            errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            messagebox.showerror("Запуск", str(exc), parent=self.root)
            return
        self.cancelling = False
        self.active_systems = choices
        self.result = None
        self.progress["value"] = 0
        self.state.set("Подготовка сравнения…")
        self.log_line(f"\n{PROFILES[profile]}   /   {MODES[mode]}\n{self.request}")
        for item in [*self.controls, *self.radios, *self.boxes.values(), self.go, self.setup]:
            item.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.tabs.select(2)
        threading.Thread(target=self.listen, args=(self.process,), daemon=True).start()

    def listen(self, worker):
        with worker.stdout as stdout:
            for line in stdout:
                self.queue.put(line.rstrip())
        self.queue.put(worker.wait())

    def poll(self):
        try:
            while True:
                line = self.queue.get_nowait()
                if isinstance(line, int):
                    self.finish(line)
                    if self.pending_close:
                        return
                elif line.startswith("V2_EVENT "):
                    self.handle(json.loads(line[9:]))
                else:
                    self.log_line(line)
        except queue.Empty:
            pass
        if self.cancelling and self.request and self.request.is_dir():
            try:
                (self.request / "stop.request").touch(exist_ok=True)
            except OSError as exc:
                self.pending_close = False
                self.log_line(str(exc))
                self.stop_btn.configure(state="normal")
            self.cancelling = False
        self.root.after(160, self.poll)

    def handle(self, event):
        kind = event["event"]
        if kind == "check":
            self.state.set(f"Проверка исходных файлов   {event['done']} / {event['total']}")
        elif kind == "progress":
            i = self.active_systems.index(event["system"])
            n, total = event["done"], event["total"]
            self.progress["value"] = 100 * (i + n / total) / len(self.active_systems)
            source = {"start": "подготовка", "live": "модель", "cache": "кэш",
                      "v2_feature_replay": "признаки V2", "external_archive": "архив",
                      "v2_archive": "архив V2"}[event["source"]]
            text = f"{NAMES[event['system']]}   ·   {n} / {total}   ·   {source}"
            self.state.set(text)
            if n % 5 == 0 or n in (1, total):
                self.log_line(text)
        elif kind == "info":
            self.state.set(event["text"])
            self.log_line(event["text"])
        elif kind in ("error", "complete", "stopped"):
            self.result = event

    def finish(self, code):
        self.process = None
        self.cancelling = False
        self.stop_btn.configure(state="disabled")
        for item in self.controls:
            item.configure(state="readonly")
        for item in (self.go, self.setup):
            item.configure(state="normal")
        self.sync()
        if self.pending_close:
            self.root.destroy()
            return
        outcome = self.result or {}
        if code == 0 and outcome.get("event") == "complete":
            self.progress["value"] = 100
            self.state.set("Готово. Разность DER рассчитана относительно V2 · Old FT 10.")
            self.log_line(self.state.get())
            self.reload(self.request)
            self.tabs.select(0)
        elif outcome.get("event") == "stopped":
            self.state.set("Запуск остановлен. В режиме с кэшем готовые прогнозы сохраняются.")
            self.log_line(self.state.get())
        else:
            text = outcome.get("text", f"Код завершения {code}. Подробности в журнале.")
            self.log_line(text)
            self.state.set("Оценка прервана. Неполные результаты исключены из сравнения.")
            messagebox.showerror("Сравнение", text[:650], parent=self.root)
        self.request = None

    def stop(self):
        if self.process:
            self.cancelling = True
            self.stop_btn.configure(state="disabled")
            self.state.set("Остановка после текущей записи или пакета…")

    def close(self):
        if self.process is None:
            self.root.destroy()
        elif messagebox.askyesno("Сравнение ещё идёт", "Остановить после текущей записи и закрыть окно?",
                                 parent=self.root):
            self.pending_close = True
            self.stop()

    def open(self, report):
        if self.output:
            try:
                os.startfile(str(self.output / "report.html" if report else self.output))
            except OSError as exc:
                messagebox.showerror("Не удалось открыть", str(exc), parent=self.root)

    def configure(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("Расположение локальных файлов")
        dialog.transient(self.root)
        dialog.grab_set()
        fields = {}
        def browse(entry, is_folder):
            select = filedialog.askdirectory if is_folder else filedialog.askopenfilename
            path = select(parent=dialog)
            if path:
                entry.delete(0, "end")
                entry.insert(0, path)

        sections = ttk.Notebook(dialog)
        sections.pack(fill="both", expand=True, padx=14, pady=14)
        for name, options in [
            ("Проект", [("root", "Архив V2", True), ("assets", "ECAPA · results", True),
                         ("output", "Результаты", True), ("weights", "Веса ECAPA", True),
                         ("segmentation", "Сегментация V2", False), ("python_paths", "PYTHONPATH", None)]),
            ("Community-1 и Nemotron", [("community_python", "Python Community-1", False),
                                      ("community_model", "Каталог Community-1", True),
                                      ("nemotron_exe", "nemo-speech.exe", False),
                                      ("nemotron_model", "Модель Q8", False)]),
            ("Другие системы", [("legacy_models", "Каталог моделей", True),
                                ("pyannote31_python", "Python pyannote 3.1", False),
                                ("sortformer_python", "Python Sortformer", None),
                                ("wsl_distro", "Дистрибутив WSL", None)])]:
            tab = ttk.Frame(sections, padding=12)
            tab.columnconfigure(1, weight=1)
            sections.add(tab, text=name)
            for i, (k, label, directory) in enumerate(options):
                ttk.Label(tab, text=label).grid(row=i, column=0, sticky="w", padx=6)
                entry = fields[k] = ttk.Entry(tab, width=62)
                entry.grid(row=i, column=1, sticky="ew", padx=6, pady=6)
                entry.insert(0, self.cfg.get(k, ""))
                if directory is not None:
                    ttk.Button(tab, text="…", width=4,
                               command=lambda e=entry, d=directory: browse(e, d)).grid(row=i, column=2)

        def save():
            cfg = {**self.cfg, **{k: e.get().strip() for k, e in fields.items()}}
            if not all(Path(cfg[k]).is_absolute() for k in ("assets", "output", "root")):
                messagebox.showerror("Пути", "Укажите абсолютные пути в разделе проекта.", parent=dialog)
                return
            try:
                SETTINGS.parent.mkdir(exist_ok=True)
                dump(SETTINGS, cfg)
            except OSError as exc:
                messagebox.showerror("Сохранение", str(exc), parent=dialog)
                return
            self.cfg = cfg
            dialog.destroy()
            self.sync()
            self.reload()
        ttk.Button(dialog, text="Сохранить", command=save, style="Run.TButton").pack(pady=(0, 12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-ui", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = tk.Tk()
    if args.check_ui:
        root.withdraw()
    try:
        app = Benchmark(root)
        if args.check_ui:
            root.update_idletasks()
            print(json.dumps(dict(systems=len(app.boxes), reports=len(app.history),
                                  rows=len(app.system_table.get_children()), width=root.winfo_reqwidth(),
                                  height=root.winfo_reqheight())))
            root.destroy()
            return
        root.mainloop()
    except Exception as exc:
        if not args.check_ui:
            messagebox.showerror("Diarization Benchmark", str(exc), parent=root)
        raise


if __name__ == "__main__":
    main()
