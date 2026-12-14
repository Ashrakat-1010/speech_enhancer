"""
gui.py -- Simple test bench GUI for the speech-enhancement project.

Put this file next to main.py and run:   python gui.py

Features
  * pick a noisy WAV (and optionally a clean reference for exact SNR)
  * choose method (specsub / wiener) and noise estimator (initial / adaptive)
  * run on one file, or run ALL samples/noisy_*.wav and see a comparison table
  * play the original / enhanced / clean audio directly from the window
  * view the spectrogram inside the window
"""
import os
import queue
import shutil
import subprocess
import sys
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import main as engine          # reuses process_file() / format_result() unchanged


# ------------------------------------------------------------------ audio
class Player:
    """Plays a WAV file without extra libraries (winsound / afplay / aplay)."""

    def __init__(self):
        self.proc = None

    def play(self, path):
        self.stop()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Play", "File not found:\n%s" % path)
            return
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            cmd = None
            if sys.platform == "darwin":
                cmd = ["afplay", path]
            else:
                for tool in ("paplay", "aplay", "play"):
                    if shutil.which(tool):
                        cmd = [tool, path]
                        break
            if cmd is None:
                messagebox.showinfo("Play", "No audio player found. Open the file manually:\n" + path)
                return
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self):
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None


# -------------------------------------------------------------------- app
class App:
    def __init__(self, root):
        self.root = root
        root.title("Speech Enhancement - Test Bench")
        root.geometry("1000x720")
        self.q = queue.Queue()
        self.player = Player()
        self.last = None
        self.photo = None
        self.samples_dir = os.path.join(engine.app_dir(), "samples")

        self.noisy = tk.StringVar()
        self.clean = tk.StringVar()
        self.use_clean = tk.BooleanVar(value=True)
        self.method = tk.StringVar(value="specsub")
        self.noise = tk.StringVar(value="adaptive")
        self.status = tk.StringVar(value="Choose a noisy WAV file, then press Run.")

        self._build()
        self.root.after(100, self._poll)

    # ---------------------------------------------------------- layout
    def _build(self):
        pad = dict(padx=8, pady=4)

        files = ttk.LabelFrame(self.root, text="Files")
        files.pack(fill="x", **pad)
        files.columnconfigure(1, weight=1)

        ttk.Label(files, text="Noisy WAV:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(files, textvariable=self.noisy).grid(row=0, column=1, sticky="ew", **pad)
        ttk.Button(files, text="Browse...", command=self.pick_noisy).grid(row=0, column=2, **pad)

        ttk.Checkbutton(files, text="Clean reference:", variable=self.use_clean).grid(
            row=1, column=0, sticky="w", **pad)
        ttk.Entry(files, textvariable=self.clean).grid(row=1, column=1, sticky="ew", **pad)
        ttk.Button(files, text="Browse...", command=self.pick_clean).grid(row=1, column=2, **pad)

        opts = ttk.LabelFrame(self.root, text="Options")
        opts.pack(fill="x", **pad)
        ttk.Label(opts, text="Method:").pack(side="left", **pad)
        ttk.Radiobutton(opts, text="Spectral subtraction", value="specsub",
                        variable=self.method).pack(side="left", **pad)
        ttk.Radiobutton(opts, text="Wiener (DD)", value="wiener",
                        variable=self.method).pack(side="left", **pad)
        ttk.Separator(opts, orient="vertical").pack(side="left", fill="y", padx=12)
        ttk.Label(opts, text="Noise estimator:").pack(side="left", **pad)
        ttk.Radiobutton(opts, text="Adaptive (min. statistics)", value="adaptive",
                        variable=self.noise).pack(side="left", **pad)
        ttk.Radiobutton(opts, text="Initial silence", value="initial",
                        variable=self.noise).pack(side="left", **pad)

        actions = ttk.Frame(self.root)
        actions.pack(fill="x", **pad)
        self.btn_run = ttk.Button(actions, text="Run on this file", command=self.run_single)
        self.btn_run.pack(side="left", **pad)
        self.btn_batch = ttk.Button(actions, text="Run all samples (demo table)",
                                    command=self.run_batch)
        self.btn_batch.pack(side="left", **pad)
        ttk.Separator(actions, orient="vertical").pack(side="left", fill="y", padx=12)
        ttk.Button(actions, text="\u25B6 Original",
                   command=lambda: self.player.play(self.noisy.get())).pack(side="left", **pad)
        ttk.Button(actions, text="\u25B6 Enhanced", command=self.play_enhanced).pack(side="left", **pad)
        ttk.Button(actions, text="\u25B6 Clean", command=self.play_clean).pack(side="left", **pad)
        ttk.Button(actions, text="\u25A0 Stop", command=self.player.stop).pack(side="left", **pad)

        self.progress = ttk.Progressbar(self.root, mode="indeterminate")
        self.progress.pack(fill="x", padx=8)

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, **pad)
        self.nb = nb

        # tab 1: text result
        t1 = ttk.Frame(nb)
        nb.add(t1, text="Result")
        self.text = tk.Text(t1, height=8, font=("Consolas", 11), wrap="word")
        self.text.pack(fill="both", expand=True)

        # tab 2: spectrogram (scrollable)
        t2 = ttk.Frame(nb)
        nb.add(t2, text="Spectrogram")
        self.canvas = tk.Canvas(t2, background="#222")
        vs = ttk.Scrollbar(t2, orient="vertical", command=self.canvas.yview)
        hs = ttk.Scrollbar(t2, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        vs.pack(side="right", fill="y")
        hs.pack(side="bottom", fill="x")
        self.canvas.pack(fill="both", expand=True)

        # tab 3: batch table
        t3 = ttk.Frame(nb)
        nb.add(t3, text="All samples")
        cols = ("file", "in", "out", "gain")
        self.tree = ttk.Treeview(t3, columns=cols, show="headings")
        for c, w, name in (("file", 320, "File"), ("in", 110, "SNR in (dB)"),
                           ("out", 110, "SNR out (dB)"), ("gain", 110, "Gain (dB)")):
            self.tree.heading(c, text=name)
            self.tree.column(c, width=w, anchor="w" if c == "file" else "e")
        self.tree.pack(fill="both", expand=True)

        ttk.Label(self.root, textvariable=self.status, relief="sunken",
                  anchor="w").pack(fill="x", side="bottom")

    # ---------------------------------------------------------- helpers
    def pick_noisy(self):
        init = self.samples_dir if os.path.isdir(self.samples_dir) else os.getcwd()
        p = filedialog.askopenfilename(title="Choose a noisy WAV", initialdir=init,
                                       filetypes=[("WAV audio", "*.wav")])
        if not p:
            return
        self.noisy.set(p)
        cand = os.path.join(os.path.dirname(p), "clean_speech.wav")
        if os.path.exists(cand) and os.path.basename(p) != "clean_speech.wav":
            self.clean.set(cand)

    def pick_clean(self):
        init = self.samples_dir if os.path.isdir(self.samples_dir) else os.getcwd()
        p = filedialog.askopenfilename(title="Choose the clean reference", initialdir=init,
                                       filetypes=[("WAV audio", "*.wav")])
        if p:
            self.clean.set(p)

    def play_enhanced(self):
        if self.last:
            self.player.play(self.last["out"])
        else:
            messagebox.showinfo("Play", "Run the enhancement first.")

    def play_clean(self):
        self.player.play(self.clean.get())

    def busy(self, on, msg=None):
        state = "disabled" if on else "normal"
        self.btn_run.config(state=state)
        self.btn_batch.config(state=state)
        if on:
            self.progress.start(12)
        else:
            self.progress.stop()
        if msg:
            self.status.set(msg)

    # ---------------------------------------------------------- actions
    def run_single(self):
        path = self.noisy.get().strip()
        if not os.path.isfile(path):
            messagebox.showwarning("Run", "Please choose a valid noisy WAV file.")
            return
        clean = self.clean.get().strip() if self.use_clean.get() else ""
        if clean and not os.path.isfile(clean):
            messagebox.showwarning("Run", "Clean reference file not found.")
            return
        method, noise = self.method.get(), self.noise.get()
        self.busy(True, "Processing %s ..." % os.path.basename(path))

        def work():
            try:
                r = engine.process_file(path, None, method, noise, clean or None, True)
                self.q.put(("single", r))
            except Exception:
                self.q.put(("error", traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def run_batch(self):
        if not os.path.isdir(self.samples_dir):
            messagebox.showwarning("Run all", "samples folder not found:\n" + self.samples_dir)
            return
        files = sorted(f for f in os.listdir(self.samples_dir)
                       if f.startswith("noisy_") and f.endswith(".wav") and "_enhanced" not in f)
        if not files:
            messagebox.showwarning("Run all", "No samples/noisy_*.wav files found.")
            return
        clean = os.path.join(self.samples_dir, "clean_speech.wav")
        clean = clean if os.path.exists(clean) else None
        method, noise = self.method.get(), self.noise.get()
        self.tree.delete(*self.tree.get_children())
        self.nb.select(2)
        self.busy(True, "Running %d files ..." % len(files))

        def work():
            try:
                for f in files:
                    r = engine.process_file(os.path.join(self.samples_dir, f), None,
                                            method, noise, clean, True)
                    self.q.put(("row", (f, "%.2f" % r["snr_in"], "%.2f" % r["snr_out"],
                                        "%+.2f" % (r["snr_out"] - r["snr_in"]))))
                self.q.put(("batch_done", None))
            except Exception:
                self.q.put(("error", traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------- results
    def _poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "single":
                    self.last = data
                    self.text.delete("1.0", "end")
                    self.text.insert("end", engine.format_result(data))
                    self.show_plot(data.get("plot"))
                    self.nb.select(0)
                    self.busy(False, "Done. Use the Play buttons to compare the audio.")
                elif kind == "row":
                    self.tree.insert("", "end", values=data)
                elif kind == "batch_done":
                    self.busy(False, "Finished all samples. Enhanced WAVs are in the samples folder.")
                elif kind == "error":
                    self.busy(False, "Error.")
                    self.text.delete("1.0", "end")
                    self.text.insert("end", data)
                    self.nb.select(0)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def show_plot(self, path):
        self.canvas.delete("all")
        if not path or not os.path.exists(path):
            self.canvas.create_text(20, 20, anchor="nw", fill="white",
                                    text="No spectrogram (is matplotlib installed?)")
            return
        self.photo = tk.PhotoImage(file=path)
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.config(scrollregion=(0, 0, self.photo.width(), self.photo.height()))


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
