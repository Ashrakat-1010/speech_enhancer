"""Simple, user-focused GUI for SpeechEnhancer.

Workflow: choose a WAV file -> enhance -> listen to the result -> optionally save it.
The enhanced preview is kept in the system temporary directory until the user
chooses Save enhanced audio.
"""
import os
import queue
import shutil
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import main as engine


class AudioPlayer:
    def play(self, path):
        self.stop()
        if not path or not os.path.isfile(path):
            messagebox.showwarning("Audio", "Audio file could not be found.")
            return
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            import subprocess
            import shutil as _shutil
            command = ["afplay", path] if sys.platform == "darwin" else None
            if command is None:
                player = next((p for p in ("paplay", "aplay", "play") if _shutil.which(p)), None)
                if player:
                    command = [player, path]
            if not command:
                messagebox.showinfo("Audio", "No audio player was found on this computer.")
                return
            self.proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self):
        self.proc = getattr(self, "proc", None)
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)
        elif self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None


class App:
    BG = "#F4F7FB"
    CARD = "#FFFFFF"
    TEXT = "#17243A"
    MUTED = "#66758A"
    ACCENT = "#176B87"
    GREEN = "#16845B"

    def __init__(self, root):
        self.root = root
        self.root.title("Speech Enhancer")
        self.root.geometry("760x570")
        self.root.minsize(640, 500)
        self.root.configure(bg=self.BG)
        self.queue = queue.Queue()
        self.player = AudioPlayer()
        self.input_path = ""
        self.preview_path = ""
        self.is_busy = False

        self.method = tk.StringVar(value="wiener")
        self.file_label = tk.StringVar(value="No audio file selected")
        self.status = tk.StringVar(value="Choose an audio file to get started.")
        self._style()
        self._build()
        self.root.after(100, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=self.BG)
        style.configure("Card.TFrame", background=self.CARD)
        style.configure("TLabel", background=self.BG, foreground=self.TEXT, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=self.CARD, foreground=self.MUTED, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=self.BG, foreground=self.TEXT,
                        font=("Segoe UI", 22, "bold"))
        style.configure("Subtitle.TLabel", background=self.BG, foreground=self.MUTED,
                        font=("Segoe UI", 10))
        style.configure("CardTitle.TLabel", background=self.CARD, foreground=self.TEXT,
                        font=("Segoe UI", 12, "bold"))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"),
                        padding=(18, 11), background=self.ACCENT, foreground="white")
        style.map("Primary.TButton", background=[("active", "#10566D"), ("disabled", "#AAB8C4")])
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 8))
        style.configure("TRadiobutton", background=self.CARD, foreground=self.TEXT,
                        font=("Segoe UI", 10))
        style.configure("Horizontal.TProgressbar", troughcolor="#E7EDF3", background=self.ACCENT)

    def _build(self):
        outer = ttk.Frame(self.root, padding=(30, 24, 30, 18))
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Speech Enhancer", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Reduce background noise from your audio in three simple steps.",
                  style="Subtitle.TLabel").pack(anchor="w", pady=(3, 20))

        # Step 1: select source
        file_card = ttk.Frame(outer, style="Card.TFrame", padding=18)
        file_card.pack(fill="x", pady=(0, 12))
        ttk.Label(file_card, text="1. Choose your audio", style="CardTitle.TLabel").pack(anchor="w")
        row = ttk.Frame(file_card, style="Card.TFrame")
        row.pack(fill="x", pady=(12, 4))
        ttk.Label(row, textvariable=self.file_label, style="Muted.TLabel").pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse for audio…", command=self.choose_file).pack(side="right")
        ttk.Label(file_card, text="Supported format: WAV", style="Muted.TLabel").pack(anchor="w", pady=(4, 0))

        # Step 2: enhancement method, kept optional and simple
        method_card = ttk.Frame(outer, style="Card.TFrame", padding=18)
        method_card.pack(fill="x", pady=(0, 12))
        ttk.Label(method_card, text="2. Enhancement method", style="CardTitle.TLabel").pack(anchor="w")
        methods = ttk.Frame(method_card, style="Card.TFrame")
        methods.pack(anchor="w", pady=(10, 0))
        ttk.Radiobutton(methods, text="Recommended", value="specsub", variable=self.method).pack(side="left", padx=(0, 24))
        ttk.Radiobutton(methods, text="Wiener", value="wiener", variable=self.method).pack(side="left")
        ttk.Label(method_card, text="You can keep the recommended option if you are not sure.",
                  style="Muted.TLabel").pack(anchor="w", pady=(7, 0))

        self.run_button = ttk.Button(outer, text="Enhance audio", style="Primary.TButton",
                                     command=self.enhance, state="disabled")
        self.run_button.pack(fill="x", pady=(2, 12))
        self.progress = ttk.Progressbar(outer, mode="indeterminate")
        self.progress.pack(fill="x", pady=(0, 12))

        # Step 3: preview and optional save
        self.result_card = ttk.Frame(outer, style="Card.TFrame", padding=18)
        self.result_card.pack(fill="both", expand=True)
        ttk.Label(self.result_card, text="3. Listen to your result", style="CardTitle.TLabel").pack(anchor="w")
        self.result_message = ttk.Label(self.result_card, text="Your enhanced audio will appear here after processing.",
                                        style="Muted.TLabel", wraplength=640)
        self.result_message.pack(anchor="w", pady=(8, 14))
        controls = ttk.Frame(self.result_card, style="Card.TFrame")
        controls.pack(fill="x")
        self.play_input_button = ttk.Button(controls, text="▶ Listen to original", command=self.play_original, state="disabled")
        self.play_input_button.pack(side="left", padx=(0, 8))
        self.play_output_button = ttk.Button(controls, text="▶ Listen to enhanced", command=self.play_preview, state="disabled")
        self.play_output_button.pack(side="left")
        self.save_button = ttk.Button(controls, text="Save enhanced audio…", command=self.save_result,
                                      state="disabled")
        self.save_button.pack(side="right")

        status = tk.Label(self.root, textvariable=self.status, anchor="w", padx=14, pady=8,
                          bg="#E8EEF4", fg=self.MUTED, font=("Segoe UI", 9))
        status.pack(fill="x", side="bottom")

    def choose_file(self):
        path = filedialog.askopenfilename(
            title="Choose audio to enhance",
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")])
        if not path:
            return
        self.input_path = path
        self.file_label.set(os.path.basename(path))
        self.run_button.config(state="normal")
        self.play_input_button.config(state="normal")
        self._clear_preview()
        self.status.set("Audio selected. Press Enhance audio when you are ready.")

    def enhance(self):
        if self.is_busy:
            return
        if not self.input_path or not os.path.isfile(self.input_path):
            messagebox.showwarning("Choose audio", "Please choose a WAV file first.")
            return
        self.is_busy = True
        self.run_button.config(state="disabled")
        self.save_button.config(state="disabled")
        self.play_output_button.config(state="disabled")
        self.result_message.config(text="Enhancing your audio… This may take a moment.")
        self.status.set("Processing audio. Please wait…")
        self.progress.start(12)
        method = self.method.get()

        def worker():
            preview = None
            try:
                fd, preview = tempfile.mkstemp(prefix="speech_enhanced_", suffix=".wav")
                os.close(fd)
                result = engine.process_file(
    self.input_path,
    preview,
    method,
    "adaptive",
    None,
    False
                )
                self.queue.put(("success", result, preview))
            except Exception as exc:
                if preview and os.path.exists(preview):
                    try:
                        os.remove(preview)
                    except OSError:
                        pass
                self.queue.put(("error", str(exc), None))

        threading.Thread(target=worker, daemon=True).start()

    def _poll(self):
        try:
            while True:
                item = self.queue.get_nowait()
                kind, data, path = item
                self.is_busy = False
                self.progress.stop()
                self.run_button.config(state="normal" if self.input_path else "disabled")
                if kind == "success":
                    self._clear_preview()
                    self.preview_path = path
                    duration = data.get("duration", 0)
                    rate = data.get("sr", 0)
                    elapsed = data.get("time", 0)
                    self.result_message.config(
                        text="Your audio is ready. Listen to it below. If you like the result, save a copy to your computer.\n\n"
                             f"Duration: {duration:.1f} seconds    •    Sample rate: {rate:,} Hz    •    Processing: {elapsed:.2f} seconds")
                    self.play_output_button.config(state="normal")
                    self.save_button.config(state="normal")
                    self.status.set("Enhancement complete. The result has not been saved yet.")
                else:
                    self.result_message.config(text="We couldn't process this file.\n\n" + str(data))
                    self.status.set("Processing failed. Choose another file or try again.")
                    messagebox.showerror("Enhancement failed", str(data))
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def play_original(self):
        if self.input_path:
            self.player.play(self.input_path)

    def play_preview(self):
        if self.preview_path:
            self.player.play(self.preview_path)

    def save_result(self):
        if not self.preview_path or not os.path.isfile(self.preview_path):
            messagebox.showinfo("Save audio", "Enhance an audio file first.")
            return
        base = os.path.splitext(os.path.basename(self.input_path))[0]
        path = filedialog.asksaveasfilename(
            title="Save enhanced audio",
            initialfile=base + "_enhanced.wav",
            defaultextension=".wav",
            filetypes=[("WAV audio", "*.wav")])
        if not path:
            return
        try:
            self.player.stop()
            shutil.copy2(self.preview_path, path)
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status.set("Saved enhanced audio to " + path)
        messagebox.showinfo("Saved", "Your enhanced audio was saved successfully.")

    def _clear_preview(self):
        self.player.stop()
        if self.preview_path and os.path.isfile(self.preview_path):
            try:
                os.remove(self.preview_path)
            except OSError:
                pass
        self.preview_path = ""
        self.play_output_button.config(state="disabled")
        self.save_button.config(state="disabled")
        self.result_message.config(text="Your enhanced audio will appear here after processing.")

    def _close(self):
        self.player.stop()
        if self.preview_path and os.path.isfile(self.preview_path):
            try:
                os.remove(self.preview_path)
            except OSError:
                pass
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
