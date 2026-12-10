# ==============================================================
#   SPAMSHIELD  ·  Spam / Ham message detector (Tkinter GUI)
#   TF-IDF + Logistic Regression  ·  Designed & built by Tanisha Patel
# ==============================================================
#
#   Put this file in the same folder as "spam.csv" and run it.
#   If the CSV is not found, a window will ask you to pick it.
#
#   Needs: pandas, numpy, scikit-learn, matplotlib
# ==============================================================

import math
import os
import random
import re
import sys
import webbrowser
import datetime as dt
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, font as tkfont

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score)



APP_NAME = "SpamShield"
AUTHOR = "Tanisha Patel"
GITHUB_URL = "https://github.com/tanisha-patel77"
INITIALS = "".join(w[0] for w in AUTHOR.split())[:2].upper()
CSV_NAME = "spam.csv"

# ---------------- design tokens ----------------
W, H = 1280, 824
BG = "#07080c"
CARD = "#11141b"
CARD_2 = "#191d27"
HOVER = "#252a38"
BORDER = "#232836"
TEXT = "#eef1f7"
MUTED = "#8d93a4"
FAINT = "#596074"
INK = "#07080c"
ACCENT = "#7c9cff"
VIOLET = "#b18cff"
PINK = "#ff7ac6"
CYAN = "#5eead4"
TIP_BG = "#232838"
GRAD = [ACCENT, VIOLET, PINK]

SPAM_C = "#ff5c7a"
SPAM_GRAD = ["#ffb199", "#ff5c7a", "#ff3d9a"]
HAM_C = "#3ee8a0"
HAM_GRAD = ["#a7f3d0", "#3ee8a0", "#22d3ee"]
YELLOW = "#facc15"

EXAMPLES = [
    ("Prize scam", "WINNER!! As a valued customer you have been selected to "
                   "receive a £900 prize reward! To claim call 09061701461. Claim code "
                   "KL341. Valid 12 hours only."),
    ("Free entry", "URGENT! Your mobile number has won a FREE entry to our "
                   "weekly competition. Text WIN to 80086 now to claim your cash prize!"),
    ("Lunch plans", "Hey, are we still meeting for lunch tomorrow at 1? "
                    "Let me know if you want me to pick you up on the way."),
    ("Lecture notes", "Can you send me the notes from today's lecture? "
                      "I missed the last part because my bus was late."),
]
PLACEHOLDER = ("Paste or type the email / message you received here…\n\n"
               "Tip: press Ctrl + Enter to scan.")


# ==============================================================
#   MODEL  (same steps as the original project)
# ==============================================================

def train_model(path):
    df = pd.read_csv(path, encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "message"]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    X = df["message"]
    y = df["label"]

    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    X = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return {
        "model": model, "vectorizer": vectorizer,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "cm": confusion_matrix(y_test, y_pred),
        "n": len(df), "n_spam": int(df["label"].sum()),
        "n_train": X_train.shape[0], "n_test": X_test.shape[0],
        "vocab": len(vectorizer.vocabulary_),
    }


# ==============================================================
#   HELPERS
# ==============================================================

def mix(c1, c2, t):
    t = min(max(t, 0.0), 1.0)
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def ramp(t, stops):
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return mix(stops[i], stops[i + 1], t - i)


def ease(t):
    return 1 - (1 - t) ** 3


def rr_points(x, y, w, h, r):
    r = max(0.5, min(r, w / 2, h / 2))
    x2, y2 = x + w, y + h
    return [x + r, y, x + r, y, x2 - r, y, x2 - r, y, x2, y, x2, y + r,
            x2, y + r, x2, y2 - r, x2, y2 - r, x2, y2, x2 - r, y2,
            x2 - r, y2, x + r, y2, x + r, y2, x, y2, x, y2 - r, x, y2 - r,
            x, y + r, x, y + r, x, y]


SHIELD = [(0.5, 0.0), (0.92, 0.13), (1.0, 0.16), (1.0, 0.52), (0.82, 0.9),
          (0.5, 1.12), (0.18, 0.9), (0.0, 0.52), (0.0, 0.16), (0.08, 0.13)]


# ==============================================================
#   APP
# ==============================================================

class SpamShield(tk.Tk):

    # ============ window & primitives ============
    def __init__(self, csv_path):
        super().__init__()
        self.csv_path = csv_path
        self.withdraw()
        dpi = self.winfo_fpixels("1i") / 96
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.S = max(0.55, min(dpi, sw * 0.96 / W, (sh - 90) / H))
        w, h = int(W * self.S), int(H * self.S)
        self.title(f"{APP_NAME}  ·  Spam Message Detector  ·  by {AUTHOR}")
        self.configure(bg=BG)
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 2 - 30)}")
        self.resizable(False, False)
        self.cv = tk.Canvas(self, width=w, height=h, bg=BG,
                            highlightthickness=0)
        self.cv.pack(fill="both", expand=True)

        families = set(tkfont.families())
        self.family = next((f for f in (
            "Segoe UI Variable Display", "Segoe UI", "SF Pro Display",
            "Helvetica Neue", "Inter", "Helvetica", "Arial")
                            if f in families), "TkDefaultFont")
        self._fonts = {}
        self._anims = {}
        self.ready = False
        self.frame = 0
        self.history = []
        self.result = None
        self.meter_p = 0.5
        self.scanning = False
        self.glow_items = []

        self.deiconify()
        self.draw_background()
        self.make_particles()
        self.tick()
        self.after(80, self.splash)

    def P(self, *v):
        return [x * self.S for x in v]

    def F(self, size, bold=False):
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = tkfont.Font(
                family=self.family, size=-max(1, round(size * self.S)),
                weight="bold" if bold else "normal")
        return self._fonts[key]

    def measure(self, text, size, bold=False):
        return self.F(size, bold).measure(text) / self.S

    def fit(self, text, size, bold, width):
        if self.measure(text, size, bold) <= width:
            return text
        while text and self.measure(text + "…", size, bold) > width:
            text = text[:-1]
        return text + "…"

    def rr(self, x, y, w, h, r, fill="", outline="", width=1, tags=()):
        return self.cv.create_polygon(
            self.P(*rr_points(x, y, w, h, r)), smooth=True, splinesteps=10,
            fill=fill, outline=outline,
            width=width * self.S if outline else 0, tags=tags)

    def poly(self, pts, fill, tags=(), outline="", width=1, smooth=False):
        return self.cv.create_polygon(self.P(*pts), fill=fill, tags=tags,
                                      outline=outline, smooth=smooth,
                                      width=width * self.S if outline else 0)

    def tx(self, x, y, text, size=12, bold=False, fill=TEXT, anchor="nw",
           tags=(), width=None):
        kw = {"width": width * self.S} if width else {}
        return self.cv.create_text(x * self.S, y * self.S, text=text,
                                   font=self.F(size, bold), fill=fill,
                                   anchor=anchor, tags=tags, **kw)

    def gtext(self, x, y, text, size, bold, colours, tags=(), anchor="w"):
        total = self.measure(text, size, bold)
        x0 = (x - total / 2 if anchor == "center" else
              x - total if anchor == "e" else x)
        n = max(1, len(text) - 1)
        for i, ch in enumerate(text):
            if ch != " ":
                self.tx(x0 + self.measure(text[:i], size, bold), y, ch, size,
                        bold, ramp(i / n, colours), "w", tags)
        return total

    def ln(self, pts, fill, width=1, tags=(), dash=None, **kw):
        if dash:
            kw["dash"] = dash
        kw.setdefault("capstyle", "round")
        return self.cv.create_line(self.P(*pts), fill=fill,
                                   width=width * self.S, tags=tags,
                                   joinstyle="round", **kw)

    def gline(self, x0, x1, y, colours, width, tags=(), steps=30):
        ids = []
        for i in range(steps):
            a = x0 + (x1 - x0) * i / steps
            b = x0 + (x1 - x0) * (i + 1) / steps
            ids.append(self.ln([a, y, b + 0.6, y],
                               ramp(i / (steps - 1), colours), width, tags,
                               capstyle="butt"))
        return ids

    def ov(self, cx, cy, r, fill="", outline="", width=1, tags=()):
        return self.cv.create_oval(
            self.P(cx - r, cy - r, cx + r, cy + r), fill=fill,
            outline=outline, width=width * self.S if outline else 0,
            tags=tags)

    def arc(self, cx, cy, r, start, extent, color, width, tags=()):
        return self.cv.create_arc(
            self.P(cx - r, cy - r, cx + r, cy + r), start=start,
            extent=extent, style="arc", outline=color, width=width * self.S,
            tags=tags)

    def caps(self, x, y, text, tags, anchor="w", fill=MUTED):
        return self.tx(x, y, text.upper(), 9, True, fill, anchor, tags)

    def animate(self, name, frames, fn, done=None, delay=16):
        if name in self._anims:
            self.after_cancel(self._anims.pop(name))

        def step(i=1):
            fn(ease(i / frames))
            if i < frames:
                self._anims[name] = self.after(delay, step, i + 1)
            else:
                self._anims.pop(name, None)
                if done:
                    done()
        step()

    def card(self, x, y, w, h, tag, title=None):
        self.rr(x + 2, y + 6, w, h, 18, fill="#030405", tags=tag)
        self.rr(x, y, w, h, 18, fill=CARD, outline=BORDER, tags=tag)
        ids = self.gline(x + 22, x + w - 22, y + 0.8, GRAD, 1.6, tag, 24)
        for i, item in enumerate(ids):
            fade = 1 - abs(i / (len(ids) - 1) - 0.5) * 2
            self.cv.itemconfig(item, fill=mix(BORDER, self.cv.itemcget(
                item, "fill"), 0.25 + 0.75 * fade))
        if title:
            self.caps(x + 24, y + 24, title, tag)

    def button(self, x, y, w, h, text, cmd, tags, primary=False):
        tag = f"btn_{x}_{y}"
        T = tags + (tag, "click")
        if primary:
            glow = self.rr(x - 3, y - 3, w + 6, h + 6, (h + 6) / 2,
                           fill=mix(CARD, VIOLET, .25), tags=T)
            segs = []
            n = 24
            for i in range(n):  # gradient fill
                sx = x + w * i / n
                segs.append(self.cv.create_rectangle(
                    *self.P(sx, y, sx + w / n + 0.6, y + h),
                    fill=ramp(i / (n - 1), GRAD), width=0, tags=T))
            # round the ends
            self.ov(x + h / 2, y + h / 2, h / 2, fill=GRAD[0], tags=T)
            self.ov(x + w - h / 2, y + h / 2, h / 2, fill=GRAD[-1], tags=T)
            self.cv.create_rectangle(*self.P(x + h / 2, y, x + w - h / 2,
                                             y + h), fill="", width=0, tags=T)
            for i, s in enumerate(segs):
                sx = x + w * i / n
                if sx < x + h / 2 - 1 or sx > x + w - h / 2:
                    self.cv.itemconfig(s, state="hidden")
            label = self.tx(x + w / 2, y + h / 2, text, 13, True, INK,
                            "center", T)
            self.cv.tag_bind(tag, "<Enter>", lambda e: self.cv.itemconfig(
                glow, fill=mix(CARD, VIOLET, .55)))
            self.cv.tag_bind(tag, "<Leave>", lambda e: self.cv.itemconfig(
                glow, fill=mix(CARD, VIOLET, .25)))
        else:
            bg = self.rr(x, y, w, h, h / 2, fill=CARD_2, outline=BORDER,
                         tags=T)
            label = self.tx(x + w / 2, y + h / 2, text, 11.5, True, TEXT,
                            "center", T)
            self.cv.tag_bind(tag, "<Enter>", lambda e: self.cv.itemconfig(
                bg, fill=HOVER, outline=mix(BORDER, ACCENT, .5)))
            self.cv.tag_bind(tag, "<Leave>", lambda e: self.cv.itemconfig(
                bg, fill=CARD_2, outline=BORDER))
        self.cv.tag_bind(tag, "<Button-1>", lambda e: cmd())
        return label

    def shield(self, cx, cy, w, fill, tags, outline="", width=1):
        h = w * 1.12
        pts = [c for px, py in SHIELD for c in (cx - w / 2 + px * w,
                                                cy - h / 2 + py * h / 1.12)]
        return self.poly(pts, fill, tags, outline, width, smooth=True)

    def draw_background(self):
        self.cv.create_rectangle(0, 0, W * self.S, H * self.S, fill=BG,
                                 width=0, tags="bg")
        for cx, cy, R, col, st in ((100, 0, 640, "#1b2860", .85),
                                   (1280, 840, 620, "#3a1a4a", .7)):
            for i in range(44):
                t = i / 43
                r = R * (1 - t)
                if r > 2:
                    self.ov(cx, cy, r, fill=mix(BG, col, st * t ** 1.7),
                            tags="bg")

    def make_particles(self, n=55):
        self.particles = []
        for _ in range(n):
            x, y = random.uniform(0, W), random.uniform(0, H)
            c = mix(BG, random.choice((ACCENT, VIOLET, PINK, TEXT)),
                    random.uniform(.25, .65))
            item = self.ov(x, y, random.choice((.8, 1, 1.3, 1.7)), fill=c,
                           tags="particle")
            self.particles.append([item, y, random.uniform(.12, .45)])
        self.cv.tag_raise("particle", "bg")

    def logo(self, x, y, s, tags):
        w = s * 0.92
        h = w * 1.12
        cx, cy = x + s / 2, y + s / 2
        self.shield(cx, cy, w, ACCENT, tags)
        self.poly([c for px, py in SHIELD for c in
                   (cx - w / 2 + max(px, .5) * w, cy - h / 2 + py * h / 1.12)],
                  VIOLET, tags, smooth=True)
        # envelope
        ex, ey, ew, eh = x + s * .27, y + s * .33, s * .46, s * .32
        self.rr(ex, ey, ew, eh, s * .04, fill="#ffffff", tags=tags)
        self.ln([ex + 2, ey + 2, ex + ew / 2, ey + eh * .58, ex + ew - 2,
                 ey + 2], VIOLET, max(1, s * .045), tags)

    def github_logo(self, cx, cy, r, tags):
        self.ov(cx, cy, r, fill=TEXT, tags=tags)
        self.poly([cx - r * .55, cy - r * .2, cx - r * .5, cy - r * .78,
                   cx - r * .15, cy - r * .45, cx + r * .15, cy - r * .45,
                   cx + r * .5, cy - r * .78, cx + r * .55, cy - r * .2,
                   cx + r * .5, cy + r * .3, cx + r * .2, cy + r * .5,
                   cx + r * .2, cy + r * .95, cx - r * .2, cy + r * .95,
                   cx - r * .2, cy + r * .5, cx - r * .5, cy + r * .3],
                  CARD_2, tags)

    # ============ splash ============
    def splash(self):
        T, cx, cy = "splash", W / 2, 270
        self.spin = []
        for r, col, w in ((78, ACCENT, 4), (92, VIOLET, 2.5), (106, PINK, 1.5)):
            self.arc(cx, cy, r, 90, 359.9, mix(BG, col, .12), w, T)
            self.spin.append(self.arc(cx, cy, r, 90, 100, col, w, T))
        self.logo(cx - 40, cy - 42, 80, T)
        self.scanbar = self.ln([cx - 46, cy - 40, cx + 46, cy - 40],
                               mix(CYAN, "#ffffff", .3), 2, T)
        self.gtext(cx, cy + 150, APP_NAME, 48, True, [TEXT, ACCENT, VIOLET],
                   T, "center")
        self.tx(cx, cy + 192, "AI-powered spam message detector", 15, False,
                MUTED, "center", T)
        self.caps(cx, cy + 230, "A machine learning project by", T, "center",
                  FAINT)
        self.type_name(0)
        self.bar_segs = self.gline(cx - 200, cx + 200, cy + 300, GRAD, 4, T, 60)
        bgl = self.ln([cx - 200, cy + 300, cx + 200, cy + 300], CARD_2, 4, T)
        self.cv.tag_lower(bgl, self.bar_segs[0])
        for s in self.bar_segs:
            self.cv.itemconfig(s, state="hidden")
        self.status = self.tx(cx, cy + 320, "", 11, False, MUTED, "n", T)
        self.bar_frac = 0.0
        self.spin_splash()
        self.run_steps([("Loading the message dataset", None),
                        ("Building the TF-IDF vocabulary", None),
                        ("Training logistic regression", self.step_train),
                        ("Evaluating on unseen test messages", None),
                        ("Arming the shield", None)], 0)

    def type_name(self, i):
        self.cv.delete("splashname")
        if i:
            self.gtext(W / 2, 534, AUTHOR[:i] + ("|" if i < len(AUTHOR)
                                                 else ""), 24, True, GRAD,
                       ("splash", "splashname"), "center")
        if i < len(AUTHOR):
            self.after(70, self.type_name, i + 1)

    def spin_splash(self):
        if not self.cv.find_withtag("splash"):
            return
        for k, item in enumerate(self.spin):
            start = float(self.cv.itemcget(item, "start")) + (6, -4, 3)[k]
            self.cv.itemconfig(item, start=start % 360)
        y = 230 + 80 * (0.5 + 0.5 * math.sin(self.frame / 6))
        self.cv.coords(self.scanbar, *self.P(W / 2 - 34, y, W / 2 + 34, y))
        self.after(16, self.spin_splash)

    def run_steps(self, steps, i):
        msg, fn = steps[i]
        self.cv.itemconfig(self.status, text=msg + "…")

        def work():
            try:
                if fn:
                    fn()
            except Exception as exc:
                messagebox.showerror("Something went wrong", str(exc))
                self.destroy()
                return
            start, end = self.bar_frac, (i + 1) / len(steps)

            def bar(t):
                self.bar_frac = start + (end - start) * t
                k = int(len(self.bar_segs) * self.bar_frac)
                for j, s in enumerate(self.bar_segs):
                    self.cv.itemconfig(s, state="normal" if j < k else "hidden")

            nxt = ((lambda: self.run_steps(steps, i + 1)) if i + 1 < len(steps)
                   else (lambda: self.after(450, self.start_dashboard)))
            self.animate("bar", 24, bar, nxt)

        self.after(240, work)

    def step_train(self):
        self.r = train_model(self.csv_path)
        m = self.r["model"]
        names = self.r["vectorizer"].get_feature_names_out()
        self.names = names
        self.coef = m.coef_[0]
        order = np.argsort(-self.coef)
        self.spam_words = [(names[i], self.coef[i]) for i in order[:16]]
        print(f"Model trained  |  accuracy {self.r['accuracy']:.4f}")

    # ============ dashboard ============
    def start_dashboard(self):
        self.cv.delete("splash")
        self.build_header()
        self.build_composer()
        self.build_result()
        self.build_model_card()
        self.build_vocab()
        self.build_history()
        self.build_footer()
        self.slide_in(["hdr", "c0", "c2", "c1", "c3", "c4", "ftr"],
                      self.on_ready)

    def slide_in(self, tags, done, dist=30, frames=20, stagger=3):
        off = {t: dist for t in tags}
        for t in tags:
            self.cv.move(t, 0, dist * self.S)
        total = frames + stagger * (len(tags) - 1)

        def step(i=1):
            for k, t in enumerate(tags):
                local = min(max((i - k * stagger) / frames, 0), 1)
                new = dist * (1 - ease(local))
                self.cv.move(t, 0, (new - off[t]) * self.S)
                off[t] = new
            if i < total:
                self.after(16, step, i + 1)
            else:
                done()
        step()

    def build_header(self):
        T = "hdr"
        self.logo(24, 22, 52, T)
        self.gtext(90, 38, APP_NAME, 26, True, [TEXT, ACCENT, VIOLET], T)
        tw = self.measure(APP_NAME, 26, True)
        self.tx(98 + tw, 41, "Spam Message Detector", 13, True, MUTED, "w", T)
        self.tx(91, 64, "Paste an email or SMS you received and find out if "
                        "it's spam  ·  TF-IDF + Logistic Regression", 11.5, False,
                FAINT, "w", T)

        name_w = max(self.measure(AUTHOR, 14, True),
                     self.measure("CRAFTED BY", 9, True))
        gh_w = self.measure("GitHub", 11, True) + 58
        pw = 12 + 36 + 12 + name_w + 18 + gh_w
        px = W - 24 - pw
        G = (T, "github", "click")
        badge = self.rr(px, 22, pw, 52, 26, fill=CARD, outline=BORDER, tags=G)
        for i in range(36):
            self.arc(px + 32, 48, 18, i * 10, 10.6,
                     ramp(i / 35, GRAD + [ACCENT]), 3, G)
        self.ov(px + 32, 48, 14, fill=CARD_2, tags=G)
        self.gtext(px + 32, 48, INITIALS, 12, True, [ACCENT, PINK], G,
                   "center")
        self.tx(px + 62, 31, "CRAFTED BY", 9, True, FAINT, "nw", G)
        self.gtext(px + 62, 55, AUTHOR, 14, True, [TEXT, ACCENT, VIOLET], G)
        gx = px + pw - gh_w
        self.ln([gx, 32, gx, 64], BORDER, 1, G)
        gh_bg = self.rr(gx + 8, 33, gh_w - 16, 30, 15, fill=CARD_2, tags=G)
        self.github_logo(gx + 26, 48, 8, G)
        gh_txt = self.tx(gx + 39, 48, "GitHub", 11, True, TEXT, "w", G)
        self.tx(gx + gh_w - 16, 44, "↗", 9, True, MUTED, "e", G)

        def hover(on):
            self.cv.itemconfig(badge, outline=ACCENT if on else BORDER)
            self.cv.itemconfig(gh_bg, fill=HOVER if on else CARD_2)
            self.cv.itemconfig(gh_txt, fill=ACCENT if on else TEXT)
            self.cv.delete("ghtip")
            if on:
                tip = GITHUB_URL.replace("https://", "")
                tw = self.measure(tip, 10, True) + 22
                self.rr(W - 24 - tw, 80, tw, 22, 8, fill=TIP_BG,
                        outline=BORDER, tags="ghtip")
                self.tx(W - 24 - tw / 2, 91, tip, 10, True, TEXT, "center",
                        "ghtip")
        self.cv.tag_bind("github", "<Button-1>",
                         lambda e: webbrowser.open(GITHUB_URL))
        self.cv.tag_bind("github", "<Enter>", lambda e: hover(True))
        self.cv.tag_bind("github", "<Leave>", lambda e: hover(False))

        label = f"Shield active  ·  {self.r['accuracy'] * 100:.1f}% accurate"
        cw = self.measure(label, 10.5, True) + 46
        sx = px - cw - 12
        self.rr(sx, 32, cw, 32, 16, fill=CARD, outline=BORDER, tags=T)
        self.ov(sx + 18, 48, 4, fill=HAM_C, tags=(T, "onlinedot"))
        self.tx(sx + 30, 48, label, 10.5, True, TEXT, "w", T)

    def build_composer(self):
        T = ("c0",)
        self.card(24, 96, 736, 346, "c0", "Message to scan")
        self.tx(736, 120, "from an email, SMS or chat", 9.5, False, FAINT,
                "e", T)
        self.input_frame = self.rr(46, 136, 692, 208, 14, fill=CARD_2,
                                   outline=BORDER, tags=T)
        self.button(48, 358, 176, 40, "Scan message", self.scan, T, True)
        self.button(236, 362, 86, 32, "Paste", self.paste, T)
        self.button(330, 362, 78, 32, "Clear", self.clear, T)
        self.live_txt = self.tx(736, 370, "", 10.5, True, MUTED, "e", T)
        self.count_txt = self.tx(736, 388, "", 9.5, False, FAINT, "e", T)
        self.caps(48, 422, "Try an example", T, fill=FAINT)
        x = 48 + self.measure("TRY AN EXAMPLE", 9, True) + 12
        for i, (label, msg) in enumerate(EXAMPLES):
            col = SPAM_C if i < 2 else HAM_C
            w = self.measure(label, 10, True) + 30
            tag = f"ex{i}"
            bg = self.rr(x, 411, w, 22, 11, fill=CARD_2, outline=BORDER,
                         tags=T + (tag, "click"))
            self.ov(x + 11, 422, 3, fill=col, tags=T + (tag, "click"))
            self.tx(x + 19, 422, label, 10, True, MUTED, "w",
                    T + (tag, "click"))
            self.cv.tag_bind(tag, "<Button-1>",
                             lambda e, m=msg: self.load_text(m, scan=True))
            self.cv.tag_bind(tag, "<Enter>", lambda e, b=bg:
            self.cv.itemconfig(b, fill=HOVER))
            self.cv.tag_bind(tag, "<Leave>", lambda e, b=bg:
            self.cv.itemconfig(b, fill=CARD_2))
            x += w + 6

    def build_result(self):
        T = "c1"
        self.card(24, 458, 736, 338, T, "Scan result")
        self.result_time = self.tx(736, 482, "", 9.5, False, FAINT, "e", T)

    def build_model_card(self):
        T = "c2"
        r = self.r
        self.card(776, 96, 480, 380, T, "Model performance")
        cx, cy, rad = 846, 196, 52
        n = 90
        self.acc_segs = []
        for i in range(n):
            self.arc(cx, cy, rad, 90 - i * 4, -4.4, CARD_2, 12, T)
        for i in range(n):
            self.acc_segs.append(self.arc(cx, cy, rad, 90 - i * 4, -4.4,
                                          ramp(i / (n - 1), [CYAN] + GRAD),
                                          12, T))
            self.cv.itemconfig(self.acc_segs[-1], state="hidden")
        self.acc_txt = self.tx(cx, cy - 6, "0%", 21, True, TEXT, "center", T)
        self.tx(cx, cy + 16, "accuracy", 9.5, False, MUTED, "center", T)
        acc = r["accuracy"] * 100
        grade, col = (("Excellent", HAM_C) if acc >= 95 else
                      ("Very good", ACCENT) if acc >= 90 else
                      ("Good", YELLOW) if acc >= 80 else ("Needs work",
                                                          SPAM_C))
        self.rr(920, 152, self.measure(grade, 11, True) + 30, 24, 12,
                fill=mix(CARD, col, .15), tags=T)
        self.ov(933, 164, 3.5, fill=col, tags=T)
        self.tx(942, 164, grade, 11, True, col, "w", T)
        self.tx(920, 186, f"Correct on {acc:.1f}% of {r['n_test']:,} test "
                          f"messages it never saw while learning. Trained on "
                          f"{r['n_train']:,} messages with a {r['vocab']:,}-word "
                          "vocabulary.", 10, False, MUTED, "nw", T, width=310)

        tw = (432 - 16) / 3
        for i, (label, val, note) in enumerate((
                ("Precision", r["precision"], "flagged spam that was spam"),
                ("Recall", r["recall"], "of all spam that was caught"),
                ("F1 score", r["f1"], "balance of the two"))):
            x = 800 + i * (tw + 8)
            self.rr(x, 266, tw, 64, 12, fill=CARD_2, outline=BORDER, tags=T)
            self.caps(x + 12, 281, label, T, fill=FAINT)
            self.tx(x + 12, 300, f"{val * 100:.1f}%", 16, True, TEXT, "w", T)
            self.tx(x + 12, 318, note, 8.5, False, MUTED, "w", T)

        # confusion matrix
        self.caps(800, 344, "Confusion matrix  ·  test set", T)
        cm = r["cm"]
        gx0, gy0, cw, ch = 900, 368, 162, 44
        self.tx(gx0 + cw / 2, gy0 - 2, "Predicted ham", 9, True, FAINT, "s", T)
        self.tx(gx0 + cw * 1.5 + 6, gy0 - 2, "Predicted spam", 9, True, FAINT,
                "s", T)
        labels = (("Actual ham", 0), ("Actual spam", 1))
        tot = cm.sum()
        for row, (lab, i) in enumerate(labels):
            y = gy0 + row * (ch + 6)
            self.tx(800, y + ch / 2, lab, 10, True, MUTED, "w", T)
            for j in range(2):
                x = gx0 + j * (cw + 6)
                v = cm[i, j]
                good = i == j
                c = HAM_C if good else SPAM_C
                strength = 0.12 + 0.35 * (v / tot) ** 0.4
                self.rr(x, y, cw, ch, 10, fill=mix(CARD_2, c, strength),
                        outline=mix(CARD_2, c, .35), tags=T)
                self.tx(x + 14, y + ch / 2 - 1, f"{v:,}", 16, True, TEXT,
                        "w", T)
                note = ("correct" if good else
                        ("false alarm" if j == 1 else "missed spam"))
                self.tx(x + cw - 12, y + ch / 2, note, 9.5, False,
                        mix(TEXT, c, .4), "e", T)

    def build_vocab(self):
        T = "c3"
        self.card(776, 492, 480, 148, T, "Words that scream spam")
        self.tx(1232, 516, "strongest spam signals the model learned", 9,
                False, FAINT, "e", T)
        x, y = 800, 536
        top = self.spam_words[0][1]
        for word, wgt in self.spam_words:
            size = 9.5 + 3.5 * (wgt / top)
            w = self.measure(word, size, True) + 20
            if x + w > 1232:
                x, y = 800, y + 32
                if y > 600:
                    break
            t = wgt / top
            self.rr(x, y, w, 26, 13, fill=mix(CARD, SPAM_C, .1 + .2 * t),
                    outline=mix(CARD, SPAM_C, .25 + .35 * t), tags=T)
            self.tx(x + w / 2, y + 13, word, size, True,
                    mix(TEXT, SPAM_C, .25 + .4 * t), "center", T)
            x += w + 6

    def build_history(self):
        T = "c4"
        self.card(776, 656, 480, 140, T, "Recent scans")
        self.history_empty = self.tx(1016, 728, "Your scans will appear here",
                                     10.5, False, FAINT, "center", T)

    def build_footer(self):
        T = "ftr"
        x = 26
        yr = f"© {dt.date.today().year} "
        self.tx(x, 810, yr, 9.5, False, FAINT, "w", T)
        x += self.measure(yr, 9.5) + 2
        self.gtext(x, 810, AUTHOR, 9.5, True, GRAD, T)
        x += self.measure(AUTHOR, 9.5, True) + 6
        self.tx(x, 810, f"·  {APP_NAME}  ·  TF-IDF + Logistic Regression  ·",
                9.5, False, FAINT, "w", T)
        x += self.measure(f"·  {APP_NAME}  ·  TF-IDF + Logistic Regression  · ",
                          9.5) + 4
        self.tx(x, 810, GITHUB_URL.replace("https://", "") + " ↗", 9.5, True,
                ACCENT, "w", (T, "ghlink", "click"))
        self.cv.tag_bind("ghlink", "<Button-1>",
                         lambda e: webbrowser.open(GITHUB_URL))
        self.tx(1254, 810, f"Dataset: {self.r['n']:,} messages  ·  "
                           f"{self.r['n_spam']:,} spam", 9.5, False, FAINT, "e", T)

    # ============ live layer ============
    def on_ready(self):
        self.ready = True
        S = self.S
        self.text = tk.Text(self, wrap="word", bg=CARD_2, fg=TEXT,
                            insertbackground=ACCENT, relief="flat",
                            borderwidth=0, highlightthickness=0,
                            font=self.F(13), padx=int(10 * S),
                            pady=int(8 * S), undo=True,
                            selectbackground=mix(CARD_2, ACCENT, .5),
                            selectforeground=TEXT, spacing2=int(3 * S))
        self.cv.create_window(*self.P(56, 144), window=self.text, anchor="nw",
                              width=672 * S, height=192 * S, tags="c0")
        self.text.tag_configure("ph", foreground=FAINT)
        self.text.tag_configure("scan", background=mix(CARD_2, CYAN, .22))
        self.text.tag_configure("spamw", background=mix(CARD_2, SPAM_C, .35),
                                foreground="#ffffff")
        self.text.tag_configure("hamw", background=mix(CARD_2, HAM_C, .3),
                                foreground="#ffffff")
        self.show_placeholder()
        self.text.bind("<FocusIn>", self.on_focus_in)
        self.text.bind("<FocusOut>", self.on_focus_out)
        self.text.bind("<KeyRelease>", lambda e: self.schedule_live())
        self.text.bind("<Control-Return>", lambda e: (self.scan(), "break")[1])
        self.text.bind("<<Paste>>", lambda e: self.after(10,
                                                         self.schedule_live))
        self.cv.bind("<Motion>", self.on_motion)
        self.animate("acc", 50, self.draw_acc)
        self.draw_empty_result()
        self.update_live()

    def draw_acc(self, t):
        k = int(len(self.acc_segs) * self.r["accuracy"] * t)
        for j, s in enumerate(self.acc_segs):
            self.cv.itemconfig(s, state="normal" if j < k else "hidden")
        self.cv.itemconfig(self.acc_txt,
                           text=f"{self.r['accuracy'] * 100 * t:.1f}%")

    # ---------- text helpers ----------
    def has_placeholder(self):
        return bool(self.text.tag_ranges("ph"))

    def show_placeholder(self):
        self.text.delete("1.0", "end")
        self.text.insert("1.0", PLACEHOLDER, "ph")

    def on_focus_in(self, _):
        self.cv.itemconfig(self.input_frame, outline=ACCENT)
        if self.has_placeholder():
            self.text.delete("1.0", "end")

    def on_focus_out(self, _):
        self.cv.itemconfig(self.input_frame, outline=BORDER)
        if not self.get_text():
            self.show_placeholder()

    def get_text(self):
        if self.has_placeholder():
            return ""
        return self.text.get("1.0", "end").strip()

    def load_text(self, msg, scan=False):
        self.text.delete("1.0", "end")
        self.text.insert("1.0", msg)
        self.update_live()
        if scan:
            self.scan()

    def paste(self):
        try:
            clip = self.clipboard_get()
        except tk.TclError:
            clip = ""
        if clip:
            self.load_text(clip)

    def clear(self):
        self.show_placeholder()
        self.update_live()
        self.draw_empty_result()

    def schedule_live(self):
        if "live" in self._anims:
            self.after_cancel(self._anims.pop("live"))
        self._anims["live"] = self.after(150, self.update_live)

    def update_live(self):
        self._anims.pop("live", None)
        msg = self.get_text()
        words = len(msg.split())
        self.cv.itemconfig(self.count_txt,
                           text=f"{words} words  ·  {len(msg)} characters")
        if not msg:
            self.cv.itemconfig(self.live_txt, text="Live estimate appears "
                                                   "as you type", fill=FAINT)
            return
        p = self.r["model"].predict_proba(
            self.r["vectorizer"].transform([msg]))[0][1]
        col = SPAM_C if p >= 0.5 else HAM_C
        self.cv.itemconfig(self.live_txt, text=f"● Live estimate: "
                                               f"{p * 100:.0f}% spam", fill=col)

    # ---------- scanning ----------
    def scan(self):
        if not self.ready or self.scanning:
            return
        msg = self.get_text()
        if not msg:
            self.flash_input()
            return
        self.scanning = True
        for tag in ("spamw", "hamw", "scan"):
            self.text.tag_remove(tag, "1.0", "end")
        self.draw_analyzing()
        lines = int(self.text.index("end-1c").split(".")[0])
        # visual lines: sweep across display lines using the "scan" tag
        total = max(lines, 1)
        steps = ["Splitting the message into words", "Turning words into "
                                                     "TF-IDF numbers", "Running logistic regression",
                 "Weighing the evidence"]

        def sweep(i=0):
            self.text.tag_remove("scan", "1.0", "end")
            frac = i / 26
            if i <= 26:
                # highlight a moving band of characters
                n = len(msg)
                a = int(n * frac)
                b = min(n, a + max(12, n // 6))
                self.text.tag_add("scan", f"1.0+{a}c", f"1.0+{b}c")
                self.cv.itemconfig(self.stage_txt,
                                   text=steps[min(3, i * 4 // 27)] + "…")
                k = int(len(self.prog_segs) * frac)
                for j, s in enumerate(self.prog_segs):
                    self.cv.itemconfig(s, state="normal" if j < k else
                    "hidden")
                self.after(28, sweep, i + 1)
            else:
                self.text.tag_remove("scan", "1.0", "end")
                self.finish_scan(msg)
        sweep()

    def flash_input(self):
        def f(t):
            self.cv.itemconfig(self.input_frame, outline=mix(
                SPAM_C, BORDER, t))
        self.animate("flash", 30, f)
        self.cv.itemconfig(self.live_txt, text="Type or paste a message "
                                               "first", fill=SPAM_C)

    def explain(self, msg):
        vec = self.r["vectorizer"].transform([msg])
        idx = vec.indices
        contrib = vec.data * self.coef[idx]
        order = np.argsort(-np.abs(contrib))[:8]
        return [(self.names[idx[i]], contrib[i]) for i in order]

    def finish_scan(self, msg):
        self.scanning = False
        vec = self.r["vectorizer"].transform([msg])
        p = float(self.r["model"].predict_proba(vec)[0][1])
        is_spam = int(self.r["model"].predict(vec)[0]) == 1
        words = self.explain(msg)
        # highlight words inside the message
        for w, c in words:
            tag = "spamw" if c > 0 else "hamw"
            start = "1.0"
            while True:
                pos = self.text.search(rf"\m{re.escape(w)}\M", start,
                                       stopindex="end", regexp=True,
                                       nocase=True)
                if not pos:
                    break
                end = f"{pos}+{len(w)}c"
                self.text.tag_add(tag, pos, end)
                start = end
        self.result = {"p": p, "spam": is_spam, "words": words, "msg": msg}
        self.history.insert(0, self.result)
        self.history = self.history[:4]
        self.draw_result()
        self.draw_history()

    # ---------- result card ----------
    def clear_result(self):
        self.cv.delete("res")

    def draw_empty_result(self):
        self.clear_result()
        T = ("c1", "res")
        self.shield(392, 590, 96, CARD_2, T, outline=BORDER, width=2)
        self.ln([370, 590, 414, 590], FAINT, 3, T)
        self.tx(392, 668, "Waiting for a message", 15, True, TEXT, "center",
                T)
        self.tx(392, 692, "Paste a message above and press Scan, or tap an "
                          "example to see the shield in action.", 11, False, MUTED,
                "center", T)
        self.cv.itemconfig(self.result_time, text="")

    def draw_analyzing(self):
        self.clear_result()
        T = ("c1", "res")
        self.shield(392, 590, 96, mix(CARD, ACCENT, .2), T, outline=ACCENT,
                    width=2)
        self.res_spin = self.arc(392, 590, 70, 90, 120, CYAN, 3, T)
        self.tx(392, 672, "Scanning…", 16, True, TEXT, "center", T)
        self.stage_txt = self.tx(392, 698, "", 11, False, MUTED, "center", T)
        self.prog_segs = self.gline(232, 552, 724, GRAD, 4, T, 40)
        for s in self.prog_segs:
            self.cv.itemconfig(s, state="hidden")

    def draw_result(self):
        self.clear_result()
        T = ("c1", "res")
        res = self.result
        p, spam = res["p"], res["spam"]
        col = SPAM_C if spam else HAM_C
        grad = SPAM_GRAD if spam else HAM_GRAD
        conf = p if spam else 1 - p
        self.cv.itemconfig(self.result_time, text="scanned at " +
                                                  dt.datetime.now().strftime("%I:%M:%S %p")
                           .lstrip("0"))

        # shield with glow
        sx, sy = 104, 570
        self.glow_items = []
        for g in range(5, 0, -1):
            self.glow_items.append(self.shield(
                sx, sy, 92 + g * 6, mix(CARD, col, .05 * (6 - g)), T))
        self.shield(sx, sy, 92, col, T)
        self.shield(sx + 4, sy - 2, 74, mix(col, "#ffffff", .18), T)
        if spam:
            self.ln([sx - 16, sy - 16, sx + 16, sy + 16], INK, 7, T)
            self.ln([sx + 16, sy - 16, sx - 16, sy + 16], INK, 7, T)
        else:
            self.ln([sx - 19, sy + 1, sx - 5, sy + 15, sx + 20, sy - 14],
                    INK, 7, T)

        # verdict text
        self.caps(176, 512, "Verdict", T, fill=FAINT)
        title = "SPAM DETECTED" if spam else "LOOKS SAFE  ·  HAM"
        self.gtext(176, 544, title, 30, True, grad, T)
        sub = ("This message shows classic spam patterns. Don't click links, "
               "call numbers or share personal details."
               if spam else "This reads like a normal, everyday message. "
                            "No strong spam signals were found.")
        self.tx(176, 568, sub, 11, False, MUTED, "nw", T, width=420)

        # confidence ring
        rx, ry = 690, 548
        n = 60
        self.arc(rx, ry, 40, 90, -359.9, CARD_2, 9, T)
        ring = []
        for i in range(n):
            ring.append(self.arc(rx, ry, 40, 90 - i * 6, -6.5,
                                 ramp(i / (n - 1), grad), 9, T))
            self.cv.itemconfig(ring[-1], state="hidden")
        ring_txt = self.tx(rx, ry - 4, "0%", 15, True, TEXT, "center", T)
        self.tx(rx, ry + 13, "sure", 9, False, MUTED, "center", T)

        # spam-o-meter
        self.caps(48, 626, "Spam-o-meter", T, fill=FAINT)
        self.tx(736, 626, f"spam probability  {p * 100:.1f}%", 10, True,
                col, "e", T)
        mx0, mx1, my = 48, 736, 648
        self.gline(mx0, mx1, my, [HAM_C, YELLOW, SPAM_C], 10, T, 60)
        self.ov(mx0, my, 5, fill=HAM_C, tags=T)
        self.ov(mx1, my, 5, fill=SPAM_C, tags=T)
        mid = (mx0 + mx1) / 2
        self.ln([mid, my - 9, mid, my + 9], CARD, 2, T)
        self.tx(mx0, my + 14, "SAFE", 8.5, True, mix(TEXT, HAM_C, .4), "nw",
                T)
        self.tx(mid, my + 14, "50%", 8.5, True, FAINT, "n", T)
        self.tx(mx1, my + 14, "SPAM", 8.5, True, mix(TEXT, SPAM_C, .4), "ne",
                T)

        start_p = self.meter_p

        def anim(t):
            k = int(n * conf * t)
            for j, s in enumerate(ring):
                self.cv.itemconfig(s, state="normal" if j < k else "hidden")
            self.cv.itemconfig(ring_txt, text=f"{conf * 100 * t:.0f}%")
            self.meter_p = start_p + (p - start_p) * t
            x = mx0 + (mx1 - mx0) * self.meter_p
            self.cv.delete("needle")
            NT = ("c1", "res", "needle")
            self.poly([x - 8, my - 18, x + 8, my - 18, x, my - 7], TEXT, NT)
            self.ov(x, my, 8, fill=TEXT, tags=NT)
            self.ov(x, my, 4, fill=col, tags=NT)
        self.animate("result", 40, anim)

        # why
        self.caps(48, 690, "Why the model thinks so", T, fill=FAINT)
        self.tx(736, 690, "highlighted in your message", 9, False, FAINT,
                "e", T)
        x, y = 48, 704
        words = res["words"]
        if not words:
            self.tx(48, 716, "None of these words are in the model's "
                             "vocabulary, so it relied on its default leaning.", 10.5,
                    False, MUTED, "nw", T)
        top = max((abs(c) for _, c in words), default=1)
        for w, c in words:
            wc = SPAM_C if c > 0 else HAM_C
            arrow = "▲ spam" if c > 0 else "▼ ham"
            label = f"{w}"
            wv = self.measure(label, 11, True) + self.measure(arrow, 8.5, True) \
                 + 34
            if x + wv > 736:
                x, y = 48, y + 34
                if y > 750:
                    break
            t = abs(c) / top
            self.rr(x, y, wv, 28, 14, fill=mix(CARD, wc, .1 + .18 * t),
                    outline=mix(CARD, wc, .3 + .3 * t), tags=T)
            self.tx(x + 12, y + 14, label, 11, True, TEXT, "w", T)
            self.tx(x + wv - 12, y + 14, arrow, 8.5, True,
                    mix(TEXT, wc, .55), "e", T)
            x += wv + 6

    def draw_history(self):
        self.cv.delete("hist")
        self.cv.itemconfig(self.history_empty, state="hidden")
        T = ("c4", "hist")
        for i, h in enumerate(self.history[:3]):
            y = 704 + i * 30
            col = SPAM_C if h["spam"] else HAM_C
            tag = f"hist{i}"
            bg = self.rr(800, y - 12, 432, 26, 9, fill=CARD_2,
                         tags=T + (tag, "click"))
            self.ov(814, y + 1, 4, fill=col, tags=T + (tag, "click"))
            self.tx(826, y + 1, self.fit(h["msg"].replace("\n", " "), 10.5,
                                         False, 270), 10.5, False, TEXT, "w",
                    T + (tag, "click"))
            v = "SPAM" if h["spam"] else "HAM"
            self.tx(1222, y + 1, f"{v}  ·  {h['p'] * 100:.0f}%", 10, True, col,
                    "e", T + (tag, "click"))
            self.cv.tag_bind(tag, "<Button-1>",
                             lambda e, m=h["msg"]: self.load_text(m, True))
            self.cv.tag_bind(tag, "<Enter>", lambda e, b=bg:
            self.cv.itemconfig(b, fill=HOVER))
            self.cv.tag_bind(tag, "<Leave>", lambda e, b=bg:
            self.cv.itemconfig(b, fill=CARD_2))

    # ============ loop & events ============
    def on_motion(self, e):
        cur = self.cv.find_withtag("current")
        hand = bool(cur and "click" in self.cv.gettags(cur[0]))
        self.cv.config(cursor="hand2" if hand else "")

    def tick(self):
        self.frame += 1
        S = self.S
        for p in self.particles:
            item, y, vy = p
            p[1] = y - vy
            dy = -vy
            if p[1] < -4:
                p[1] += H + 8
                dy += H + 8
            self.cv.move(item, 0, dy * S)
        if self.ready:
            self.cv.itemconfig("onlinedot", fill=HAM_C if (self.frame // 24)
                                                          % 2 else mix(CARD, HAM_C, .4))
            if self.cv.find_withtag("res") and getattr(self, "res_spin", None) \
                    and self.scanning:
                st = float(self.cv.itemcget(self.res_spin, "start")) - 12
                self.cv.itemconfig(self.res_spin, start=st % 360)
            if self.result and not self.scanning and self.glow_items:
                col = SPAM_C if self.result["spam"] else HAM_C
                ph = 0.5 + 0.5 * math.sin(self.frame / 8)
                for g, item in enumerate(self.glow_items):
                    k = 5 - g
                    self.cv.itemconfig(item, fill=mix(
                        CARD, col, (.03 + .03 * ph) * (6 - k)))
        self.after(33, self.tick)


# ==============================================================
#   START-UP
# ==============================================================

def find_csv():
    for folder in (Path(__file__).parent, Path(os.getcwd())):
        path = folder / CSV_NAME
        if path.exists():
            return str(path)
    tmp = tk.Tk()
    tmp.withdraw()
    path = filedialog.askopenfilename(
        title=f"Select {CSV_NAME}",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
    tmp.destroy()
    return path or None


def main():
    try:  # crisp text on high-resolution Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    path = find_csv()
    if not path:
        sys.exit("No dataset selected.")
    SpamShield(path).mainloop()


if __name__ == "__main__":
    main()
