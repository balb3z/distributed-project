"""Look of the application (Role 8): palette, fonts and ttk styles.

Page background is a soft blue-grey, every group of controls sits on a white "card", and
colour is used with intent: indigo = primary action and selection, teal = success / finish,
rose = stop and faults, amber and violet for the live resource tiles."""
import tkinter as tk
from tkinter import ttk, font as tkfont

# --- palette: deep plum, purple and pink -----------------------------------
NAVY = "#2b1140"          # sidebar
PLUM = "#3b1a56"          # sidebar: hover / selected row
INK = "#2a1b3d"           # body text and table headings
INDIGO = "#8b2fc9"        # primary: buttons, selection, section titles
INDIGO_DARK = "#73239f"
INDIGO_SOFT = "#f3e4fb"   # selected rows, hover tint
VIOLET = "#9333ea"
TEAL = "#c2185b"          # secondary action (deep pink)
TEAL_DARK = "#9d144a"
SKY = "#a855f7"
AMBER = "#db2777"
ORANGE = "#ec4899"
ROSE = "#e11d48"
ROSE_DARK = "#be123c"
GREEN = "#16a34a"
SLATE = "#7c6a8a"

BG = "#faf5fd"            # page
CARD = "#ffffff"
BORDER = "#e7d6f3"
TEXT = INK
MUTED = "#8b7a9b"
ACCENT = INDIGO
GOOD = "#15803d"
BAD = "#be123c"
WARN = "#b45309"
BANNER_BAD = "#db2777"
BANNER_GOOD = "#16a34a"
STRIPE = "#fcf6ff"


def apply(root: tk.Tk) -> dict:
    """Sets the ttk theme and returns the fonts the screens use."""
    style = ttk.Style(root)
    style.theme_use("clam")                      # the only built-in theme that honours custom colours everywhere

    families = set(tkfont.families())
    family = next((f for f in ("Segoe UI", "Inter", "SF Pro Text", "Helvetica Neue", "Noto Sans", "DejaVu Sans")
                   if f in families), None)
    for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont"):
        f = tkfont.nametofont(name)
        f.configure(size=11, **({"family": family} if family else {}))
    base = tkfont.nametofont("TkDefaultFont")
    fonts = {"base": base, "bold": base.copy(), "title": base.copy(), "big": base.copy(), "small": base.copy(),
             "label": base.copy(), "nav": base.copy(), "mono": tkfont.nametofont("TkFixedFont").copy()}
    fonts["bold"].configure(weight="bold")
    fonts["label"].configure(weight="bold")
    fonts["nav"].configure(size=12, weight="bold")
    fonts["title"].configure(size=19, weight="bold")
    fonts["big"].configure(size=20, weight="bold")
    fonts["small"].configure(size=10, weight="bold")
    fonts["mono"].configure(size=10)

    root.configure(bg=BG)
    root.option_add("*TCombobox*Listbox.background", CARD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", INDIGO)
    root.option_add("*TCombobox*Listbox.selectForeground", "white")
    root.option_add("*TCombobox*Listbox.font", base)

    # --- frames and labels (Page = on the blue-grey page, Card = on a white card) ---
    style.configure(".", background=BG, foreground=TEXT, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                    troughcolor="#ead9f6", focuscolor=BG, selectbackground=INDIGO, selectforeground="white")
    for kind, bg in (("Page", BG), ("Card", CARD)):
        style.configure(f"{kind}.TFrame", background=bg)
        style.configure(f"{kind}.TLabel", background=bg, foreground=TEXT, font=fonts["label"])
        style.configure(f"{kind}Muted.TLabel", background=bg, foreground=MUTED, font=fonts["base"])
        style.configure(f"{kind}Err.TLabel", background=bg, foreground=BAD)
        style.configure(f"{kind}.TCheckbutton", background=bg, foreground=TEXT, font=fonts["base"])
        style.map(f"{kind}.TCheckbutton", background=[("active", bg)])
        style.configure(f"{kind}.TRadiobutton", background=bg, foreground=TEXT, font=fonts["base"])
        style.map(f"{kind}.TRadiobutton", background=[("active", bg)])
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=TEXT, font=fonts["label"])
    style.configure("TPanedwindow", background=BG)
    style.configure("Card.TLabelframe", background=CARD, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                    relief="solid", borderwidth=1)
    style.configure("Card.TLabelframe.Label", background=BG, foreground=INDIGO, font=fonts["bold"])
    style.configure("TLabelframe", background=CARD, bordercolor=BORDER, relief="solid", borderwidth=1)
    style.configure("TLabelframe.Label", background=BG, foreground=INDIGO, font=fonts["bold"])
    style.configure("Tile.TFrame", background=CARD, bordercolor=BORDER, relief="solid", borderwidth=1)
    style.configure("TileName.TLabel", background=CARD, foreground=MUTED, font=fonts["small"])
    style.configure("TileValue.TLabel", background=CARD, foreground=TEXT, font=fonts["big"])

    # --- inputs ---
    for w in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(w, fieldbackground=CARD, background=CARD, foreground=TEXT, bordercolor=BORDER,
                        lightcolor=CARD, darkcolor=CARD, padding=7, arrowcolor=INDIGO, insertcolor=TEXT)
        style.map(w, bordercolor=[("focus", INDIGO), ("hover", "#d8b4fe")], lightcolor=[("focus", INDIGO)],
                  darkcolor=[("focus", INDIGO)],
                  fieldbackground=[("disabled", "#eef1f6"), ("readonly", CARD)],
                  foreground=[("disabled", "#94a3b8")])
    style.map("TCombobox", background=[("active", INDIGO_SOFT), ("readonly", CARD)])
    style.configure("TSpinbox", arrowsize=12)

    # --- buttons ---
    def button(name, bg, active, fg="white", border=None):
        style.configure(name, background=bg, foreground=fg, bordercolor=border or bg, lightcolor=bg, darkcolor=bg,
                        focuscolor=bg, padding=(16, 9), relief="flat", borderwidth=1, font=fonts["bold"])
        style.map(name, background=[("disabled", "#e5e7eb"), ("pressed", active), ("active", active)],
                  foreground=[("disabled", "#9ca3af")], bordercolor=[("disabled", "#e5e7eb"), ("active", active)],
                  lightcolor=[("disabled", "#e5e7eb"), ("active", active)],
                  darkcolor=[("disabled", "#e5e7eb"), ("active", active)])
    button("TButton", CARD, INDIGO_SOFT, fg=INDIGO_DARK, border=BORDER)
    button("Accent.TButton", INDIGO, INDIGO_DARK)
    button("Stop.TButton", ROSE, ROSE_DARK)
    button("Teal.TButton", TEAL, TEAL_DARK)
    style.configure("Accent.TButton", padding=(34, 12))
    style.configure("Stop.TButton", padding=(34, 12))

    # --- tabs ---
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 4, 0, 0))
    style.configure("TNotebook.Tab", background="#efe0f8", foreground=MUTED, padding=(24, 11), borderwidth=0,
                    font=fonts["bold"], lightcolor="#efe0f8", bordercolor="#efe0f8")
    style.map("TNotebook.Tab", background=[("selected", CARD), ("active", "#f7ecfd")],
              foreground=[("selected", INDIGO), ("active", INDIGO_DARK)],
              lightcolor=[("selected", INDIGO)], bordercolor=[("selected", BORDER)],
              expand=[("selected", (0, 0, 0, 2))])

    # --- progress, table, scrollbars ---
    style.configure("Horizontal.TProgressbar", background=INDIGO, troughcolor="#ead9f6", bordercolor="#ead9f6",
                    lightcolor=INDIGO, darkcolor=INDIGO, thickness=18)
    style.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=TEXT, rowheight=30,
                    font=fonts["base"],
                    borderwidth=0, bordercolor=BORDER)
    style.map("Treeview", background=[("selected", INDIGO_SOFT)], foreground=[("selected", NAVY)])
    style.configure("Treeview.Heading", background=INK, foreground="white", font=fonts["bold"], relief="flat",
                    padding=(6, 9), bordercolor=INK, lightcolor=INK, darkcolor=INK)
    style.map("Treeview.Heading", background=[("active", INDIGO_DARK)])
    for orient in ("Vertical", "Horizontal"):
        style.configure(f"{orient}.TScrollbar", background="#dcc4ee", troughcolor=BG, bordercolor=BG,
                        arrowcolor=INDIGO, lightcolor="#dcc4ee", darkcolor="#dcc4ee", gripcount=0)
        style.map(f"{orient}.TScrollbar", background=[("active", "#c084fc")])
    return fonts


# widget style -> its Page / Card variant
_LABELS = {"": "{}.TLabel", "Muted.TLabel": "{}Muted.TLabel", "Err.TLabel": "{}Err.TLabel"}


def autowrap(label, parent=None, margin: int = 30) -> None:
    """Makes a label wrap at the width of its container."""
    parent = parent or label.master
    parent.bind("<Configure>", lambda e: label.configure(wraplength=max(140, e.width - margin)), add="+")


def skin(widget, card: bool = False) -> None:
    """Gives every widget below `widget` the right background: white inside a LabelFrame (card),
    page colour elsewhere. Widgets with a custom style, and anything marked `_noskin`, are kept."""
    for c in widget.winfo_children():
        if getattr(c, "_noskin", False):
            continue
        cls, inner = c.winfo_class(), card
        try:
            st = str(c.cget("style"))
        except tk.TclError:
            st = None                              # plain tk widget: it has no style option
        kind = "Card" if card else "Page"
        try:
            if cls == "TLabelframe":
                c.configure(style="Card.TLabelframe")
                inner = True
            elif cls == "TFrame" and st == "":
                c.configure(style=f"{kind}.TFrame")
            elif cls == "TLabel" and st in _LABELS:
                c.configure(style=_LABELS[st].format(kind))
            elif cls in ("TCheckbutton", "TRadiobutton") and st == "":
                c.configure(style=f"{kind}.{cls}")
            elif cls == "Frame":                   # tk.Frame (matplotlib toolbar)
                c.configure(bg=CARD if card else BG)
            elif cls in ("Label", "Button", "Checkbutton") and st is None:
                bg = CARD if card else BG
                try:
                    c.configure(bg=bg, highlightbackground=bg)
                    if cls != "Label":
                        c.configure(activebackground=INDIGO_SOFT)
                except tk.TclError:
                    pass
        except tk.TclError:
            pass
        skin(c, inner)
