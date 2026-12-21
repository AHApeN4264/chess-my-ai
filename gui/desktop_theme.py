import ctypes
import os
import tkinter as tk
from tkinter import ttk


BG = "#151515"
SURFACE = "#1e1e1f"
RAISED = "#292929"
BORDER = "#383838"
TEXT = "#efede8"
MUTED = "#aaa69e"
ACCENT = "#d4b575"
ACCENT_HOVER = "#e5c88d"
INK = "#211a0e"
DANGER = "#e18480"


def set_dark_caption(window):
    if os.name != "nt":
        return False
    try:
        from ctypes import wintypes
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        dwm = ctypes.WinDLL("dwmapi", use_last_error=True)
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        dwm.DwmSetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD,
                                              ctypes.c_void_p, wintypes.DWORD]
        dwm.DwmSetWindowAttribute.restype = ctypes.c_long
        hwnd = user32.GetAncestor(window.winfo_id(), 2)
        if not hwnd:
            return False
        dark = ctypes.c_int(1)
        result = dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))
        if result != 0:
            result = dwm.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(dark), ctypes.sizeof(dark))
        for attribute, color in ((35, 0x151515), (36, 0xe8edef), (34, 0x303030)):
            value = ctypes.c_uint32(color)
            dwm.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(value), ctypes.sizeof(value))
        return result == 0
    except (AttributeError, OSError, tk.TclError):
        return False


def use_dark_caption(window):
    def on_map(event):
        if event.widget is window:
            window.after_idle(lambda: set_dark_caption(window))
    window.bind("<Map>", on_map, add="+")


def rook_mark(parent):
    mark = tk.Canvas(parent, width=44, height=44, bg=SURFACE, highlightthickness=0)
    mark.create_rectangle(1, 1, 43, 43, outline=BORDER, width=1)
    mark.create_polygon(10, 10, 15, 10, 15, 15, 19, 15, 19, 10,
                        25, 10, 25, 15, 29, 15, 29, 10, 34, 10,
                        34, 19, 30, 22, 30, 29, 34, 32, 34, 35,
                        10, 35, 10, 32, 14, 29, 14, 22, 10, 19,
                        fill=ACCENT, outline=ACCENT)
    mark.create_line(15, 27, 29, 27, fill=INK, width=1)
    mark.create_line(13, 32, 31, 32, fill=INK, width=1)
    return mark


def set_chess_icon(root):
    try:
        icon = tk.PhotoImage(master=root, width=32, height=32)
        icon.put(SURFACE, to=(0, 0, 32, 32))
        for box in ((6, 6, 10, 13), (14, 6, 18, 13), (22, 6, 26, 13),
                    (6, 11, 26, 15), (9, 15, 23, 23), (6, 23, 26, 26)):
            icon.put(ACCENT, to=box)
        root.iconphoto(True, icon)
        root._chess_icon = icon
    except tk.TclError:
        pass


def apply_desktop_theme(root):
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    root.configure(background=BG)
    style.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 10),
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                    troughcolor=SURFACE, focuscolor=ACCENT)
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=TEXT)
    style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"), foreground=TEXT)
    style.configure("Muted.TLabel", foreground=MUTED, font=("Segoe UI", 9))
    style.configure("Accent.TLabel", foreground=ACCENT, font=("Segoe UI", 10, "bold"))
    style.configure("Score.TLabel", foreground=ACCENT, font=("Segoe UI", 19, "bold"))
    style.configure("TLabelframe", background=BG, bordercolor=BORDER,
                    relief="solid", borderwidth=1)
    style.configure("TLabelframe.Label", background=BG, foreground=ACCENT,
                    font=("Segoe UI", 10, "bold"))
    style.configure("Card.TLabelframe", background=SURFACE, bordercolor=BORDER,
                    relief="solid", borderwidth=1)
    style.configure("Card.TLabelframe.Label", background=BG, foreground=TEXT,
                    font=("Segoe UI", 10, "bold"))
    style.configure("Card.TFrame", background=SURFACE)
    style.configure("Card.TLabel", background=SURFACE, foreground=TEXT)
    style.configure("Card.Muted.TLabel", background=SURFACE, foreground=MUTED,
                    font=("Segoe UI", 9))
    style.configure("Card.Accent.TLabel", background=SURFACE, foreground=ACCENT,
                    font=("Segoe UI", 10, "bold"))
    style.configure("Card.Score.TLabel", background=SURFACE, foreground=ACCENT,
                    font=("Segoe UI", 19, "bold"))
    for widget in ("TCheckbutton", "TRadiobutton"):
        style.configure("Card." + widget, background=SURFACE, foreground=TEXT)
        style.map("Card." + widget, background=[("active", SURFACE)])
    style.configure("TButton", background=RAISED, foreground=TEXT,
                    padding=(12, 7), borderwidth=1, relief="flat")
    style.map("TButton", background=[("disabled", SURFACE), ("pressed", BORDER),
                                      ("active", BORDER)],
              foreground=[("disabled", MUTED)])
    style.configure("Primary.TButton", background=ACCENT, foreground=INK,
                    font=("Segoe UI", 10, "bold"), padding=(14, 8))
    style.map("Primary.TButton", background=[("disabled", SURFACE),
                                              ("pressed", ACCENT),
                                              ("active", ACCENT_HOVER)],
              foreground=[("disabled", MUTED)])
    style.configure("Danger.TButton", foreground=DANGER)
    style.configure("Quiet.TButton", background=BG, foreground=MUTED, padding=(10, 6))
    style.map("Quiet.TButton", background=[("active", RAISED), ("pressed", BORDER)],
              foreground=[("active", TEXT)])
    style.layout("Segment.TRadiobutton", style.layout("TButton"))
    style.configure("Segment.TRadiobutton", background=RAISED, foreground=MUTED,
                    padding=(10, 5), borderwidth=1, relief="flat", font=("Segoe UI", 9))
    style.map("Segment.TRadiobutton",
              background=[("selected", ACCENT), ("active", BORDER)],
              foreground=[("selected", INK), ("active", TEXT)])
    for widget in ("TCheckbutton", "TRadiobutton"):
        style.configure(widget, background=BG, foreground=TEXT, padding=2)
        style.map(widget, background=[("active", BG)],
                  foreground=[("disabled", MUTED)])
    for widget in ("TCombobox", "TSpinbox"):
        style.configure(widget, fieldbackground=SURFACE, background=RAISED,
                        foreground=TEXT, arrowcolor=ACCENT, padding=5)
        style.map(widget, fieldbackground=[("readonly", SURFACE), ("disabled", BG)],
                  foreground=[("readonly", TEXT), ("disabled", MUTED)])
    root.option_add("*TCombobox*Listbox.background", SURFACE)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", BORDER)
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 4, 0, 0))
    style.configure("TNotebook.Tab", background=SURFACE, foreground=MUTED,
                    padding=(15, 8), borderwidth=0)
    style.map("TNotebook.Tab", background=[("selected", RAISED), ("active", BORDER)],
              foreground=[("selected", ACCENT), ("active", TEXT)])
    style.configure("Treeview", background=SURFACE, fieldbackground=SURFACE,
                    foreground=TEXT, rowheight=27, borderwidth=0)
    style.configure("Treeview.Heading", background=RAISED, foreground=TEXT,
                    font=("Segoe UI", 10, "bold"))
    style.map("Treeview", background=[("selected", BORDER)],
              foreground=[("selected", TEXT)])
    for name in ("TScrollbar", "Vertical.TScrollbar", "Horizontal.TScrollbar"):
        style.configure(name, background=RAISED, troughcolor=BG, arrowcolor=MUTED,
                        bordercolor=BORDER, lightcolor=RAISED, darkcolor=RAISED,
                        relief="flat", arrowsize=12)
        style.map(name, background=[("pressed", BORDER), ("active", BORDER)],
                  arrowcolor=[("active", TEXT)])


def style_scrolled_text(widget):
    widget.configure(background=SURFACE, foreground=TEXT, insertbackground=ACCENT,
                     selectbackground=BORDER, selectforeground=TEXT, relief="flat",
                     borderwidth=0, padx=10, pady=8)
    widget.vbar.pack_forget()
    scrollbar = ttk.Scrollbar(widget.frame, orient="vertical", command=widget.yview)
    scrollbar.pack(side="right", fill="y")
    widget.configure(yscrollcommand=scrollbar.set)
    return scrollbar


def style_card_contents(widget):
    for child in widget.winfo_children():
        if isinstance(child, ttk.Frame):
            child.configure(style="Card.TFrame")
        elif isinstance(child, ttk.Label):
            child.configure(style="Card.Score.TLabel" if child.cget("style") == "Score.TLabel"
                            else "Card.TLabel")
        elif isinstance(child, ttk.Checkbutton):
            child.configure(style="Card.TCheckbutton")
        elif isinstance(child, ttk.Radiobutton):
            if child.cget("style") != "Segment.TRadiobutton":
                child.configure(style="Card.TRadiobutton")
        style_card_contents(child)
