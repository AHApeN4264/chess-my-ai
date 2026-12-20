"""Shared Tk styling for the desktop launcher and its detail windows."""
import ctypes
import sys
import tkinter as tk
from tkinter import ttk

ACCENT = '#79cbff'
BORDER = '#394352'
MUTED = '#a8b4c4'
RAISED = '#253141'
SURFACE = '#17202c'
TEXT = '#edf2f7'


def apply_desktop_theme(window):
    window.configure(background=SURFACE)
    style = ttk.Style(window)
    if 'clam' in style.theme_names():
        style.theme_use('clam')
    style.configure('.', background=SURFACE, foreground=TEXT, bordercolor=BORDER,
                    fieldbackground=RAISED)
    style.configure('Treeview', background=RAISED, fieldbackground=RAISED)
    style.map('Treeview', background=[('selected', BORDER)])
    style.map('TButton', background=[('active', RAISED)])


def rook_mark(parent):
    return tk.Label(parent, text='♜', fg=ACCENT, bg=SURFACE, font=('TkDefaultFont', 20))


def set_chess_icon(window):
    icon = tk.PhotoImage(master=window, width=16, height=16)
    icon.put(SURFACE, to=(0, 0, 16, 16))
    for rectangle in ((3, 4, 13, 6), (5, 6, 11, 12), (3, 12, 13, 14),
                      (3, 2, 5, 4), (7, 2, 9, 4), (11, 2, 13, 4)):
        icon.put(ACCENT, to=rectangle)
    window.iconphoto(True, icon)
    window._chess_icon = icon


def style_scrolled_text(text):
    text.configure(background=RAISED, foreground=TEXT, insertbackground=TEXT,
                   selectbackground=BORDER, selectforeground=TEXT)


def style_card_contents(card):
    for child in card.winfo_children():
        if isinstance(child, tk.Label):
            child.configure(background=SURFACE, foreground=TEXT)
        elif isinstance(child, tk.Frame):
            child.configure(background=SURFACE)
        style_card_contents(child)


def use_dark_caption(window):
    if sys.platform == 'win32':
        try:
            window.update_idletasks()
            get_ancestor = ctypes.windll.user32.GetAncestor
            get_ancestor.argtypes = (ctypes.c_void_p, ctypes.c_uint)
            get_ancestor.restype = ctypes.c_void_p
            hwnd = get_ancestor(window.winfo_id(), 2) or window.winfo_id()
            enabled = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd), 20, ctypes.byref(enabled), ctypes.sizeof(enabled))
        except (AttributeError, OSError, tk.TclError):
            pass  # Cosmetic, including Windows versions without the attribute.
