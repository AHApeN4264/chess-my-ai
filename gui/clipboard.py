"""Clipboard operations owned by the launcher Tk instance."""


def copy_text(root, text):
    root.clipboard_clear()
    root.clipboard_append(str(text))
