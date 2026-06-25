"""
Modern dashboard-style Tkinter GUI for Face Recognition & Person Tracking.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from config import COLORS, ENROLLMENT_SAMPLES, FONTS
from face_database import DatabaseError, FaceDatabase
from face_enrollment import FaceEnrollment, EnrollmentProgress


# ---------------------------------------------------------------------------
# Reusable UI widgets
# ---------------------------------------------------------------------------
class StatCard(tk.Frame):
    """Metric card with accent stripe, label, and large value."""

    def __init__(
        self,
        parent: tk.Widget,
        label: str,
        value: str,
        accent: str,
        **kwargs,
    ) -> None:
        super().__init__(
            parent,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            **kwargs,
        )

        stripe = tk.Frame(self, bg=accent, height=3)
        stripe.pack(fill=tk.X)

        inner = tk.Frame(self, bg=COLORS["bg_card"], padx=14, pady=10)
        inner.pack(fill=tk.BOTH, expand=True)

        self._label = tk.Label(
            inner,
            text=label.upper(),
            font=FONTS["stat_label"],
            bg=COLORS["bg_card"],
            fg=COLORS["fg_muted"],
        )
        self._label.pack(anchor="w")

        self._value = tk.Label(
            inner,
            text=value,
            font=FONTS["stat_value"],
            bg=COLORS["bg_card"],
            fg=COLORS["fg"],
        )
        self._value.pack(anchor="w", pady=(2, 0))

    def set_value(self, text: str, color: Optional[str] = None) -> None:
        self._value.config(text=text)
        if color:
            self._value.config(fg=color)


class SidebarButton(tk.Frame):
    """Flat sidebar button with hover feedback."""

    STYLES = {
        "default": (COLORS["button_bg"], COLORS["button_hover"], COLORS["fg"]),
        "primary": (COLORS["button_primary_bg"], COLORS["button_primary_hover"], "#ffffff"),
        "danger": (COLORS["button_danger_bg"], COLORS["button_danger_hover"], "#ffffff"),
        "accent": (COLORS["accent_soft"], COLORS["accent_glow"], "#ffffff"),
    }

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        command: Callable[[], None],
        icon: str = "",
        style: str = "default",
        **kwargs,
    ) -> None:
        bg, hover, fg = self.STYLES.get(style, self.STYLES["default"])
        super().__init__(parent, bg=COLORS["bg_sidebar"], **kwargs)

        self._command = command
        self._bg = bg
        self._hover = hover
        self._enabled = True

        display = f"  {icon}  {text}" if icon else f"  {text}"
        self._btn = tk.Label(
            self,
            text=display,
            font=FONTS["button"],
            bg=bg,
            fg=fg,
            padx=14,
            pady=11,
            cursor="hand2",
            anchor="w",
        )
        self._btn.pack(fill=tk.X, padx=10, pady=3)

        for widget in (self, self._btn):
            widget.bind("<Enter>", self._on_enter)
            widget.bind("<Leave>", self._on_leave)
            widget.bind("<Button-1>", self._on_click)

    def _on_enter(self, _event=None) -> None:
        if self._enabled:
            self._btn.config(bg=self._hover)

    def _on_leave(self, _event=None) -> None:
        if self._enabled:
            self._btn.config(bg=self._bg)

    def _on_click(self, _event=None) -> None:
        if self._enabled:
            self._command()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self._btn.config(
            fg=COLORS["fg"] if enabled else COLORS["fg_dim"],
            cursor="hand2" if enabled else "arrow",
        )


class FaceTrackingGUI:
    """Main application window and event handlers."""

    def __init__(
        self,
        database: FaceDatabase,
        enrollment: FaceEnrollment,
        on_start_camera: Callable[[], bool],
        on_stop_camera: Callable[[], None],
        get_camera_frame: Callable[[], Optional[np.ndarray]],
        is_camera_running: Callable[[], bool],
    ) -> None:
        self.database = database
        self.enrollment = enrollment
        self.on_start_camera = on_start_camera
        self.on_stop_camera = on_stop_camera
        self.get_camera_frame = get_camera_frame
        self.is_camera_running = is_camera_running

        self.root = tk.Tk()
        self.root.title("Face Recognition & Person Tracking System")
        self.root.configure(bg=COLORS["bg"])
        self.root.minsize(1100, 720)
        self.root.geometry("1280x800")
        self.root.protocol("WM_DELETE_WINDOW", self._on_exit)

        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._enroll_window: Optional[tk.Toplevel] = None
        self._ui_update_id: Optional[str] = None
        self._camera_running_ui = False

        self._configure_styles()
        self._build_ui()
        self._start_ui_loop()

    # ------------------------------------------------------------------
    # Theme helpers
    # ------------------------------------------------------------------
    def _configure_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "App.Horizontal.TProgressbar",
            troughcolor=COLORS["bg_elevated"],
            background=COLORS["accent"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["accent"],
            darkcolor=COLORS["accent_soft"],
            thickness=14,
        )

    @staticmethod
    def _frame(parent: tk.Widget, bg: Optional[str] = None, **kwargs) -> tk.Frame:
        return tk.Frame(parent, bg=bg or COLORS["bg"], **kwargs)

    def _section_label(self, parent: tk.Widget, text: str) -> tk.Label:
        return tk.Label(
            parent,
            text=text.upper(),
            font=FONTS["section"],
            bg=COLORS["bg_sidebar"],
            fg=COLORS["fg_dim"],
            anchor="w",
        )

    def _styled_toplevel(self, title: str, width: int, height: int) -> tk.Toplevel:
        win = tk.Toplevel(self.root)
        win.title(title)
        win.configure(bg=COLORS["bg"])
        win.geometry(f"{width}x{height}")
        win.transient(self.root)
        win.resizable(True, True)
        return win

    # ------------------------------------------------------------------
    # Main layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # ── Header ──────────────────────────────────────────────────
        header = self._frame(self.root, COLORS["bg_elevated"])
        header.pack(fill=tk.X)

        header_inner = self._frame(header, COLORS["bg_elevated"], padx=24, pady=18)
        header_inner.pack(fill=tk.X)

        title_block = self._frame(header_inner, COLORS["bg_elevated"])
        title_block.pack(side=tk.LEFT)

        tk.Label(
            title_block,
            text="Face Recognition & Tracking",
            font=FONTS["title"],
            bg=COLORS["bg_elevated"],
            fg=COLORS["fg"],
        ).pack(anchor="w")

        tk.Label(
            title_block,
            text="YOLO11  ·  ByteTrack  ·  InsightFace  ·  Mood Detection",
            font=FONTS["subtitle"],
            bg=COLORS["bg_elevated"],
            fg=COLORS["fg_muted"],
        ).pack(anchor="w", pady=(4, 0))

        # Live badge (top-right)
        badge_frame = self._frame(header_inner, COLORS["bg_elevated"])
        badge_frame.pack(side=tk.RIGHT)

        self._live_dot = tk.Canvas(
            badge_frame, width=12, height=12,
            bg=COLORS["bg_elevated"], highlightthickness=0,
        )
        self._live_dot.pack(side=tk.LEFT, padx=(0, 8))
        self._draw_live_dot(False)

        self._live_badge = tk.Label(
            badge_frame,
            text="OFFLINE",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["bg_elevated"],
            fg=COLORS["fg_dim"],
        )
        self._live_badge.pack(side=tk.LEFT)

        tk.Frame(self.root, bg=COLORS["border"], height=1).pack(fill=tk.X)

        # ── Body: sidebar + main ─────────────────────────────────────
        body = self._frame(self.root)
        body.pack(fill=tk.BOTH, expand=True)

        self._build_sidebar(body)
        self._build_main(body)

    def _build_sidebar(self, parent: tk.Frame) -> None:
        sidebar = self._frame(parent, COLORS["bg_sidebar"], width=240)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        tk.Frame(sidebar, bg=COLORS["border"], width=1).pack(side=tk.RIGHT, fill=tk.Y)

        nav = self._frame(sidebar, COLORS["bg_sidebar"], padx=4, pady=20)
        nav.pack(fill=tk.BOTH, expand=True)

        self._section_label(nav, "Camera").pack(fill=tk.X, padx=14, pady=(0, 6))
        SidebarButton(nav, "Start Camera", self._on_start_camera, "▶", "primary").pack(fill=tk.X)
        SidebarButton(nav, "Stop Camera", self._on_stop_camera, "■", "default").pack(fill=tk.X)

        tk.Frame(nav, bg=COLORS["border"], height=1).pack(fill=tk.X, padx=14, pady=16)

        self._section_label(nav, "User Management").pack(fill=tk.X, padx=14, pady=(0, 6))
        SidebarButton(nav, "Add User", self._on_add_user, "+", "accent").pack(fill=tk.X)
        SidebarButton(nav, "Delete User", self._on_delete_user, "✕", "default").pack(fill=tk.X)
        SidebarButton(nav, "List Users", self._on_list_users, "☰", "default").pack(fill=tk.X)

        # Spacer pushes exit to bottom
        tk.Frame(nav, bg=COLORS["bg_sidebar"]).pack(fill=tk.BOTH, expand=True)

        tk.Frame(nav, bg=COLORS["border"], height=1).pack(fill=tk.X, padx=14, pady=(0, 12))
        SidebarButton(nav, "Exit Application", self._on_exit, "⏻", "danger").pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            nav,
            text="v1.0  ·  Smart Tracking",
            font=("Segoe UI", 8),
            bg=COLORS["bg_sidebar"],
            fg=COLORS["fg_dim"],
        ).pack(pady=(4, 0))

    def _build_main(self, parent: tk.Frame) -> None:
        main = self._frame(parent, padx=24, pady=20)
        main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Stat cards row
        cards_row = self._frame(main)
        cards_row.pack(fill=tk.X, pady=(0, 16))
        for i in range(5):
            cards_row.columnconfigure(i, weight=1, uniform="card")

        self._card_fps = StatCard(cards_row, "FPS", "0.0", COLORS["card_fps"])
        self._card_fps.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self._card_known = StatCard(cards_row, "Known", "0", COLORS["card_known"])
        self._card_known.grid(row=0, column=1, sticky="nsew", padx=4)

        self._card_unknown = StatCard(cards_row, "Unknown", "0", COLORS["card_unknown"])
        self._card_unknown.grid(row=0, column=2, sticky="nsew", padx=4)

        self._card_total = StatCard(cards_row, "Total", "0", COLORS["card_total"])
        self._card_total.grid(row=0, column=3, sticky="nsew", padx=4)

        self._card_camera = StatCard(cards_row, "Camera", "Stopped", COLORS["card_camera"])
        self._card_camera.grid(row=0, column=4, sticky="nsew", padx=(8, 0))

        # Camera viewport
        viewport_outer = self._frame(
            main,
            bg=COLORS["border"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        viewport_outer.pack(fill=tk.BOTH, expand=True)

        viewport_header = self._frame(viewport_outer, COLORS["bg_card"], padx=16, pady=10)
        viewport_header.pack(fill=tk.X)

        tk.Label(
            viewport_header,
            text="●  LIVE MONITOR",
            font=("Segoe UI", 10, "bold"),
            bg=COLORS["bg_card"],
            fg=COLORS["accent"],
        ).pack(side=tk.LEFT)

        self._feed_hint = tk.Label(
            viewport_header,
            text="Moods: Angry · Happy · Sad · Neutral · Surprised · Fearful · Disgust · Contempt",
            font=("Segoe UI", 8),
            bg=COLORS["bg_card"],
            fg=COLORS["fg_dim"],
        )
        self._feed_hint.pack(side=tk.RIGHT)

        viewport_body = self._frame(viewport_outer, COLORS["bg_elevated"])
        viewport_body.pack(fill=tk.BOTH, expand=True, padx=1, pady=(0, 1))

        self._placeholder = self._frame(viewport_body, COLORS["bg_elevated"])
        self._placeholder.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(
            self._placeholder,
            text="📷",
            font=("Segoe UI", 42),
            bg=COLORS["bg_elevated"],
            fg=COLORS["fg_dim"],
        ).pack()

        tk.Label(
            self._placeholder,
            text="Camera feed will appear here",
            font=("Segoe UI", 13),
            bg=COLORS["bg_elevated"],
            fg=COLORS["fg_muted"],
        ).pack(pady=(8, 4))

        tk.Label(
            self._placeholder,
            text="Enroll users first, then start the camera for tracking",
            font=FONTS["subtitle"],
            bg=COLORS["bg_elevated"],
            fg=COLORS["fg_dim"],
        ).pack()

        self.camera_label = tk.Label(
            viewport_body,
            bg=COLORS["bg_elevated"],
            bd=0,
            highlightthickness=0,
        )
        self.camera_label.pack(fill=tk.BOTH, expand=True)

    def _draw_live_dot(self, active: bool) -> None:
        self._live_dot.delete("all")
        color = COLORS["success"] if active else COLORS["fg_dim"]
        self._live_dot.create_oval(2, 2, 10, 10, fill=color, outline=color)

    # ------------------------------------------------------------------
    # Status updates
    # ------------------------------------------------------------------
    def update_stats(
        self,
        fps: float,
        known: int,
        unknown: int,
        total: int,
        camera_status: str,
    ) -> None:
        self._card_fps.set_value(f"{fps:.1f}")
        self._card_known.set_value(str(known), COLORS["card_known"])
        self._card_unknown.set_value(str(unknown), COLORS["card_unknown"])
        self._card_total.set_value(str(total), COLORS["card_total"])

        running = camera_status.lower() == "running"
        cam_color = COLORS["success"] if running else COLORS["fg_muted"]
        self._card_camera.set_value(camera_status, cam_color)

        if running != self._camera_running_ui:
            self._camera_running_ui = running
            self._draw_live_dot(running)
            self._live_badge.config(
                text="LIVE" if running else "OFFLINE",
                fg=COLORS["success"] if running else COLORS["fg_dim"],
            )
            self._feed_hint.config(
                text="Tracking + mood detection active"
                if running
                else "Moods: Angry · Happy · Sad · Neutral · Surprised · Fearful · Disgust · Contempt"
            )
            if running:
                self._placeholder.place_forget()
            else:
                self._placeholder.place(relx=0.5, rely=0.5, anchor="center")

    def update_camera_frame(self, frame: np.ndarray) -> None:
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]

            label_w = max(self.camera_label.winfo_width(), 800)
            label_h = max(self.camera_label.winfo_height(), 450)
            scale = min(label_w / w, label_h / h)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))

            resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            img = Image.fromarray(resized)
            self._photo_image = ImageTk.PhotoImage(image=img)
            self.camera_label.configure(image=self._photo_image)
            self._placeholder.place_forget()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # UI refresh loop
    # ------------------------------------------------------------------
    def _start_ui_loop(self) -> None:
        self._tick()
        self._ui_update_id = self.root.after(33, self._start_ui_loop)

    def _tick(self) -> None:
        if self.is_camera_running():
            frame = self.get_camera_frame()
            if frame is not None:
                self.update_camera_frame(frame)
        self._update_enrollment_ui()

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------
    def _on_start_camera(self) -> None:
        try:
            if self.enrollment.is_running():
                messagebox.showwarning("Busy", "Finish enrollment before starting the camera.")
                return
            success = self.on_start_camera()
            if not success:
                messagebox.showerror("Camera Error", "Camera unavailable. Check your webcam.")
            else:
                self.update_stats(0.0, 0, 0, 0, "Running")
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to start camera:\n{exc}")

    def _on_stop_camera(self) -> None:
        try:
            self.on_stop_camera()
            self.update_stats(0.0, 0, 0, 0, "Stopped")
            self.camera_label.configure(image="")
            self._photo_image = None
            self._placeholder.place(relx=0.5, rely=0.5, anchor="center")
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to stop camera:\n{exc}")

    def _on_add_user(self) -> None:
        if self.is_camera_running():
            messagebox.showwarning("Busy", "Stop the camera before enrolling a new user.")
            return
        if self.enrollment.is_running():
            messagebox.showwarning("Busy", "Enrollment is already in progress.")
            return

        username = simpledialog.askstring("Add User", "Enter username:", parent=self.root)
        if username is None:
            return

        valid, msg = FaceDatabase.validate_username(username)
        if not valid:
            messagebox.showerror("Invalid Username", msg)
            return

        username = username.strip()
        if self.database.user_exists(username):
            confirm = messagebox.askyesno(
                "Update User",
                f"User '{username}' already exists.\nUpdate their face data?",
            )
            if not confirm:
                return

        self._open_enrollment_window(username)

    def _open_enrollment_window(self, username: str) -> None:
        if self._enroll_window is not None and self._enroll_window.winfo_exists():
            self._enroll_window.lift()
            return

        win = self._styled_toplevel(f"Enrolling — {username}", 760, 580)
        self._enroll_window = win

        # Header
        header = self._frame(win, COLORS["bg_elevated"], padx=20, pady=16)
        header.pack(fill=tk.X)
        tk.Label(
            header,
            text=f"Enrolling  ·  {username}",
            font=("Segoe UI", 15, "bold"),
            bg=COLORS["bg_elevated"],
            fg=COLORS["fg"],
        ).pack(anchor="w")
        tk.Label(
            header,
            text=f"Collecting {ENROLLMENT_SAMPLES} face samples — look directly at the camera",
            font=FONTS["subtitle"],
            bg=COLORS["bg_elevated"],
            fg=COLORS["fg_muted"],
        ).pack(anchor="w", pady=(4, 0))

        tk.Frame(win, bg=COLORS["border"], height=1).pack(fill=tk.X)

        content = self._frame(win, padx=20, pady=16)
        content.pack(fill=tk.BOTH, expand=True)

        samples_lbl = tk.Label(
            content, text=f"Samples: 0 / {ENROLLMENT_SAMPLES}",
            font=FONTS["body_bold"], bg=COLORS["bg"], fg=COLORS["accent"],
        )
        samples_lbl.pack(anchor="w")

        progress = ttk.Progressbar(
            content, style="App.Horizontal.TProgressbar",
            mode="determinate", maximum=ENROLLMENT_SAMPLES,
        )
        progress.pack(fill=tk.X, pady=(8, 12))

        status_lbl = tk.Label(
            content, text="Initializing camera...",
            font=FONTS["body"], bg=COLORS["bg"], fg=COLORS["fg_muted"], wraplength=700,
        )
        status_lbl.pack(anchor="w")

        warning_lbl = tk.Label(
            content, text="",
            font=FONTS["body"], bg=COLORS["bg"], fg=COLORS["danger"], wraplength=700,
        )
        warning_lbl.pack(anchor="w", pady=(4, 8))

        preview_border = self._frame(content, bg=COLORS["border"])
        preview_border.pack(fill=tk.BOTH, expand=True, pady=(4, 12))

        preview = tk.Label(preview_border, bg=COLORS["bg_elevated"])
        preview.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

        btn_row = self._frame(content)
        btn_row.pack(fill=tk.X)
        SidebarButton(
            btn_row, "Cancel Enrollment",
            lambda: self._cancel_enrollment(win),
            style="danger",
        ).pack(fill=tk.X)

        win._samples_lbl = samples_lbl
        win._progress = progress
        win._status_lbl = status_lbl
        win._warning_lbl = warning_lbl
        win._preview = preview
        win._preview_photo = None

        def on_complete(success: bool, message: str) -> None:
            self.root.after(0, lambda: self._enrollment_finished(win, success, message))

        self.enrollment.start(username, on_complete=on_complete)

    def _cancel_enrollment(self, win: tk.Toplevel) -> None:
        self.enrollment.cancel()
        win._status_lbl.config(text="Cancelling...")

    def _enrollment_finished(self, win: tk.Toplevel, success: bool, message: str) -> None:
        if win.winfo_exists():
            win.destroy()
        self._enroll_window = None
        if success:
            messagebox.showinfo("Enrollment Complete", message)
        elif message and "cancelled" not in message.lower():
            messagebox.showerror("Enrollment Failed", message)

    def _update_enrollment_ui(self) -> None:
        if self._enroll_window is None or not self._enroll_window.winfo_exists():
            return

        data: EnrollmentProgress = self.enrollment.get_progress()
        win = self._enroll_window

        win._samples_lbl.config(
            text=f"Samples: {data.samples_collected} / {data.samples_target}"
        )
        win._progress["value"] = data.samples_collected
        win._status_lbl.config(text=data.status_message)
        win._warning_lbl.config(text=data.warning)

        if data.frame is not None:
            try:
                rgb = cv2.cvtColor(data.frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                pw = max(win._preview.winfo_width(), 640)
                ph = max(win._preview.winfo_height(), 320)
                scale = min(pw / w, ph / h)
                resized = cv2.resize(
                    rgb,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
                img = Image.fromarray(resized)
                win._preview_photo = ImageTk.PhotoImage(image=img)
                win._preview.configure(image=win._preview_photo)
            except Exception:
                pass

    def _on_delete_user(self) -> None:
        try:
            users = self.database.get_user_names()
            if not users:
                messagebox.showinfo("Delete User", "The database is empty. No users to delete.")
                return

            dialog = self._styled_toplevel("Delete User", 400, 420)
            dialog.grab_set()

            header = self._frame(dialog, COLORS["bg_elevated"], padx=20, pady=14)
            header.pack(fill=tk.X)
            tk.Label(
                header, text="Delete User",
                font=("Segoe UI", 14, "bold"),
                bg=COLORS["bg_elevated"], fg=COLORS["fg"],
            ).pack(anchor="w")
            tk.Label(
                header, text="Select a user to remove from the database",
                font=FONTS["subtitle"],
                bg=COLORS["bg_elevated"], fg=COLORS["fg_muted"],
            ).pack(anchor="w", pady=(4, 0))

            tk.Frame(dialog, bg=COLORS["border"], height=1).pack(fill=tk.X)

            list_frame = self._frame(dialog, padx=20, pady=12)
            list_frame.pack(fill=tk.BOTH, expand=True)

            listbox = tk.Listbox(
                list_frame,
                font=FONTS["body"],
                bg=COLORS["bg_card"],
                fg=COLORS["fg"],
                selectbackground=COLORS["accent_soft"],
                selectforeground="#ffffff",
                relief=tk.FLAT,
                highlightthickness=1,
                highlightbackground=COLORS["border"],
                highlightcolor=COLORS["accent"],
                activestyle="none",
                bd=0,
            )
            for name in users:
                listbox.insert(tk.END, f"  {name}")
            listbox.pack(fill=tk.BOTH, expand=True)

            def confirm_delete() -> None:
                selection = listbox.curselection()
                if not selection:
                    messagebox.showwarning("Delete User", "Please select a user.", parent=dialog)
                    return
                name = listbox.get(selection[0]).strip()
                if messagebox.askyesno(
                    "Confirm Delete",
                    f"Permanently delete '{name}'?",
                    parent=dialog,
                ):
                    try:
                        if self.database.delete_user(name):
                            messagebox.showinfo("Deleted", f"User '{name}' removed.", parent=dialog)
                            dialog.destroy()
                        else:
                            messagebox.showerror("Error", f"User '{name}' not found.", parent=dialog)
                    except DatabaseError as exc:
                        messagebox.showerror("Database Error", str(exc), parent=dialog)

            footer = self._frame(dialog, padx=20, pady=12)
            footer.pack(fill=tk.X)
            SidebarButton(footer, "Delete Selected", confirm_delete, style="danger").pack(
                fill=tk.X, pady=(0, 6)
            )
            SidebarButton(footer, "Cancel", dialog.destroy, style="default").pack(fill=tk.X)

        except DatabaseError as exc:
            messagebox.showerror("Database Error", str(exc))
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to open delete dialog:\n{exc}")

    def _on_list_users(self) -> None:
        try:
            users = self.database.get_user_names()
            dialog = self._styled_toplevel("Registered Users", 460, 400)

            header = self._frame(dialog, COLORS["bg_elevated"], padx=20, pady=14)
            header.pack(fill=tk.X)
            tk.Label(
                header, text="Registered Users",
                font=("Segoe UI", 14, "bold"),
                bg=COLORS["bg_elevated"], fg=COLORS["fg"],
            ).pack(anchor="w")
            tk.Label(
                header, text=f"{len(users)} user(s) in database",
                font=FONTS["subtitle"],
                bg=COLORS["bg_elevated"], fg=COLORS["fg_muted"],
            ).pack(anchor="w", pady=(4, 0))

            tk.Frame(dialog, bg=COLORS["border"], height=1).pack(fill=tk.X)

            table_frame = self._frame(dialog, padx=20, pady=12)
            table_frame.pack(fill=tk.BOTH, expand=True)

            # Table header
            hdr = self._frame(table_frame, COLORS["bg_card"], padx=12, pady=8)
            hdr.pack(fill=tk.X)
            tk.Label(
                hdr, text="USER NAME", font=FONTS["section"],
                bg=COLORS["bg_card"], fg=COLORS["fg_muted"], width=22, anchor="w",
            ).pack(side=tk.LEFT)
            tk.Label(
                hdr, text="EMBEDDING STATUS", font=FONTS["section"],
                bg=COLORS["bg_card"], fg=COLORS["fg_muted"], anchor="w",
            ).pack(side=tk.LEFT, fill=tk.X, expand=True)

            scroll_outer = self._frame(
                table_frame, bg=COLORS["border"], highlightthickness=1,
                highlightbackground=COLORS["border"],
            )
            scroll_outer.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

            canvas = tk.Canvas(
                scroll_outer, bg=COLORS["bg_elevated"],
                highlightthickness=0, bd=0,
            )
            scrollbar = ttk.Scrollbar(scroll_outer, orient="vertical", command=canvas.yview)
            inner = self._frame(canvas, COLORS["bg_elevated"])

            inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
            canvas.create_window((0, 0), window=inner, anchor="nw")
            canvas.configure(yscrollcommand=scrollbar.set)

            canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

            if not users:
                tk.Label(
                    inner, text="  No users enrolled yet.",
                    font=FONTS["body"], bg=COLORS["bg_elevated"], fg=COLORS["fg_dim"],
                    pady=20,
                ).pack(anchor="w")
            else:
                for i, name in enumerate(users):
                    row_bg = COLORS["bg_card"] if i % 2 == 0 else COLORS["bg_elevated"]
                    row = self._frame(inner, row_bg, padx=12, pady=9)
                    row.pack(fill=tk.X)
                    tk.Label(
                        row, text=name, font=FONTS["body_bold"],
                        bg=row_bg, fg=COLORS["fg"], width=22, anchor="w",
                    ).pack(side=tk.LEFT)
                    status = self.database.get_user_status(name)
                    status_color = COLORS["success"] if status.startswith("OK") else COLORS["warning"]
                    tk.Label(
                        row, text=status, font=FONTS["mono"],
                        bg=row_bg, fg=status_color, anchor="w",
                    ).pack(side=tk.LEFT, fill=tk.X, expand=True)

            footer = self._frame(dialog, padx=20, pady=12)
            footer.pack(fill=tk.X)
            SidebarButton(footer, "Close", dialog.destroy, style="default").pack(fill=tk.X)

        except DatabaseError as exc:
            messagebox.showerror("Database Error", str(exc))
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to list users:\n{exc}")

    def _on_exit(self) -> None:
        if self.enrollment.is_running():
            self.enrollment.cancel()
        try:
            self.on_stop_camera()
        except Exception:
            pass
        if self._ui_update_id:
            try:
                self.root.after_cancel(self._ui_update_id)
            except Exception:
                pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()

    def show_startup_error(self, title: str, message: str) -> None:
        messagebox.showerror(title, message)

    def show_startup_warning(self, title: str, message: str) -> None:
        messagebox.showwarning(title, message)
