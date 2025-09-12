import cv2
import numpy as np
import os
import sqlite3
from tkinter import *
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import shutil

# -----------------------
# Database Setup
# -----------------------
def init_db():
    conn = sqlite3.connect("attendance.db")
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS students (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        roll_no TEXT UNIQUE,
                        name TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS attendance (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        student_id INTEGER,
                        date TEXT,
                        status TEXT,
                        FOREIGN KEY(student_id) REFERENCES students(id))''')
    conn.commit()
    conn.close()

# -----------------------
# Sidebar Button Class
# -----------------------
class SidebarButton(Button):
    def __init__(self, parent, text, command, icon_path=None):
        super().__init__(parent, text=text, command=command, anchor="w", padx=10,
                         bg="#37474f", fg="white", font=("Helvetica", 12, "bold"),
                         relief="flat", compound=LEFT)
        if icon_path and os.path.exists(icon_path):
            img = Image.open(icon_path)
            img = img.resize((32, 32), Image.Resampling.LANCZOS)
            self.icon = ImageTk.PhotoImage(img)
            self.config(image=self.icon)
        self.bind("<Enter>", lambda e: self.config(bg="#546e7a"))
        self.bind("<Leave>", lambda e: self.config(bg="#37474f"))

# -----------------------
# Main App
# -----------------------
class SmartAttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Attendance System")
        self.root.geometry("1200x700")
        self.root.configure(bg="#eceff1")
        self.current_frame = None
        self.cap = None
        self.marked_ids = set()

        # ---------- HEADER BAR ----------
        self.header = Frame(root, bg="#1976d2", height=50)
        self.header.pack(side=TOP, fill=X)

        self.title_label = Label(self.header, text="📘 Smart Attendance System",
                                 font=("Helvetica", 16, "bold"),
                                 fg="white", bg="#1976d2")
        self.title_label.pack(side=LEFT, padx=20)

        self.datetime_label = Label(self.header, font=("Helvetica", 12),
                                    fg="white", bg="#1976d2")
        self.datetime_label.pack(side=RIGHT, padx=20)
        self.update_datetime()

        # ---------- SIDEBAR ----------
        self.sidebar = Frame(root, bg="#37474f", width=220)
        self.sidebar.pack(side=LEFT, fill=Y)

        self.main_area = Frame(root, bg="#eceff1")
        self.main_area.pack(side=RIGHT, fill=BOTH, expand=True)

        # Sidebar buttons
        self.add_sidebar_button("Register Student", self.show_register_frame, "icons/register.png")
        self.add_sidebar_button("Train Model", self.train_model, "icons/train.png")
        self.add_sidebar_button("Mark Attendance", self.show_attendance_frame, "icons/attendance.png")
        self.add_sidebar_button("Graph Reports", self.show_graph_frame, "icons/graph.png")
        self.add_sidebar_button("Generate Report", self.generate_report, "icons/report.png")
        self.add_sidebar_button("Delete Student", self.show_delete_frame, "icons/delete.png")

        init_db()

    def add_sidebar_button(self, text, command, icon_path=None):
        btn = SidebarButton(self.sidebar, text=text, command=command, icon_path=icon_path)
        btn.pack(fill=X, pady=5)

    # ---------- DateTime Updater ----------
    def update_datetime(self):
        now = datetime.now().strftime("%I:%M %p, %a %d %b %Y")  # 12-hour format
        self.datetime_label.config(text=now)
        self.root.after(1000, self.update_datetime)

    # ---------- Safe frame switch ----------
    def switch_frame(self, new_frame_func):
        self.stop_camera()
        if self.current_frame:
            self.current_frame.destroy()
        new_frame_func()

    # -----------------------
    # Register Student
    # -----------------------
    def show_register_frame(self):
        self.switch_frame(self._show_register_frame)

    def _show_register_frame(self):
        self.current_frame = Frame(self.main_area, bg="#eceff1")
        self.current_frame.pack(fill=BOTH, expand=True, padx=20, pady=20)

        Label(self.current_frame, text="Register Student",
              font=("Helvetica", 18, "bold"), bg="#eceff1").pack(pady=10)

        form_frame = Frame(self.current_frame, bg="#eceff1")
        form_frame.pack(pady=10)

        Label(form_frame, text="Roll No:", bg="#eceff1").grid(row=0, column=0, padx=5, pady=5)
        self.roll_entry = Entry(form_frame)
        self.roll_entry.grid(row=0, column=1, padx=5, pady=5)

        Label(form_frame, text="Name:", bg="#eceff1").grid(row=1, column=0, padx=5, pady=5)
        self.name_entry = Entry(form_frame)
        self.name_entry.grid(row=1, column=1, padx=5, pady=5)

        Button(self.current_frame, text="Start Registration", bg="#ffab91", fg="#000",
               font=("Helvetica", 12, "bold"), command=self.register_student).pack(pady=15)

        self.video_label = Label(self.current_frame, bg="#eceff1")
        self.video_label.pack(pady=10)

        Button(self.current_frame, text="Stop Camera", bg="#f06292", fg="white",
               font=("Helvetica", 12, "bold"), command=self.stop_camera).pack(pady=10)

    def register_student(self):
        roll_no = self.roll_entry.get()
        name = self.name_entry.get()
        if not roll_no or not name:
            messagebox.showwarning("Input Error", "Enter Roll No and Name")
            return

        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()
        try:
            cursor.execute("INSERT INTO students (roll_no, name) VALUES (?, ?)", (roll_no, name))
            conn.commit()
        except:
            messagebox.showwarning("Error", "Roll No already exists")
            conn.close()
            return
        student_id = cursor.lastrowid
        conn.close()

        self.dataset_path = f"dataset/{student_id}_{name}"
        os.makedirs(self.dataset_path, exist_ok=True)
        self.face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.cap = cv2.VideoCapture(0)
        self.count = 0
        self.name = name
        self.update_register_frame()

    def update_register_frame(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_classifier.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    self.count += 1
                    face = gray[y:y+h, x:x+w]
                    cv2.imwrite(f"{self.dataset_path}/face_{self.count}.jpg", face)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 128, 255), 2)
                    if self.count >= 50:
                        self.cap.release()
                        messagebox.showinfo("Success", f"Student {self.name} registered successfully.")
                        return
                cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
                self.video_label.after(10, self.update_register_frame)

    def stop_camera(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = None

    # -----------------------
    # Train Model
    # -----------------------
    def train_model(self):
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces, ids = [], []
        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()
        cursor.execute("SELECT id, name FROM students")
        students = cursor.fetchall()
        conn.close()
        for student_id, name in students:
            path = f"dataset/{student_id}_{name}"
            if not os.path.exists(path):
                continue
            for image_file in os.listdir(path):
                img_path = os.path.join(path, image_file)
                gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                faces.append(gray)
                ids.append(student_id)
        if len(faces) == 0:
            messagebox.showwarning("Error", "No faces found. Register students first.")
            return
        recognizer.train(faces, np.array(ids))
        recognizer.save("trainer.yml")
        messagebox.showinfo("Success", "Model trained and saved as trainer.yml")

    # -----------------------
    # Mark Attendance
    # -----------------------
    def show_attendance_frame(self):
        self.switch_frame(self._show_attendance_frame)

    def _show_attendance_frame(self):
        self.current_frame = Frame(self.main_area, bg="#eceff1")
        self.current_frame.pack(fill=BOTH, expand=True, padx=20, pady=20)

        Label(self.current_frame, text="Mark Attendance",
              font=("Helvetica", 18, "bold"), bg="#eceff1").pack(pady=10)

        self.video_label = Label(self.current_frame, bg="#eceff1")
        self.video_label.pack(pady=10)

        Button(self.current_frame, text="Stop Attendance", bg="#f06292", fg="white",
               font=("Helvetica", 12, "bold"), command=self.stop_camera).pack(pady=10)

        if not os.path.exists("trainer.yml"):
            messagebox.showwarning("Error", "Train model first.")
            return

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.read("trainer.yml")
        self.face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.cap = cv2.VideoCapture(0)
        self.marked_ids = set()
        self.update_attendance_frame()

    def update_attendance_frame(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_classifier.detectMultiScale(gray, 1.3, 5)
                conn = sqlite3.connect("attendance.db")
                cursor = conn.cursor()
                today = datetime.now().strftime("%Y-%m-%d")
                for (x, y, w, h) in faces:
                    face = gray[y:y+h, x:x+w]
                    id_, conf = self.recognizer.predict(face)
                    if conf < 70:
                        if id_ not in self.marked_ids:
                            cursor.execute("SELECT * FROM attendance WHERE student_id=? AND date=?", (id_, today))
                            if cursor.fetchone() is None:
                                cursor.execute("INSERT INTO attendance (student_id, date, status) VALUES (?, ?, ?)",
                                               (id_, today, "Present"))
                                conn.commit()
                            self.marked_ids.add(id_)
                        cursor.execute("SELECT name, roll_no FROM students WHERE id=?", (id_,))
                        student = cursor.fetchone()
                        if student:
                            name, roll_no = student
                            cv2.putText(frame, f"{name} ({roll_no})", (x, y-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, "Unknown", (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                conn.close()
                cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
                self.video_label.after(10, self.update_attendance_frame)

    # -----------------------
    # Graph Reports
    # -----------------------
    def show_graph_frame(self):
        self.switch_frame(self._show_graph_frame)

    def _show_graph_frame(self):
        self.current_frame = Frame(self.main_area, bg="#eceff1")
        self.current_frame.pack(fill=BOTH, expand=True, padx=20, pady=20)

        # ---------------- Stats Panel ----------------
        stats_frame = Frame(self.current_frame, bg="#eceff1")
        stats_frame.pack(pady=10, fill=X)

        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM students")
        total_students = cursor.fetchone()[0]
        today = datetime.now().strftime("%Y-%m-%d")
        cursor.execute("SELECT COUNT(*) FROM attendance WHERE date=? AND status='Present'", (today,))
        present_today = cursor.fetchone()[0]
        absent_today = total_students - present_today
        conn.close()

        card_frame = Frame(stats_frame, bg="#eceff1")
        card_frame.pack(pady=10)

        def make_card(parent, title, value, color):
            card = Frame(parent, bg=color, width=200, height=100)
            card.pack(side=LEFT, padx=15)
            card.pack_propagate(False)
            Label(card, text=title, font=("Helvetica", 12, "bold"),
                  bg=color, fg="white").pack(pady=5)
            Label(card, text=str(value), font=("Helvetica", 20, "bold"),
                  bg=color, fg="white").pack()

        make_card(card_frame, "🧑‍🎓 Total Students", total_students, "#2196f3")  # Blue
        make_card(card_frame, "✅ Present Today", present_today, "#4caf50")      # Green
        make_card(card_frame, "❌ Absent Today", absent_today, "#f44336")        # Red

        # ---------------- Notebook Tabs ----------------
        notebook = ttk.Notebook(self.current_frame)
        notebook.pack(fill=BOTH, expand=True)

        bar_tab = Frame(notebook, bg="#eceff1")
        pie_tab = Frame(notebook, bg="#eceff1")
        line_tab = Frame(notebook, bg="#eceff1")

        notebook.add(bar_tab, text="Bar Chart")
        notebook.add(pie_tab, text="Pie Chart")
        notebook.add(line_tab, text="Line Chart")

        # ---------------- Bar Chart ----------------
        conn = sqlite3.connect("attendance.db")
        df = pd.read_sql_query("""
            SELECT s.name, COUNT(a.id) as present_count
            FROM attendance a
            JOIN students s ON a.student_id = s.id
            WHERE a.status='Present'
            GROUP BY s.id
        """, conn)
        conn.close()

        if not df.empty:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(df['name'], df['present_count'], color='skyblue')
            ax.set_title("Attendance per Student")
            ax.set_ylabel("Days Present")
            ax.set_xlabel("Student Name")
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=bar_tab)
            canvas.draw()
            canvas.get_tk_widget().pack()

        # ---------------- Pie Chart ----------------
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        ax2.pie([present_today, absent_today],
                labels=["Present", "Absent"],
                autopct='%1.1f%%',
                colors=['green', 'red'])
        ax2.set_title(f"Attendance Distribution Today ({today})")
        canvas2 = FigureCanvasTkAgg(fig2, master=pie_tab)
        canvas2.draw()
        canvas2.get_tk_widget().pack()

        # ---------------- Line Chart ----------------
        dates = [(datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(6, -1, -1)]
        counts = []
        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()
        for d in dates:
            cursor.execute("SELECT COUNT(*) FROM attendance WHERE date=? AND status='Present'", (d,))
            counts.append(cursor.fetchone()[0])
        conn.close()

        fig3, ax3 = plt.subplots(figsize=(10, 5))
        ax3.plot(dates, counts, marker='o', linestyle='-', color='blue')
        ax3.set_title("Daily Attendance Trend (Last 7 Days)")
        ax3.set_xlabel("Date")
        ax3.set_ylabel("Students Present")
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        canvas3 = FigureCanvasTkAgg(fig3, master=line_tab)
        canvas3.draw()
        canvas3.get_tk_widget().pack()

    # -----------------------
    # Generate CSV Report
    # -----------------------
    def generate_report(self):
        conn = sqlite3.connect("attendance.db")
        df = pd.read_sql_query("""
            SELECT s.roll_no, s.name, a.date, a.status
            FROM attendance a
            JOIN students s ON a.student_id = s.id
        """, conn)
        conn.close()
        if df.empty:
            messagebox.showinfo("Report", "No attendance records found.")
        else:
            df.to_csv("attendance_report.csv", index=False)
            messagebox.showinfo("Report", "Attendance report saved as attendance_report.csv")

    # -----------------------
    # Delete Student
    # -----------------------
    def show_delete_frame(self):
        self.switch_frame(self._show_delete_frame)

    def _show_delete_frame(self):
        self.current_frame = Frame(self.main_area, bg="#eceff1")
        self.current_frame.pack(fill=BOTH, expand=True, padx=20, pady=20)

        Label(self.current_frame, text="Delete Student",
              font=("Helvetica", 18, "bold"), bg="#eceff1").pack(pady=10)

        form_frame = Frame(self.current_frame, bg="#eceff1")
        form_frame.pack(pady=10)

        Label(form_frame, text="Roll No:", bg="#eceff1").grid(row=0, column=0, padx=5, pady=5)
        self.delete_roll_entry = Entry(form_frame)
        self.delete_roll_entry.grid(row=0, column=1, padx=5, pady=5)

        Button(self.current_frame, text="Delete Student", bg="#f44336", fg="white",
               font=("Helvetica", 12, "bold"), command=self.delete_student).pack(pady=15)

    def delete_student(self):
        roll_no = self.delete_roll_entry.get()
        if not roll_no:
            messagebox.showwarning("Input Error", "Enter Roll No to delete")
            return
        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()
        cursor.execute("SELECT id, name FROM students WHERE roll_no=?", (roll_no,))
        student = cursor.fetchone()
        if not student:
            messagebox.showwarning("Error", "Student not found")
            conn.close()
            return
        student_id, name = student
        cursor.execute("DELETE FROM attendance WHERE student_id=?", (student_id,))
        cursor.execute("DELETE FROM students WHERE id=?", (student_id,))
        conn.commit()
        conn.close()

        dataset_path = f"dataset/{student_id}_{name}"
        if os.path.exists(dataset_path):
            shutil.rmtree(dataset_path)

        messagebox.showinfo("Success", f"Student {name} (Roll No: {roll_no}) deleted successfully.")

# -----------------------
# Run App
# -----------------------
if __name__ == "__main__":
    root = Tk()
    app = SmartAttendanceApp(root)
    root.mainloop()
