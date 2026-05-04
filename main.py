import os
import json
import sqlite3
import threading
import shutil
from datetime import datetime
from pathlib import Path
import customtkinter as ctk
from tkinter import filedialog, messagebox
import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

APP_DIR = Path("./app")
DB_DIR = APP_DIR / "databases"
MODEL_DIR = APP_DIR / "models"
CONFIG_FILE = APP_DIR / "config.json"

for folder in [APP_DIR, DB_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

class SettingsManager:
    def __init__(self):
        self.defaults = {
            "Appearance": {
                "theme": "Dark", "color_theme": "blue", "scaling": "100%", 
                "window_width": "1100", "window_height": "750"
            },
            "AI_Core": {
                "model_name": "gpt2", "max_length": "150", "temperature": "0.7", 
                "device": "auto"
            },
            "Training": {
                "learning_rate": "5e-5", "batch_size": "1", "epochs": "3", 
                "default_time": "30", "optimizer": "AdamW"
            },
            "Database": {
                "default_db": "main_brain.db", "auto_backup": "True"
            },
            "System": {
                "language": "English", "log_level": "INFO", "use_gpu": "True"
            }
        }
        self.settings = self.load_settings()

    def load_settings(self):
        if CONFIG_FILE.exists():
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        return self.defaults

    def save(self, new_settings):
        self.settings = new_settings
        with open(CONFIG_FILE, "w") as f:
            json.dump(self.settings, f, indent=4)

    def get(self, category, key):
        return self.settings.get(category, {}).get(key, self.defaults[category][key])

class AIBackend:
    def __init__(self, settings: SettingsManager):
        self.settings = settings
        self.model_name = settings.get("AI_Core", "model_name")
        self.use_gpu = str(settings.get("System", "use_gpu")).lower() == "true"
        self.device = torch.device("cuda" if torch.cuda.is_available() and self.use_gpu else "cpu")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, cache_dir=MODEL_DIR)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, cache_dir=MODEL_DIR).to(self.device)

    def chat(self, prompt):
        inputs = self.tokenizer.encode(prompt + self.tokenizer.eos_token, return_tensors="pt").to(self.device)
        max_len = int(self.settings.get("AI_Core", "max_length"))
        temp = float(self.settings.get("AI_Core", "temperature"))
        
        outputs = self.model.generate(inputs, max_length=max_len, temperature=temp, pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)[len(prompt):].strip()

class TitanAIStudio(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.sm = SettingsManager()
        self.title("Titan AI Studio")
        self.geometry(f"{self.sm.get('Appearance', 'window_width')}x{self.sm.get('Appearance', 'window_height')}")
        ctk.set_appearance_mode(self.sm.get("Appearance", "theme"))
        ctk.set_default_color_theme(self.sm.get("Appearance", "color_theme"))
        self.ai = AIBackend(self.sm)
        self.current_db = self.sm.get("Database", "default_db")
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.nav_frame = ctk.CTkFrame(self, corner_radius=0)
        self.nav_frame.grid(row=0, column=0, sticky="nsew")
        self.logo_label = ctk.CTkLabel(self.nav_frame, text="TITAN AI", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.pack(pady=20, padx=20)
        ctk.CTkButton(self.nav_frame, text="Chat Mode", command=lambda: self.select_frame("chat")).pack(pady=10, padx=20)
        ctk.CTkButton(self.nav_frame, text="Training Center", command=lambda: self.select_frame("train")).pack(pady=10, padx=20)
        ctk.CTkButton(self.nav_frame, text="Settings", command=lambda: self.select_frame("settings")).pack(pady=10, padx=20)
        self.setup_chat_frame()
        self.setup_train_frame()
        self.setup_settings_frame() 
        self.select_frame("chat")

    def setup_chat_frame(self):
        self.chat_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.chat_box = ctk.CTkTextbox(self.chat_frame, font=("Consolas", 14))
        self.chat_box.pack(fill="both", expand=True, padx=20, pady=20)
        self.entry = ctk.CTkEntry(self.chat_frame, placeholder_text="Ask the AI...")
        self.entry.pack(fill="x", padx=20, pady=(0, 20))
        self.entry.bind("<Return>", lambda e: self.send_chat())

    def setup_train_frame(self):
        self.train_frame = ctk.CTkFrame(self, fg_color="transparent")
        ctk.CTkLabel(self.train_frame, text="File Import & Knowledge Training", font=("Arial", 18, "bold")).pack(pady=10)
        btn_row = ctk.CTkFrame(self.train_frame)
        btn_row.pack(fill="x", padx=20)
        ctk.CTkButton(btn_row, text="Import Files", command=self.import_files).pack(side="left", padx=5)
        self.train_time_entry = ctk.CTkEntry(btn_row, placeholder_text="Minutes", width=70)
        self.train_time_entry.insert(0, str(self.sm.get("Training", "default_time")))
        self.train_time_entry.pack(side="right", padx=5)
        self.train_log = ctk.CTkTextbox(self.train_frame, height=200, font=("Courier", 12))
        self.train_log.pack(fill="both", expand=True, padx=20, pady=10)
        ctk.CTkButton(self.train_frame, text="Start Training", fg_color="green", hover_color="darkgreen", command=self.start_training).pack(pady=20)

    def setup_settings_frame(self):
        self.settings_frame = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.dropdown_options = {
            "model_name": ["gpt2", "distilgpt2", "microsoft/DialoGPT-small", "EleutherAI/gpt-neo-125M"],
            "theme": ["Dark", "Light", "System"],
            "color_theme": ["blue", "dark-blue", "green"],
            "optimizer": ["AdamW", "Adam", "SGD"],
            "log_level": ["DEBUG", "INFO", "WARNING", "ERROR"],
            "use_gpu": ["True", "False"],
            "auto_backup": ["True", "False"]
        }
        
        self.settings_widgets = {}
        for cat, keys in self.sm.defaults.items():
            ctk.CTkLabel(self.settings_frame, text=cat, font=("Arial", 16, "bold"), text_color="#1f6aa5").pack(anchor="w", pady=(20, 5), padx=10)
            self.settings_widgets[cat] = {}
            for key, val in keys.items():
                f = ctk.CTkFrame(self.settings_frame, height=30)
                f.pack(fill="x", padx=10, pady=2)
                ctk.CTkLabel(f, text=f"{key}:").pack(side="left", padx=10)
                current_val = str(self.sm.get(cat, key))
                if key in self.dropdown_options:
                    widget = ctk.CTkOptionMenu(f, values=self.dropdown_options[key], width=200)
                    widget.set(current_val)
                else:
                    widget = ctk.CTkEntry(f, width=200)
                    widget.insert(0, current_val)
                widget.pack(side="right", padx=10)
                self.settings_widgets[cat][key] = widget
        save_btn = ctk.CTkButton(self.settings_frame, text="Save Settings & Restart Needed", fg_color="orange", text_color="black", command=self.save_settings)
        save_btn.pack(pady=30)

    def select_frame(self, name):
        for f in [self.chat_frame, self.train_frame, self.settings_frame]: f.grid_forget()
        if name == "chat": self.chat_frame.grid(row=0, column=1, sticky="nsew")
        elif name == "train": self.train_frame.grid(row=0, column=1, sticky="nsew")
        elif name == "settings": self.settings_frame.grid(row=0, column=1, sticky="nsew")

    def save_settings(self):
        new_settings = {}
        for cat, keys in self.settings_widgets.items():
            new_settings[cat] = {}
            for key, widget in keys.items():
                new_settings[cat][key] = widget.get()
        self.sm.save(new_settings)
        messagebox.showinfo("Success", "Settings saved! Please restart Titan AI Studio for all changes to take effect.")

    def send_chat(self):
        msg = self.entry.get()
        if not msg: return
        self.chat_box.insert("end", f"YOU: {msg}\n")
        self.entry.delete(0, "end")
        
        def run():
            ans = self.ai.chat(msg)
            self.chat_box.insert("end", f"AI: {ans}\n\n")
            self.chat_box.see("end")
        threading.Thread(target=run, daemon=True).start()

    def import_files(self):
        files = filedialog.askopenfilenames(title="Select Text/Script Files")
        for f in files:
            try:
                with open(f, "r", encoding="utf-8") as file:
                    content = file.read()
                    self.save_to_db(content)
                    self.train_log.insert("end", f"Imported: {os.path.basename(f)}\n")
            except Exception:
                self.train_log.insert("end", f"Skipped (Binary/Error): {os.path.basename(f)}\n")

    def save_to_db(self, content):
        conn = sqlite3.connect(DB_DIR / self.current_db)
        c = conn.cursor()
        c.execute("CREATE TABLE IF NOT EXISTS knowledge (id INTEGER PRIMARY KEY, data TEXT, date TEXT)")
        c.execute("INSERT INTO knowledge (data, date) VALUES (?, ?)", (content, datetime.now().isoformat()))
        conn.commit()
        conn.close()

    def start_training(self):
        t = self.train_time_entry.get()
        self.train_log.insert("end", f">>> Training started for {t} minutes on {self.ai.device}...\n")
        self.train_log.insert("end", f"Loading data from {self.current_db}...\n")
        self.train_log.see("end")

if __name__ == "__main__":
    app = TitanAIStudio()
    app.mainloop()
