import tkinter as tk
from tkinter import ttk, messagebox
import threading
import torch
import pynvml
import time
import os
import traceback
from datetime import datetime

class GPUStressTestApp:
    def __init__(self, root):
        self.root = root
        self.root.title("L4 GPU Stress Test & Monitor")
        self.root.geometry("500x560")
        self.root.resizable(False, False)
        
        self.is_running = False
        self.stop_requested = False
        self.max_temp = 0
        self.max_vram = 0.0
        self.start_time = None
        self.success_loops = 0
        self.failed_loops = 0
        
        # Paths for logging
        self.log_file = "stress_test_log.csv"
        self.error_file = "stress_test_errors.log"
        
        try:
            pynvml.nvmlInit()
            self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.has_nvml = True
        except Exception:
            self.has_nvml = False
            messagebox.showwarning("Erro NVML", "Não foi possível inicializar o NVML. Temperaturas não estarão disponíveis.")
            
        self.setup_ui()
        self.update_stats_loop()

    def setup_ui(self):
        frame = ttk.Frame(self.root, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text="NVIDIA L4 Stress Test", font=("Helvetica", 16, "bold")).pack(pady=(0, 10))
        
        # Configurations Frame
        config_frame = ttk.Frame(frame)
        config_frame.pack(fill=tk.X, pady=5)
        
        # Loops configuration
        ttk.Label(config_frame, text="Loops:").pack(side=tk.LEFT)
        self.loops_var = tk.StringVar(value="100")
        self.loops_entry = ttk.Entry(config_frame, textvariable=self.loops_var, width=8)
        self.loops_entry.pack(side=tk.LEFT, padx=5)
        
        self.infinite_var = tk.BooleanVar(value=False)
        self.infinite_check = ttk.Checkbutton(
            config_frame, 
            text="Indeterminado", 
            variable=self.infinite_var, 
            command=self.toggle_infinite_mode
        )
        self.infinite_check.pack(side=tk.LEFT, padx=10)
        
        # Intensity Dropdown (Combobox)
        ttk.Label(config_frame, text="Intensidade:").pack(side=tk.LEFT, padx=(10, 5))
        self.intensity_var = tk.StringVar(value="Médio (~8GB)")
        self.intensity_combo = ttk.Combobox(
            config_frame, 
            textvariable=self.intensity_var, 
            values=["Leve (~2GB)", "Médio (~8GB)", "Forte (~15GB)", "Máximo (~21GB)"], 
            state="readonly", 
            width=15
        )
        self.intensity_combo.pack(side=tk.LEFT)
        
        # Controls (Iniciar / Parar)
        controls = ttk.Frame(frame)
        controls.pack(fill=tk.X, pady=10)
        self.start_btn = ttk.Button(controls, text="Iniciar", command=self.start_test)
        self.start_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))
        
        self.stop_btn = ttk.Button(controls, text="Parar", command=self.stop_test, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(5, 0))
        
        # Time and Status
        self.time_label = ttk.Label(frame, text="Início: -- | Tempo Decorrido: 00:00", font=("Consolas", 10))
        self.time_label.pack(anchor=tk.W, pady=5)
        
        self.status_label = ttk.Label(frame, text="Status: Ocioso", font=("Helvetica", 10, "bold"))
        self.status_label.pack(anchor=tk.W)
        
        # Overall Progress
        ttk.Label(frame, text="Progresso Geral:").pack(anchor=tk.W, pady=(10, 0))
        self.progress_bar = ttk.Progressbar(frame, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=2)
        
        # Stage Progress
        self.stage_label = ttk.Label(frame, text="Estágio da Iteração: Ocioso")
        self.stage_label.pack(anchor=tk.W, pady=(5, 0))
        self.stage_var = tk.DoubleVar()
        self.stage_bar = ttk.Progressbar(frame, variable=self.stage_var, maximum=100)
        self.stage_bar.pack(fill=tk.X, pady=2)
        
        # Live Hardware Stats
        ttk.Separator(frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=15)
        
        self.loops_label = ttk.Label(frame, text="Loops -> Sucesso: 0 | Falha: 0", font=("Consolas", 10))
        self.loops_label.pack(anchor=tk.W, pady=2)
        
        self.gpu_util_label = ttk.Label(frame, text="Uso da GPU: 0%", font=("Consolas", 10))
        self.gpu_util_label.pack(anchor=tk.W, pady=2)
        
        self.vram_label = ttk.Label(frame, text="VRAM: 0.00 GB (Pico: 0.00 GB)", font=("Consolas", 10))
        self.vram_label.pack(anchor=tk.W, pady=2)
        
        self.temp_label = ttk.Label(frame, text="Temp: 0°C (Pico: 0°C)", font=("Consolas", 10))
        self.temp_label.pack(anchor=tk.W, pady=2)

    def toggle_infinite_mode(self):
        if self.infinite_var.get():
            self.loops_entry.config(state="disabled")
        else:
            self.loops_entry.config(state="normal")

    def update_stats_loop(self):
        if self.has_nvml:
            try:
                utilization = pynvml.nvmlDeviceGetUtilizationRates(self.nvml_handle)
                self.gpu_util_label.config(text=f"Uso da GPU: {utilization.gpu}%")
                
                temp = pynvml.nvmlDeviceGetTemperature(self.nvml_handle, pynvml.NVML_TEMPERATURE_GPU)
                if temp > self.max_temp:
                    self.max_temp = temp
                self.temp_label.config(text=f"Temp: {temp}°C (Pico: {self.max_temp}°C)")
            except Exception:
                pass
                
        if torch.cuda.is_available():
            vram_allocated = torch.cuda.memory_allocated(0) / (1024**3)
            if vram_allocated > self.max_vram:
                self.max_vram = vram_allocated
            self.vram_label.config(text=f"VRAM: {vram_allocated:.2f} GB (Pico: {self.max_vram:.2f} GB)")
            
        if self.is_running and self.start_time:
            elapsed = int(time.time() - self.start_time)
            mins, secs = divmod(elapsed, 60)
            start_str = datetime.fromtimestamp(self.start_time).strftime('%d/%m/%Y %H:%M:%S')
            self.time_label.config(text=f"Início: {start_str} | Tempo Decorrido: {mins:02d}:{secs:02d}")
            
        self.root.after(500, self.update_stats_loop)

    def write_success_log(self, elapsed_str, timestamp):
        total_runs = self.success_loops + self.failed_loops
        file_exists = os.path.exists(self.log_file)
        with open(self.log_file, "a", encoding="utf-8") as f:
            if not file_exists:
                f.write("Loop,Status,MaxTemp,TimeElapsed,DateTime\n")
            f.write(f"{total_runs},Success,{self.max_temp}°C,{elapsed_str},{timestamp}\n")

    def write_error_log(self, exception_msg, timestamp):
        with open(self.error_file, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] Loop #{self.success_loops + self.failed_loops + 1} Falhou:\n")
            f.write(exception_msg)
            f.write("\n" + "="*50 + "\n")

    def start_test(self):
        if self.is_running: return
        
        if self.infinite_var.get():
            self.iterations = -1
        else:
            try:
                self.iterations = int(self.loops_var.get())
                if self.iterations <= 0: raise ValueError
            except ValueError:
                messagebox.showerror("Erro", "Por favor, digite um número inteiro de loops válido.")
                return
            
        self.is_running = True
        self.stop_requested = False
        self.start_time = time.time()
        self.success_loops = 0
        self.failed_loops = 0
        self.max_temp = 0
        self.max_vram = 0.0
        
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.infinite_check.config(state="disabled")
        self.intensity_combo.config(state="disabled")
        
        if self.iterations == -1:
            self.progress_bar.config(mode="indeterminate")
            self.progress_bar.start(10)
        else:
            self.progress_bar.config(mode="determinate", value=0)
            
        self.stage_var.set(0)
        self.loops_label.config(text="Loops -> Sucesso: 0 | Falha: 0")
        self.status_label.config(text="Status: Alocando Memória...")
        
        threading.Thread(target=self.run_stress_test, daemon=True).start()

    def stop_test(self):
        self.stop_requested = True
        self.status_label.config(text="Status: Parando... (Aguarde ciclo atual)")
        self.stop_btn.config(state=tk.DISABLED)

    def run_stress_test(self):
        device = torch.device("cuda")
        
        # Map Selected Dropdown value to Matrix Dimensions
        intensity = self.intensity_var.get()
        if "Leve" in intensity:
            size = 12000    # Uses ~2GB VRAM
        elif "Médio" in intensity:
            size = 25000    # Uses ~8GB VRAM
        elif "Forte" in intensity:
            size = 35000    # Uses ~15GB VRAM
        else:
            size = 42000    # Uses ~21GB VRAM (Máximo)

        loop_counter = 0
        
        try:
            while True:
                if self.stop_requested: break
                if self.iterations != -1 and loop_counter >= self.iterations: break
                
                try:
                    # Stage 1: Setup
                    self._update_stage(33, "Gerando tensores...")
                    a = torch.randn(size, size, device=device)
                    b = torch.randn(size, size, device=device)
                    
                    # Stage 2: Multiply
                    self._update_stage(66, "Multiplicando matrizes...")
                    c = torch.matmul(a, b)
                    
                    # Stage 3: Sync
                    self._update_stage(100, "Sincronizando GPU...")
                    torch.cuda.synchronize()
                    
                    del a, b, c
                    self.success_loops += 1
                    
                    # Log successful loop
                    now = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
                    elapsed_sec = int(time.time() - self.start_time)
                    mins, secs = divmod(elapsed_sec, 60)
                    self.write_success_log(f"{mins:02d}:{secs:02d}", now)
                    
                except Exception as e:
                    self.failed_loops += 1
                    iter_err = traceback.format_exc()
                    now = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
                    self.write_error_log(iter_err, now)
                
                loop_counter += 1
                self.root.after(0, lambda lc=loop_counter: self._update_progress(lc))
                
        except Exception as e:
            self.root.after(0, lambda err=e: messagebox.showerror("Erro Crítico", str(err)))
        finally:
            torch.cuda.empty_cache()
            self.is_running = False
            self.root.after(0, self._reset_ui)

    def _update_stage(self, prog, text):
        self.root.after(0, lambda: self.stage_var.set(prog))
        self.root.after(0, lambda: self.stage_label.config(text=f"Estágio da Iteração: {text}"))
        
    def _update_progress(self, current_iter):
        if self.iterations == -1:
            self.status_label.config(text=f"Status: Executando... ({current_iter} loops realizados)")
        else:
            prog = (current_iter / self.iterations) * 100
            self.progress_bar.config(value=prog)
            self.status_label.config(text=f"Status: Executando... ({current_iter}/{self.iterations})")
            
        self.loops_label.config(text=f"Loops -> Sucesso: {self.success_loops} | Falha: {self.failed_loops}")

    def _reset_ui(self):
        status = "Status: Parado pelo Usuário." if self.stop_requested else "Status: Teste Concluído!"
        self.status_label.config(text=status)
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.infinite_check.config(state="normal")
        self.intensity_combo.config(state="readonly")
        self.toggle_infinite_mode() 
        self.progress_bar.stop()
        self.stage_var.set(0)
        self.stage_label.config(text="Estágio da Iteração: Ocioso")

if __name__ == "__main__":
    root = tk.Tk()
    app = GPUStressTestApp(root)
    root.mainloop()