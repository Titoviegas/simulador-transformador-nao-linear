import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import threading
import sys
from scipy.optimize import curve_fit  

# --- DADOS DE REFERENCIA ---
RAW_DATA = [
    [0, 0], [0.342, 10], [0.9035, 20], [1.3625, 30], [1.4807, 40], [1.5418, 50],
    [1.5813, 60], [1.6104, 70], [1.6316, 80], [1.6477, 90], [1.661, 100], [1.6727, 110],
    [1.682, 120], [1.6912, 130], [1.6983, 140], [1.7057, 150], [1.7118, 160], [1.716, 170],
    [1.7207, 180], [1.7262, 190], [1.7297, 200], [1.7339, 210], [1.7376, 220], [1.7416, 230],
    [1.7455, 240], [1.7479, 250], [1.7507, 260], [1.7549, 270], [1.7558, 280], [1.7596, 290],
    [1.7626, 300], [1.7639, 310], [1.7664, 320], [1.7684, 330], [1.7707, 340], [1.7732, 350],
    [1.7758, 360], [1.7771, 370], [1.779, 380], [1.7809, 390], [1.7834, 400], [1.7843, 410],
    [1.7874, 420], [1.7873, 430], [1.7902, 440], [1.7912, 450], [1.7939, 460], [1.7943, 470],
    [1.7958, 480], [1.7971, 490], [1.7997, 500], [1.8005, 510], [1.8021, 520], [1.8038, 530],
    [1.8046, 540], [1.8058, 550], [1.8076, 560], [1.8092, 570], [1.8103, 580], [1.8106, 590],
    [1.8125, 600], [1.8138, 610], [1.8144, 620], [1.8154, 630], [1.8171, 640], [1.8189, 650],
    [1.819, 660], [1.8202, 670], [1.822, 680], [1.8224, 690], [1.8239, 700], [1.8248, 710],
    [1.8256, 720], [1.8275, 730], [1.8277, 740], [1.8292, 750], [1.8302, 760], [1.8318, 770],
    [1.8317, 780], [1.8333, 790], [1.8339, 800]
]
DATA_B = np.array([p[0] for p in RAW_DATA])
DATA_H = np.array([p[1] for p in RAW_DATA])

# --- TOOLBAR PERSONALIZADA ---
class Toolbar(NavigationToolbar2Tk):
    toolitems = [t for t in NavigationToolbar2Tk.toolitems if t[0] != 'Save']

# --- GERENCIADOR DE CURSORES ---
class CursorManager:
    def __init__(self, canvas, ax):
        self.canvas = canvas
        self.ax = ax
        self.cursor_line = self.ax.axvline(x=0, color='gray', linestyle='--', linewidth=1, alpha=0)
        self.cursor_text = self.ax.text(0.02, 0.95, '', transform=self.ax.transAxes, 
                                        bbox=dict(boxstyle="round", fc="white", alpha=0.9, ec='gray'),
                                        fontweight='bold', fontsize=9, visible=False, color='black')
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)

    def on_mouse_move(self, event):
        if not event.inaxes or event.inaxes != self.ax: 
            self.cursor_line.set_alpha(0)
            self.cursor_text.set_visible(False)
            self.canvas.draw_idle()
            return

        x_mouse = event.xdata
        lines = [l for l in self.ax.get_lines() if l != self.cursor_line and l.get_visible()]
        if not lines: return

        text_info = []
        text_info.append(f"X = {x_mouse:.4f}")
        
        found_data = False
        for line in lines:
            x_data = line.get_xdata()
            y_data = line.get_ydata()
            if len(x_data) < 2: continue
            if x_mouse < x_data[0] or x_mouse > x_data[-1]: continue
            
            y_val = np.interp(x_mouse, x_data, y_data)
            label = line.get_label()
            if label and not label.startswith('_'):
                lbl = label.replace("Linear", "Lin").replace("Fröhlich", "Fro").replace("TgHyp", "TgH")
                text_info.append(f"{lbl}: {y_val:.2f}")
                found_data = True

        if found_data:
            self.cursor_line.set_xdata([x_mouse])
            self.cursor_line.set_alpha(0.8)
            self.cursor_text.set_text("\n".join(text_info))
            self.cursor_text.set_visible(True)
            self.canvas.draw_idle()

# --- APP PRINCIPAL ---
class SimuladorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Simulador - Transformador Monofásico - TCC")
        self.root.geometry("1360x950") 
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        self.is_running = False
        self.last_results = None 

        # --- LAYOUT ESQUERDO (Painel de Controle) ---
        frame_container = ttk.Frame(root)
        frame_container.place(x=10, y=10, width=350, height=930)
        
        canvas_scroll = tk.Canvas(frame_container)
        scrollbar = ttk.Scrollbar(frame_container, orient="vertical", command=canvas_scroll.yview)
        self.scrollable_frame = ttk.Frame(canvas_scroll)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas_scroll.configure(scrollregion=canvas_scroll.bbox("all"))
        )

        canvas_scroll.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas_scroll.configure(yscrollcommand=scrollbar.set)

        canvas_scroll.pack(side="top", fill="both", expand=True)
        scrollbar.place(relx=1.0, rely=0, relheight=1.0, anchor="ne") 

        # --- LAYOUT DIREITO (Gráficos) ---
        frame_right = ttk.Frame(root)
        frame_right.place(x=370, y=10, width=980, height=930)

        self.notebook = ttk.Notebook(frame_right)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_voltage = ttk.Frame(self.notebook)
        self.tab_current = ttk.Frame(self.notebook)
        self.tab_bxh = ttk.Frame(self.notebook)
        self.tab_fft = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_voltage, text="  Tensão  ")
        self.notebook.add(self.tab_current, text="  Correntes  ")
        self.notebook.add(self.tab_bxh, text="  Magnetização  ")
        self.notebook.add(self.tab_fft, text="  FFT  ")

        self.setup_chart_voltage()
        self.setup_chart_current()
        self.setup_chart_bxh()
        self.setup_chart_fft()

        # --- CONTROLES ---
        self.entries = {}

        def add_input(parent, label, val, key, r, c):
            ttk.Label(parent, text=label).grid(row=r, column=c*2, sticky="w", padx=2, pady=2)
            entry = ttk.Entry(parent, width=8) 
            entry.insert(0, str(val))
            entry.grid(row=r, column=c*2+1, sticky="w", padx=2, pady=2)
            self.entries[key] = entry

        # 1. CIRCUITO
        lf_circ = ttk.LabelFrame(self.scrollable_frame, text="1. Circuito Elétrico", padding=5)
        lf_circ.pack(fill="x", pady=5, padx=5)
        add_input(lf_circ, "R1 (Ω):", 7.86, 'R1', 0, 0)      ; add_input(lf_circ, "R2 (Ω):", 0.29, 'R2', 0, 1)
        add_input(lf_circ, "L1 (H):", 0.0194, 'L1', 1, 0)  ; add_input(lf_circ, "L2 (H):", 0.00077, 'L2', 1, 1)
        add_input(lf_circ, "N1:", 578, 'N1', 2, 0)   ; add_input(lf_circ, "N2:", 110, 'N2', 2, 1)
        ttk.Label(lf_circ, text="R Carga (Ω):").grid(row=3, column=0, sticky="e", padx=2, pady=2)
        e_rc = ttk.Entry(lf_circ, width=8)
        e_rc.insert(0, "9.6")
        e_rc.grid(row=3, column=1, sticky="w", padx=2, pady=2)
        self.entries['Rcarga'] = e_rc

        # 2. GEOMETRIA
        lf_geo = ttk.LabelFrame(self.scrollable_frame, text="2. Geometria do Núcleo", padding=5)
        lf_geo.pack(fill="x", pady=5, padx=5)
        add_input(lf_geo, "Área S (m²):", 0.00075, 'S', 0, 0)
        add_input(lf_geo, "Comp lm (m):", 0.168, 'lm', 0, 1)

        # 3. PARÂMETROS DOS MODELOS 
        lbl_params = ttk.Label(self.scrollable_frame, text="3. Parâmetros dos Modelos", font=("Arial", 9, "bold"))
        lbl_params.pack(anchor="w", padx=5, pady=(10, 0))
        
        param_notebook = ttk.Notebook(self.scrollable_frame)
        param_notebook.pack(fill="x", padx=5, pady=5)

        # Aba Linear
        tab_lin = ttk.Frame(param_notebook)
        param_notebook.add(tab_lin, text="Linear")
        ttk.Label(tab_lin, text="Linearidade ideal (Sem saturação)", font=("Arial", 8, "italic"), foreground="#007acc").grid(row=0, column=0, columnspan=4, sticky="w", pady=5)
        add_input(tab_lin, "Perm (µr):", 5000, 'mur_lin', 1, 0)

        # Aba Fröhlich
        tab_fro = ttk.Frame(param_notebook)
        param_notebook.add(tab_fro, text="Fröhlich")
        ttk.Label(tab_fro, text="Ctes 'γ' e 'δ'", font=("Arial", 8, "italic"), foreground="#cc0000").grid(row=0, column=0, columnspan=4, sticky="w", pady=5)
        add_input(tab_fro, "µr (1/(γ*µ0)):", 5000, 'mur_fro', 1, 0)
        add_input(tab_fro, "B Sat (1/δ):", 1.1, 'Bsat_fro', 1, 1)

        # Aba Hiperbólica
        tab_hip = ttk.Frame(param_notebook)
        param_notebook.add(tab_hip, text="TgHyp")
        ttk.Label(tab_hip, text="Ctes 'α' e 'β'", font=("Arial", 8, "italic"), foreground="#009900").grid(row=0, column=0, columnspan=4, sticky="w", pady=5)
        add_input(tab_hip, "µr ((α*Bsat)/µ0))", 5000, 'mur_hip', 1, 0)
        add_input(tab_hip, "B Sat (β):", 1.1, 'Bsat_hip', 1, 1)

        # BOTÃO DE CALIBRAÇÃO
        btn_calib = tk.Button(self.scrollable_frame, text="AJUSTE CURVA DE REFERENCIA", 
                              bg="#ffdd55", fg="black", font=('Arial', 9, 'bold'), command=self.fit_experimental_data)
        btn_calib.pack(fill="x", pady=5, padx=10)

        # 6. FONTE
        lf_src = ttk.LabelFrame(self.scrollable_frame, text="4. Fonte e Análise", padding=5)
        lf_src.pack(fill="x", pady=5, padx=5)
        add_input(lf_src, "V Pico:", 179.6, 'Vpico', 0, 0) ; add_input(lf_src, "Freq:", 60.0, 'f', 0, 1)
        add_input(lf_src, "Ciclos:", 20, 'cycles', 1, 0)    ; add_input(lf_src, "Passo:", 1e-6, 'dt', 1, 1)
        
        # --- SELETOR DE ONDA  ---
        ttk.Label(lf_src, text="Fase Inicial:").grid(row=2, column=0, sticky="e", padx=2, pady=2)
        self.wave_type = tk.StringVar(value="cos") 
        frame_wave = ttk.Frame(lf_src)
        frame_wave.grid(row=2, column=1, sticky="w", columnspan=2)
        
        # Radiobuttons compactos
        rb1 = ttk.Radiobutton(frame_wave, text="90°", variable=self.wave_type, value="cos")
        rb1.pack(side="left", padx=2)
        rb2 = ttk.Radiobutton(frame_wave, text="0°", variable=self.wave_type, value="sin")
        rb2.pack(side="left", padx=2)


        # 7. VISUALIZAÇÃO
        lf_view = ttk.LabelFrame(self.scrollable_frame, text="5. Janela de Tempo", padding=5)
        lf_view.pack(fill="x", pady=5, padx=5)
        self.view_mode = tk.StringVar(value="transient")
        ttk.Radiobutton(lf_view, text="Início", variable=self.view_mode, value="transient", command=self.refresh_plot_if_ready).grid(row=0, column=0, padx=2)
        ttk.Radiobutton(lf_view, text="Fim", variable=self.view_mode, value="steady", command=self.refresh_plot_if_ready).grid(row=0, column=1, padx=2)
        ttk.Radiobutton(lf_view, text="Tudo", variable=self.view_mode, value="all", command=self.refresh_plot_if_ready).grid(row=0, column=2, padx=2)

        # 8. CONTROLE DE PLOTAGEM
        lf_layers = ttk.LabelFrame(self.scrollable_frame, text="6. Controle de Camadas", padding=5)
        lf_layers.pack(fill="x", pady=5, padx=5)

        ttk.Label(lf_layers, text="Modelo", font=("Arial", 8, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(lf_layers, text="I1", font=("Arial", 8, "bold")).grid(row=0, column=1, padx=5)
        ttk.Label(lf_layers, text="I2", font=("Arial", 8, "bold")).grid(row=0, column=2, padx=5)
        ttk.Label(lf_layers, text="Mag", font=("Arial", 8, "bold")).grid(row=0, column=3, padx=5)

        # Linear
        self.var_lin_i1 = tk.BooleanVar(value=True)
        self.var_lin_i2 = tk.BooleanVar(value=False)
        self.var_lin_b  = tk.BooleanVar(value=True)
        ttk.Label(lf_layers, text="Linear", foreground="#007acc", font=("Arial", 9, "bold")).grid(row=1, column=0, sticky="w", pady=5)
        ttk.Checkbutton(lf_layers, variable=self.var_lin_i1, command=self.refresh_plot_if_ready).grid(row=1, column=1)
        ttk.Checkbutton(lf_layers, variable=self.var_lin_i2, command=self.refresh_plot_if_ready).grid(row=1, column=2)
        ttk.Checkbutton(lf_layers, variable=self.var_lin_b, command=self.refresh_plot_if_ready).grid(row=1, column=3)

        # Fröhlich
        self.var_fro_i1 = tk.BooleanVar(value=True)
        self.var_fro_i2 = tk.BooleanVar(value=False)
        self.var_fro_b  = tk.BooleanVar(value=True)
        ttk.Label(lf_layers, text="Fröhlich", foreground="#cc0000", font=("Arial", 9, "bold")).grid(row=2, column=0, sticky="w", pady=5)
        ttk.Checkbutton(lf_layers, variable=self.var_fro_i1, command=self.refresh_plot_if_ready).grid(row=2, column=1)
        ttk.Checkbutton(lf_layers, variable=self.var_fro_i2, command=self.refresh_plot_if_ready).grid(row=2, column=2)
        ttk.Checkbutton(lf_layers, variable=self.var_fro_b, command=self.refresh_plot_if_ready).grid(row=2, column=3)

        # Tg Hiperbólica
        self.var_hip_i1 = tk.BooleanVar(value=True)
        self.var_hip_i2 = tk.BooleanVar(value=False)
        self.var_hip_b  = tk.BooleanVar(value=True)
        ttk.Label(lf_layers, text="Tg Hiperbólica", foreground="#009900", font=("Arial", 9, "bold")).grid(row=3, column=0, sticky="w", pady=5)
        ttk.Checkbutton(lf_layers, variable=self.var_hip_i1, command=self.refresh_plot_if_ready).grid(row=3, column=1)
        ttk.Checkbutton(lf_layers, variable=self.var_hip_i2, command=self.refresh_plot_if_ready).grid(row=3, column=2)
        ttk.Checkbutton(lf_layers, variable=self.var_hip_b, command=self.refresh_plot_if_ready).grid(row=3, column=3)

        # CHECKBOX DE PONTOS EXPERIMENTAIS
        self.var_show_exp = tk.BooleanVar(value=True)
        ttk.Checkbutton(lf_layers, text="Mostrar Pontos Exp.", variable=self.var_show_exp, command=self.refresh_plot_if_ready).grid(row=4, column=0, columnspan=4, pady=5)

        # EXTRAS
        lf_extra = ttk.LabelFrame(self.scrollable_frame, text="Opções Extras", padding=5)
        lf_extra.pack(fill="x", pady=5, padx=5)
        self.var_fft = tk.BooleanVar(value=False) 
        chk_fft = ttk.Checkbutton(lf_extra, text="Calcular FFT", variable=self.var_fft)
        chk_fft.pack(anchor="w")

        # Botão Rodar
        self.btn_run = tk.Button(self.scrollable_frame, text="RODAR SIMULAÇÃO", bg="#333", fg="white", font=('Arial', 11, 'bold'), command=self.start_thread)
        self.btn_run.pack(fill="x", pady=15, padx=5)

        # STATUS 
        self.lbl_status = tk.Label(self.scrollable_frame, text="Pronto.", fg="gray", font=("Arial", 9))
        self.lbl_status.pack(side=tk.BOTTOM, pady=5)


    # --- FUNÇÃO DE CALIBRAÇÃO ---
    def fit_experimental_data(self):
        try:
            mu0 = 4 * np.pi * 1e-7
            H_data = DATA_H
            B_data = DATA_B

            # --- A. AJUSTE LINEAR ---
            mask_lin = H_data <= 25
            h_lin = H_data[mask_lin]
            b_lin = B_data[mask_lin]
            
            def func_linear(h, mur):
                return mur * mu0 * h
            
            popt_lin, _ = curve_fit(func_linear, h_lin, b_lin)
            calc_mu_lin = popt_lin[0]


            # --- B. AJUSTE FRÖHLICH ---
            def func_frohlich(h, a, b):
                return h / (a + b * h)
            
            p0_fro = [1/(5000*mu0), 1/1.8] 
            popt_fro, _ = curve_fit(func_frohlich, H_data, B_data, p0=p0_fro, bounds=(0, np.inf))
            calc_mu_fro = 1.0 / (popt_fro[0] * mu0)
            calc_bsat_fro = 1.0 / popt_fro[1]


            # --- C. AJUSTE TANH ---
            def func_tanh(h, mur, bsat):
                return bsat * np.tanh( (mur * mu0 * h) / bsat )
            
            p0_tanh = [5000, 1.8]
            popt_tanh, _ = curve_fit(func_tanh, H_data, B_data, p0=p0_tanh, bounds=(0, np.inf))
            calc_mu_tanh = popt_tanh[0]
            calc_bsat_tanh = popt_tanh[1]


            # --- ATUALIZAR INTERFACE ---
            # Linear
            self.entries['mur_lin'].delete(0, tk.END); self.entries['mur_lin'].insert(0, f"{calc_mu_lin:.0f}")

            # Fröhlich
            self.entries['mur_fro'].delete(0, tk.END); self.entries['mur_fro'].insert(0, f"{calc_mu_fro:.0f}")
            self.entries['Bsat_fro'].delete(0, tk.END); self.entries['Bsat_fro'].insert(0, f"{calc_bsat_fro:.3f}")
            
            # Tanh
            self.entries['mur_hip'].delete(0, tk.END); self.entries['mur_hip'].insert(0, f"{calc_mu_tanh:.0f}")
            self.entries['Bsat_hip'].delete(0, tk.END); self.entries['Bsat_hip'].insert(0, f"{calc_bsat_tanh:.3f}")

            messagebox.showinfo("Sucesso", 
                f"Calibração Concluída!\n\n"
                f"--- LINEAR ---\n  µr = {calc_mu_lin:.0f}\n\n"
                f"--- FRÖHLICH ---\n  µr = {calc_mu_fro:.0f}\n  Bsat = {calc_bsat_fro:.3f}\n\n"
                f"--- TG HIPERBÓLICA ---\n  µr = {calc_mu_tanh:.0f}\n  Bsat = {calc_bsat_tanh:.3f}")

        except Exception as e:
            messagebox.showerror("Erro na Calibração", str(e))

    # --- PLOT SETUP ---
    def setup_chart_voltage(self):
        self.fig_v = plt.Figure(figsize=(5, 4), dpi=100)
        self.ax_v = self.fig_v.add_subplot(111)
        self.ax_v.set_title("Tensão de Entrada", fontsize=10, weight='bold')
        self.ax_v.set_ylabel("Tensão (V)")
        self.ax_v.set_xlabel("Tempo (ms)")
        self.ax_v.grid(True, linestyle='--', alpha=0.6)
        self.canvas_v = FigureCanvasTkAgg(self.fig_v, master=self.tab_voltage)
        self.canvas_v.draw()
        Toolbar(self.canvas_v, self.tab_voltage).pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas_v.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.cursor_v = CursorManager(self.canvas_v, self.ax_v)

    def setup_chart_current(self):
        self.fig_i = plt.Figure(figsize=(5, 4), dpi=100)
        self.ax_i = self.fig_i.add_subplot(111)
        self.ax_i.set_title("Correntes", fontsize=10, weight='bold')
        self.ax_i.set_ylabel("Corrente (A)")
        self.ax_i.set_xlabel("Tempo (ms)")
        self.ax_i.grid(True, linestyle='--', alpha=0.6)
        self.canvas_i = FigureCanvasTkAgg(self.fig_i, master=self.tab_current)
        self.canvas_i.draw()
        Toolbar(self.canvas_i, self.tab_current).pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas_i.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.cursor_i = CursorManager(self.canvas_i, self.ax_i)

    def setup_chart_bxh(self):
        self.fig_b = plt.Figure(figsize=(5, 4), dpi=100)
        self.ax_b = self.fig_b.add_subplot(111)
        self.ax_b.set_title("Magnetização", fontsize=10, weight='bold')
        self.ax_b.set_ylabel("indução B (T)")
        self.ax_b.set_xlabel("Campo H (A/m)")
        self.ax_b.grid(True, linestyle='--', alpha=0.6)
        self.canvas_b = FigureCanvasTkAgg(self.fig_b, master=self.tab_bxh)
        self.canvas_b.draw()
        Toolbar(self.canvas_b, self.tab_bxh).pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas_b.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.cursor_b = CursorManager(self.canvas_b, self.ax_b)

    def setup_chart_fft(self):
        self.fig_f = plt.Figure(figsize=(5, 4), dpi=100)
        self.ax_f = self.fig_f.add_subplot(111)
        self.ax_f.set_title("FFT (Requer 'Calcular FFT' ativo)", fontsize=10, weight='bold')
        self.ax_f.set_ylabel("Amp")
        self.ax_f.set_xlabel("Hz")
        self.ax_f.grid(True, linestyle='--', alpha=0.6)
        self.canvas_f = FigureCanvasTkAgg(self.fig_f, master=self.tab_fft)
        self.canvas_f.draw()
        Toolbar(self.canvas_f, self.tab_fft).pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas_f.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.cursor_f = CursorManager(self.canvas_f, self.ax_f)

    def on_closing(self):
        self.is_running = False
        self.root.destroy()
        sys.exit(0)
    
    def refresh_plot_if_ready(self):
        if self.last_results is not None:
            self.plot_results(self.last_results)

    def start_thread(self):
        if self.is_running: return
        self.is_running = True
        self.btn_run.config(state=tk.DISABLED)
        self.lbl_status.config(text="CALCULANDO...", fg="blue")
        t = threading.Thread(target=self.run_simulation, daemon=True)
        t.start()

    # --- SIMULAÇÃO ---
    def run_simulation(self):
        try:
            def get_val(key): return float(self.entries[key].get())
            Vpico, f, dt = get_val('Vpico'), get_val('f'), get_val('dt')
            cycles = get_val('cycles')
            if cycles <= 0: cycles = 1.0
            tf = cycles / f 

            R1, L1, N1 = get_val('R1'), get_val('L1'), get_val('N1')
            R2, L2, N2 = get_val('R2'), get_val('L2'), get_val('N2')
            Rcarga = get_val('Rcarga')
            
            # Parametros Compartilhados
            S, lm = get_val('S'), get_val('lm')
            clamp = 0.999
            mu0 = 4 * np.pi * 1e-7
            
            # Parametros Individuais
            mur_lin = get_val('mur_lin')
            
            mur_fro = get_val('mur_fro')
            Bsat_fro = get_val('Bsat_fro')
            
            mur_hip = get_val('mur_hip')
            Bsat_hip = get_val('Bsat_hip')
            
            num_passos = int(tf / dt) + 1
            t_vec = np.linspace(0, tf, num_passos)
            
            # --- SELEÇÃO DE ONDA ---
            if self.wave_type.get() == 'sin':
                def get_v_fonte(t): return Vpico * np.sin(2 * np.pi * f * t)
            else:
                def get_v_fonte(t): return Vpico * np.cos(2 * np.pi * f * t)

            e1_vec = get_v_fonte(t_vec)

            def run_rk4(model_type):
                i1, i2, phi = np.zeros(num_passos), np.zeros(num_passos), np.zeros(num_passos)
                
                # Setup Específico de cada Modelo
                if model_type == 'frolich':
                    pa = 1.0 / (mur_fro * mu0) 
                    pb = 1.0 / Bsat_fro      
                
                elif model_type == 'linear':
                    R_const = lm / (mur_lin * mu0 * S) 

                elif model_type == 'tghip':
                    beta = Bsat_hip           
                    mu_in = mur_hip * mu0
                
                def calc_derivs(i1_v, i2_v, phi_v, v_fonte):                    
                    if model_type == 'frolich':
                        B_val = phi_v / S                        
                        limit = Bsat_fro * clamp 
                        if abs(B_val) >= limit: B_val = np.sign(B_val) * limit                        
                        den = (1.0 - pb * abs(B_val))
                        if den < 1e-9: den = 1e-9
                        dh = pa / (den * den)
                        R_din = (lm / S) * dh
                    
                    elif model_type == 'linear':
                        R_din = R_const
                    
                    elif model_type == 'tghip':
                        B_val = phi_v / S
                        limit = beta * clamp
                        if abs(B_val) >= limit: B_val = np.sign(B_val) * limit        
                        ratio = (B_val / beta)**2
                        denom = mu_in * (1.0 - ratio)
                        if denom < 1e-9: denom = 1e-9                    
                        dh = 1.0 / denom
                        R_din = (lm / S) * dh
                    
                    tA = N1 / L1
                    tB = N2 / L2
                    u1 = v_fonte - R1 * i1_v
                    u2 = -(Rcarga + R2) * i2_v 
                    
                    num = (tA * u1 ) - (tB * u2 )
                    den = (tA * N1 ) + (tB * N2 ) + R_din
                    dphi = num / den
                    di1 = (u1 - N1 * dphi) / L1
                    di2 = (u2 + N2 * dphi) / L2
                    return di1, di2, dphi

                for k in range(1, num_passos):
                    if not self.is_running: break
                    t_n = t_vec[k-1]
                    io1, io2, pho = i1[k-1], i2[k-1], phi[k-1]
                    v1 = get_v_fonte(t_n)
                    v2 = get_v_fonte(t_n + 0.5 * dt)
                    v3 = v2  # O instante de k3 é idêntico ao de k2
                    v4 = get_v_fonte(t_n + dt)

                    k1a, k1b, k1c = calc_derivs(io1, io2, pho, v1)
                    k2a, k2b, k2c = calc_derivs(io1 + 0.5*dt*k1a, io2 + 0.5*dt*k1b, pho + 0.5*dt*k1c, v2)
                    k3a, k3b, k3c = calc_derivs(io1 + 0.5*dt*k2a, io2 + 0.5*dt*k2b, pho + 0.5*dt*k2c, v3)
                    k4a, k4b, k4c = calc_derivs(io1 + dt*k3a, io2 + dt*k3b, pho + dt*k3c, v4)
                    
                    i1[k] = io1 + (dt/6.0)*(k1a + 2*k2a + 2*k3a + k4a)
                    i2[k] = io2 + (dt/6.0)*(k1b + 2*k2b + 2*k3b + k4b)
                    phi[k] = pho + (dt/6.0)*(k1c + 2*k2c + 2*k3c + k4c)
                
                return (i1, i2, (N1*i1 - N2*i2)/lm, phi/S)

            res_lin = run_rk4('linear')
            res_fro = run_rk4('frolich')
            res_hip = run_rk4('tghip')

            # FFT Opcional
            fft_lin, fft_fro, fft_hip = (None,None), (None,None), (None,None)
            
            if self.var_fft.get():
                def get_fft(vec):
                    N = len(vec)
                    # Downsample se for muito grande
                    if N > 200000:
                        fac = N // 200000
                        vec = vec[::fac]
                        dtt = dt * fac
                        N = len(vec)
                    else: dtt = dt
                    yf = np.fft.fft(vec)
                    xf = np.fft.fftfreq(N, dtt)[:N//2]
                    mag = 2.0/N * np.abs(yf[0:N//2])
                    mag[0] /= 2.0
                    return xf, mag
                
                fft_lin = get_fft(res_lin[0])
                fft_fro = get_fft(res_fro[0])
                fft_hip = get_fft(res_hip[0])

            self.last_results = {
                't': t_vec, 'e1': e1_vec,
                'lin': res_lin, 'fro': res_fro, 'hip': res_hip,
                'ffts': {'lin': fft_lin, 'fro': fft_fro, 'hip': fft_hip},
                'bsat': Bsat_fro 
            }
            
            if self.is_running:
                self.root.after(0, self.plot_results, self.last_results)

        except Exception as e:
            if self.is_running:
                self.root.after(0, self.show_error, str(e))

    def plot_results(self, results):
        self.btn_run.config(state=tk.NORMAL)
        self.lbl_status.config(text="Concluído.", fg="green")
        self.is_running = False
        
        mode = self.view_mode.get()
        t = results['t']
        e1 = results['e1'] 
        
        # Recorte
        total = len(t)
        dt_val = float(self.entries['dt'].get())
        freq = float(self.entries['f'].get())
        pts_ciclo = int(1.0/(freq*dt_val))
        visiveis = 5 * pts_ciclo
        
        s, e = 0, total

        if mode == 'transient':
            e = min(total, visiveis)
        elif mode == 'steady':
            if total > visiveis: s = total - visiveis
        
        step = max(1, (e-s)//5000)
        sl = slice(s, e, step)
        t_p = t[sl] * 1000
        e1_p = e1[sl] 

        # 1. Tensão
        self.ax_v.clear()
        self.ax_v.plot(t_p, e1_p, 'b', lw=1)
        self.ax_v.set_title(f"Tensão de Entrada", fontsize=9, weight='bold')
        self.ax_v.set_ylabel("Tensão (V)")
        self.ax_v.set_xlabel("Tempo (ms)")
        self.ax_v.grid(True, linestyle='--', alpha=0.6)
        if len(t_p) > 0: self.ax_v.set_xlim([t_p[0], t_p[-1]])
        self.canvas_v.draw()

        # 2. Corrente
        self.ax_i.clear()
        
        has_lines = False
        
        # Lin
        if self.var_lin_i1.get(): 
            self.ax_i.plot(t_p, results['lin'][0][sl], '#4da6ff', label='Lin(I1)', lw=1)
            has_lines = True
        if self.var_lin_i2.get(): 
            self.ax_i.plot(t_p, results['lin'][1][sl], '#4da6ff', ls='--', label='Lin(I2)', lw=1)
            has_lines = True
        # Fro
        if self.var_fro_i1.get(): 
            self.ax_i.plot(t_p, results['fro'][0][sl], 'red', label='Fro(I1)', lw=1.2)
            has_lines = True
        if self.var_fro_i2.get(): 
            self.ax_i.plot(t_p, results['fro'][1][sl], 'darkred', ls='--', label='Fro(I2)', lw=1)
            has_lines = True
        # Hip
        if self.var_hip_i1.get(): 
            self.ax_i.plot(t_p, results['hip'][0][sl], 'green', label='TgHyp(I1)', lw=1)
            has_lines = True 
        if self.var_hip_i2.get(): 
            self.ax_i.plot(t_p, results['hip'][1][sl], 'darkgreen', ls='--', label='TgHyp(I2)', lw=1)
            has_lines = True
        
        self.ax_i.set_title(f"Correntes", fontsize=9, weight='bold')
        self.ax_i.set_ylabel("Corrente (A)")
        self.ax_i.set_xlabel("Tempo (ms)")
        if has_lines: self.ax_i.legend(loc='upper right', fontsize='small')
        self.ax_i.grid(True, ls='--', alpha=0.6)
        if len(t_p) > 0: self.ax_i.set_xlim([t_p[0], t_p[-1]])
        self.canvas_i.draw()

        # 3. BxH
        self.ax_b.clear()
        has_lines_b = False

        # PLOTAR PONTOS EXPERIMENTAIS 
        if self.var_show_exp.get():
            self.ax_b.scatter(DATA_H, DATA_B, color='black', s=10, marker='x', label='Exp.', zorder=5)
            has_lines_b = True

        if self.var_lin_b.get(): 
            self.ax_b.plot(results['lin'][2][sl], results['lin'][3][sl], '#4da6ff', label='Lin', lw=1)
            has_lines_b = True
        if self.var_fro_b.get(): 
            self.ax_b.plot(results['fro'][2][sl], results['fro'][3][sl], 'red', label='Fro', lw=1.5)
            has_lines_b = True
        if self.var_hip_b.get(): 
            self.ax_b.plot(results['hip'][2][sl], results['hip'][3][sl], 'green', label='TgHyp', lw=1)
            has_lines_b = True
        
        self.ax_b.set_title("Magnetização", fontsize=9, weight='bold')
        self.ax_b.set_ylabel("Indução B (T)")
        self.ax_b.set_xlabel("Campo H (A/m)")
        if has_lines_b: self.ax_b.legend(loc='lower right', fontsize='small')
        self.ax_b.grid(True, ls='--', alpha=0.6)
        self.canvas_b.draw()

        # 4. FFT 
        self.ax_f.clear()
        if not self.var_fft.get():
            self.ax_f.text(0.5, 0.5, "Cálculo FFT Desativado", ha='center', transform=self.ax_f.transAxes)
        else:
            freq_fund = float(self.entries['f'].get())
            max_f = 600

            harmonics = np.arange(0, max_f + 1, freq_fund)
            self.ax_f.set_xticks(harmonics)

            labels = ["DC" if h == 0 else f"{int(h)}" for h in harmonics]
            self.ax_f.set_xticklabels(labels, rotation=0, fontsize=9)

            # Função interna para plotar com deslocamento
            def pfft(d, c, l, shift=0):
                if d[0] is None: return
                xf, yf = d
                
                idx = [np.abs(xf - h).argmin() for h in harmonics]
                
                # Filtrar indices validos
                valid_x = []
                valid_y = []
                for i in idx:
                    if i < len(yf):
                        valid_x.append(xf[i])
                        valid_y.append(yf[i])
                
                # Aplicar o Shift apenas visualmente
                vx = np.array(valid_x) + shift
                vy = np.array(valid_y)
                
                if len(vx) > 0:
                    self.ax_f.vlines(x=vx, ymin=0, ymax=vy, color=c, alpha=0.6, linewidth=2, label=l)
                    self.ax_f.plot(vx, vy, color=c, marker='o', linestyle='None', markersize=4)

            # Chamadas com Deslocamento (Shift)
            # Azul um pouco pra esquerda, Vermelho no centro, Verde pra direita
            if self.var_lin_i1.get(): pfft(results['ffts']['lin'], '#4da6ff', 'Lin', shift=-4)
            if self.var_fro_i1.get(): pfft(results['ffts']['fro'], 'red', 'Fro', shift=0)
            if self.var_hip_i1.get(): pfft(results['ffts']['hip'], 'green', 'TgHyp', shift=+4)
            
            self.ax_f.set_xlim(left=-10, right=max_f)
            if has_lines: self.ax_f.legend(loc='upper right', fontsize='small')

        self.ax_f.set_title("Espectro de Frequência (I1)", fontsize=9, weight='bold')
        self.ax_f.set_ylabel("Amplitude (A)")
        self.ax_f.set_xlabel("Frequência (Hz)")
        self.ax_f.grid(True, ls='--', alpha=0.3)
        self.canvas_f.draw()

        # Refresh Cursors
        self.cursor_v = CursorManager(self.canvas_v, self.ax_v)
        self.cursor_i = CursorManager(self.canvas_i, self.ax_i)
        self.cursor_b = CursorManager(self.canvas_b, self.ax_b)
        self.cursor_f = CursorManager(self.canvas_f, self.ax_f)

    def show_error(self, msg):
        self.btn_run.config(state=tk.NORMAL)
        self.is_running = False
        self.lbl_status.config(text="Erro!", fg="red")
        messagebox.showerror("Erro", msg)

if __name__ == "__main__":
    root = tk.Tk()
    app = SimuladorApp(root)
    root.mainloop()