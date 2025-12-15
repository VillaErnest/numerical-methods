import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import importlib
import json
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations, implicit_multiplication_application
)
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation

COLORS = {
    'bg': '#f8fafc',
    'primary': '#3b82f6',
    'primary_hover': '#2563eb',
    'secondary': '#64748b',
    'success': '#10b981',
    'danger': '#ef4444',
    'text': '#1e293b',
    'text_secondary': '#64748b',
    'border': '#e2e8f0',
    'card': '#ffffff',
    'sidebar': '#0f172a',
    'sidebar_light': '#1e293b',
}

CONFIG_FILE = Path(__file__).parent / "config.json"

def parse_function(func_str):
    if callable(func_str): 
        return func_str
    
    if not isinstance(func_str, str):
        raise ValueError("Expected function expression as string")
    
    try:
        x = sp.symbols("x")
        transformations = standard_transformations + (implicit_multiplication_application,)
        clean_str = str(func_str).replace("^", "**")        
        expr = parse_expr(clean_str, transformations=transformations)
        return sp.lambdify(x, expr, modules=["numpy", "math"])
    except Exception as e:
        raise ValueError(f"Invalid function expression: {e}")

class ModernButton(tk.Canvas):    
    def __init__(self, parent, text, command, bg_color=COLORS['primary'], hover_color=COLORS['primary_hover'], height=35, width=None):
        super().__init__(parent, height=height, width=width, highlightthickness=0, bg=parent['bg'])
        self.bg_color = bg_color
        self.hover_color = hover_color
        self.command = command
        self.rect = self.create_rectangle(0, 0, 0, 0, fill=self.bg_color, outline='', tags='btn')
        self.text_id = self.create_text(0, 0, text=text, fill='white', font=('Segoe UI Semibold', 9), tags='btn')
        self.bind('<Configure>', self._draw)
        self.bind('<Button-1>', lambda e: self.command())
        self.bind('<Enter>', lambda e: self.itemconfig(self.rect, fill=self.hover_color))
        self.bind('<Leave>', lambda e: self.itemconfig(self.rect, fill=self.bg_color))

    def _draw(self, event=None):
        w, h = self.winfo_width(), self.winfo_height()
        self.coords(self.rect, 0, 0, w, h)
        self.coords(self.text_id, w/2, h/2)

class OutputRenderer:    
    def __init__(self, parent):
        self.parent = parent
        self.outputs = []
        self.canvas = None
        self.scrollable_frame = None
        
    def clear(self):
        for out in self.outputs:
            if out.get('animation'):
                try:
                    out['animation'].event_source.stop()
                except:
                    pass
        
        for widget in self.parent.winfo_children():
            widget.destroy()
        
        self.outputs.clear()
        self.canvas = None
        self.scrollable_frame = None
        
    def render(self, results):
        self.clear()
        if not results:
            tk.Label(self.parent, text="No results to display", 
                    font=('Segoe UI', 10), bg=COLORS['bg']).pack(pady=20)
            return
            
        canvas_widget = tk.Canvas(self.parent, bg=COLORS['bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.parent, orient="vertical", command=canvas_widget.yview)
        self.scrollable_frame = tk.Frame(canvas_widget, bg=COLORS['bg'])
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas_widget.configure(scrollregion=canvas_widget.bbox("all"))
        )
        
        canvas_win = canvas_widget.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        
        def on_canvas_configure(event):
            canvas_widget.itemconfig(canvas_win, width=event.width)
        
        canvas_widget.bind('<Configure>', on_canvas_configure)
        canvas_widget.configure(yscrollcommand=scrollbar.set)
        
        def _on_mousewheel(event):
            canvas_widget.yview_scroll(int(-1*(event.delta/120)), "units")
        
        canvas_widget.bind_all("<MouseWheel>", _on_mousewheel)
        
        if 'text' in results:
            self._render_text(self.scrollable_frame, results['text'])
        
        if 'table' in results:
            self._render_table(self.scrollable_frame, results['table'])
        
        plot_list = []
        if 'plots' in results:
            plot_list = results['plots']
        elif 'plot' in results:
            plot_list = [results['plot']]
        
        for i, plot in enumerate(plot_list):
            self._render_plot(self.scrollable_frame, plot, i, results)
            
        canvas_widget.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.canvas = canvas_widget

    def _render_text(self, parent, text_dict):
        card = tk.Frame(parent, bg=COLORS['card'], padx=20, pady=20, 
                       highlightbackground=COLORS['border'], highlightthickness=1)
        card.pack(fill='x', padx=30, pady=15)
        
        tk.Label(card, text="RESULTS SUMMARY", font=('Segoe UI', 9, 'bold'), 
                bg='white', fg=COLORS['primary']).pack(anchor='w', pady=(0, 10))
        
        for key, value in text_dict.items():
            row = tk.Frame(card, bg='white')
            row.pack(fill='x', pady=2)
            tk.Label(row, text=f"{key}:", font=('Segoe UI', 10), bg='white', 
                    fg=COLORS['text_secondary']).pack(side='left')
            tk.Label(row, text=str(value), font=('Segoe UI', 10, 'bold'), 
                    bg='white', fg=COLORS['text']).pack(side='left', padx=10)

    def _render_table(self, parent, table_meta):
        card = tk.Frame(parent, bg=COLORS['card'], padx=20, pady=20, 
                       highlightbackground=COLORS['border'], highlightthickness=1)
        card.pack(fill='x', padx=30, pady=10)
        
        tk.Label(card, text="ITERATION DATA", font=('Segoe UI', 9, 'bold'), 
                bg='white', fg=COLORS['primary']).pack(anchor='w', pady=(0, 10))
        
        tree = ttk.Treeview(card, columns=table_meta['headers'], show='headings', 
                           height=min(8, len(table_meta['rows'])))
        
        for col in table_meta['headers']:
            tree.heading(col, text=col.upper())
            tree.column(col, width=100, anchor='center')
        
        for row in table_meta['rows']:
            tree.insert('', 'end', values=[row[c] for c in table_meta['headers']])
        
        tree.pack(fill='x')

    def _render_plot(self, parent, plot_meta, index, results):
        card = tk.Frame(parent, bg=COLORS['card'], padx=20, pady=20, 
                       highlightbackground=COLORS['border'], highlightthickness=1)
        card.pack(fill='x', padx=30, pady=15)
        
        header = tk.Frame(card, bg='white')
        header.pack(fill='x', pady=(0, 10))
        
        title = plot_meta.get('title', 'VISUALIZATION').upper()
        tk.Label(header, text=title, font=('Segoe UI', 9, 'bold'), 
                bg='white', fg=COLORS['primary']).pack(side='left')

        if results.get('animation_available') and 'animation_frames' in results:
            btn_frame = tk.Frame(header, bg='white')
            btn_frame.pack(side='right')
            
            ModernButton(btn_frame, "▶ PLAY", 
                        lambda idx=index: self._start_animation(idx), 
                        bg_color=COLORS['success'], 
                        hover_color='#059669',
                        width=70).pack(side='left', padx=2)
            
            ModernButton(btn_frame, "⏸ STOP", 
                        lambda idx=index: self._stop_animation(idx), 
                        bg_color=COLORS['danger'], 
                        hover_color='#dc2626',
                        width=70).pack(side='left', padx=2)

        fig = Figure(figsize=(9, 4.5), dpi=95, facecolor='white')
        ax = fig.add_subplot(111)
        for series in plot_meta.get('series', []):
            if series['type'] == 'line':
                ax.plot(series['x'], series['y'], 
                       label=series.get('label'),
                       color=series.get('color', COLORS['primary']),
                       linewidth=2)
            elif series['type'] == 'scatter':
                ax.scatter(series['x'], series['y'],
                          label=series.get('label'),
                          color=series.get('color', COLORS['danger']),
                          s=100, zorder=5, edgecolors='white', linewidths=1.5)
        
        ax.set_xlabel(plot_meta.get('xlabel', 'x'), fontsize=10, fontweight='bold')
        ax.set_ylabel(plot_meta.get('ylabel', 'y'), fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        
        if plot_meta.get('legend', False):
            ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=9)
        
        fig.tight_layout(pad=2.0)
        
        canvas = FigureCanvasTkAgg(fig, master=card)
        canvas.draw()
        
        toolbar_frame = tk.Frame(card, bg='white')
        toolbar_frame.pack(fill='x')
        toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
        toolbar.update()
        
        canvas.get_tk_widget().pack(fill='x', pady=5)
        
        output = {
            'type': 'plot',
            'canvas': canvas,
            'ax': ax,
            'fig': fig,
            'meta': plot_meta,
            'animation': None,
            'results': results
        }
        self.outputs.append(output)
        
        if results.get('animation_available') and 'animation_frames' in results:
            self.parent.after(100, lambda idx=index: self._start_animation(idx))

    def _stop_animation(self, plot_index):
        if plot_index >= len(self.outputs):
            return
        
        output = self.outputs[plot_index]
        if output['animation'] is not None:
            output['animation'].event_source.stop()
            output['animation'] = None

    def _start_animation(self, plot_index):
        if plot_index >= len(self.outputs):
            return
        
        output = self.outputs[plot_index]
        results = output['results']
        
        if output['animation'] is not None:
            output['animation'].event_source.stop()
            output['animation'] = None
        
        if 'animation_frames' not in results:
            messagebox.showinfo("Animation", "No animation data available")
            return
        
        frames = results['animation_frames']
        if not frames:
            return
            
        ax = output['ax']
        canvas = output['canvas']
        plot_meta = output['meta']
        
        anim_config = results.get('animation_config', {})
        interval = anim_config.get('interval', 800)
        repeat = anim_config.get('repeat', True)
        
        if 'animation_update' in results and callable(results['animation_update']):
            update_func = results['animation_update']
            
            def update(frame_num):
                update_func(ax, frames[frame_num], plot_meta, frame_num, len(frames))
                canvas.draw()
        else:
            base_series = plot_meta.get('series', [])
            
            def update(frame_num):
                ax.clear()
                
                for series in base_series:
                    if series['type'] == 'line':
                        ax.plot(series['x'], series['y'], 
                               label=series.get('label'),
                               color=series.get('color', COLORS['primary']),
                               linewidth=2, alpha=0.5)
                    elif series['type'] == 'scatter':
                        ax.scatter(series['x'], series['y'],
                                  label=series.get('label'),
                                  color=series.get('color', COLORS['danger']),
                                  s=100, zorder=5, edgecolors='white', 
                                  linewidths=1.5, alpha=0.5)
                
                frame = frames[frame_num]
                
                if 'lines' in frame:
                    for line in frame['lines']:
                        ax.plot(line['x'], line['y'],
                               color=line.get('color', 'orange'),
                               linewidth=line.get('linewidth', 2),
                               linestyle=line.get('linestyle', '-'),
                               label=line.get('label'),
                               alpha=line.get('alpha', 1.0))
                
                if 'points' in frame:
                    for point in frame['points']:
                        ax.scatter(point['x'], point['y'],
                                  color=point.get('color', 'orange'),
                                  s=point.get('size', 200),
                                  zorder=point.get('zorder', 10),
                                  edgecolors=point.get('edgecolor', 'white'),
                                  linewidths=point.get('edgewidth', 2),
                                  label=point.get('label'),
                                  alpha=point.get('alpha', 1.0))
                
                if 'annotations' in frame:
                    for annot in frame['annotations']:
                        ax.annotate(annot['text'],
                                   xy=annot.get('xy', (0, 0)),
                                   xytext=annot.get('xytext', (0, 0)),
                                   fontsize=annot.get('fontsize', 10),
                                   bbox=annot.get('bbox'),
                                   arrowprops=annot.get('arrowprops'))
                
                if 'info_text' in frame:
                    ax.text(0.02, 0.98, frame['info_text'], 
                           transform=ax.transAxes, 
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', 
                                   alpha=0.8, edgecolor='#cbd5e1'),
                           fontsize=9, family='monospace')
                
                ax.set_xlabel(plot_meta.get('xlabel', 'x'), fontsize=10, fontweight='bold')
                ax.set_ylabel(plot_meta.get('ylabel', 'y'), fontsize=10, fontweight='bold')
                ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_linewidth(1.5)
                ax.spines['bottom'].set_linewidth(1.5)
                
                if plot_meta.get('legend', False):
                    ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=9)
                
                canvas.draw()
        
        try:
            anim = FuncAnimation(output['fig'], update, frames=len(frames),
                               interval=interval, repeat=repeat, blit=False)
            output['animation'] = anim
            canvas.draw()
        except Exception as e:
            messagebox.showerror("Animation Error", f"Failed to start animation: {e}")


class App(tk.Tk):    
    def __init__(self):
        super().__init__()
        self.title("Numerical Methods Engine")
        self.state('zoomed')
        self.configure(bg=COLORS['bg'])
        self.categories = self._load_config()
        self.current_method = None
        self.input_widgets = {}
        self._setup_ui()
        
    def _load_config(self):
        try:
            if CONFIG_FILE.exists():
                with open(CONFIG_FILE, 'r') as f:
                    return json.load(f).get('categories', [])
        except Exception as e:
            messagebox.showerror("Config Error", f"Failed to load config: {e}")
        return []
    
    def _setup_ui(self):
        sidebar = tk.Frame(self, bg=COLORS['sidebar'], width=340)
        sidebar.pack(side='left', fill='y')
        sidebar.pack_propagate(False)

        brand = tk.Frame(sidebar, bg=COLORS['sidebar'], pady=30)
        brand.pack(fill='x')
        tk.Label(brand, text="NUMERICAL", font=('Segoe UI', 18, 'bold'), 
                bg=COLORS['sidebar'], fg='white').pack()
        tk.Label(brand, text="LABORATORY ENGINE", font=('Segoe UI', 9), 
                bg=COLORS['sidebar'], fg=COLORS['primary']).pack()

        self.menu_frame = tk.Frame(sidebar, bg=COLORS['sidebar'], padx=25)
        self.menu_frame.pack(fill='both', expand=True)

        self._lbl("METHOD CATEGORY")
        self.cat_var = tk.StringVar()
        self.cat_cb = ttk.Combobox(self.menu_frame, textvariable=self.cat_var, state='readonly')
        self.cat_cb['values'] = [c['name'] for c in self.categories]
        self.cat_cb.pack(fill='x', pady=(0, 15))
        self.cat_cb.bind('<<ComboboxSelected>>', self._on_cat_change)
        
        self._lbl("SPECIFIC ALGORITHM")
        self.meth_var = tk.StringVar()
        self.meth_cb = ttk.Combobox(self.menu_frame, textvariable=self.meth_var, state='readonly')
        self.meth_cb.pack(fill='x', pady=(0, 20))
        self.meth_cb.bind('<<ComboboxSelected>>', self._on_meth_change)

        tk.Frame(self.menu_frame, height=1, bg=COLORS['sidebar_light']).pack(fill='x', pady=10)
        
        self._lbl("PARAMETERS")
        self.inputs_container = tk.Frame(self.menu_frame, bg=COLORS['sidebar'])
        self.inputs_container.pack(fill='both', expand=True)

        ModernButton(sidebar, "RUN COMPUTATION", self._on_compute, 
                    bg_color=COLORS['success'], 
                    hover_color='#059669').pack(fill='x', padx=25, pady=15)

        info_card = tk.Frame(sidebar, bg=COLORS['sidebar_light'], padx=20, pady=20)
        info_card.pack(side='bottom', fill='x')
        attr = (
            "ECE 313 - Numerical Methods | Section ECE-3A\n"
            "Electronics Engineering | USTP CDO\n\n"
            "Submitted to:\n"
            "Engr. Marberth Custer Jael\n\n"
            "Algorithms by:\n"
            "Class of ECE-3A\n\n"
            "Integrated & Compiled by:\n"
            "Ernest Louis S. Villacorta"
        )
        tk.Label(info_card, text=attr, font=('Segoe UI', 8), justify='left', 
                bg=COLORS['sidebar_light'], fg=COLORS['text_secondary']).pack(anchor='w')

        self.viewport = tk.Frame(self, bg=COLORS['bg'])
        self.viewport.pack(side='right', fill='both', expand=True)
        
        hdr = tk.Frame(self.viewport, bg='white', height=70, 
                      highlightbackground=COLORS['border'], highlightthickness=1)
        hdr.pack(fill='x')
        hdr.pack_propagate(False)
        
        self.title_label = tk.Label(hdr, text="Workspace Dashboard", 
                                    font=('Segoe UI Semibold', 14), 
                                    bg='white', fg=COLORS['text'])
        self.title_label.pack(side='left', padx=30, pady=18)

        self.results_area = tk.Frame(self.viewport, bg=COLORS['bg'])
        self.results_area.pack(fill='both', expand=True)
        self.output_renderer = OutputRenderer(self.results_area)

    def _lbl(self, t):
        tk.Label(self.menu_frame, text=t, font=('Segoe UI', 7, 'bold'), 
                bg=COLORS['sidebar'], fg=COLORS['text_secondary']).pack(anchor='w', pady=(5, 5))

    def _on_cat_change(self, e):
        cat = next((c for c in self.categories if c['name'] == self.cat_var.get()), None)
        self.meth_cb['values'] = [m['name'] for m in cat['methods']] if cat else []
        self.meth_cb.set('')
        self._clear_inputs()

    def _on_meth_change(self, e):
        name = self.meth_var.get()
        cat = next((c for c in self.categories if c['name'] == self.cat_var.get()), None)
        meta = next((m for m in cat['methods'] if m['name'] == name), None) if cat else None
        
        if meta:
            try:
                if self.title_label.winfo_exists():
                    self.title_label.config(text=f"Workspace / {name}")
                
                self.current_method = importlib.import_module(meta['module'])
                importlib.reload(self.current_method)
                self._render_inputs(self.current_method.metadata().get('inputs', []))
            except Exception as ex:
                messagebox.showerror("Load Error", str(ex))

    def _render_inputs(self, meta):
        self._clear_inputs()
        
        for i in meta:
            tk.Label(self.inputs_container, text=i['label'].upper(), 
                    font=('Segoe UI', 7, 'bold'), bg=COLORS['sidebar'], 
                    fg=COLORS['text_secondary']).pack(anchor='w', pady=(8, 2))
            
            var = tk.StringVar(value=str(i.get('default', '')))
            typ = i.get('type', 'string')
            
            if typ in ('expr', 'float', 'int', 'list', 'nested_list', 'string'):
                tk.Entry(self.inputs_container, textvariable=var, 
                        bg=COLORS['sidebar_light'], fg='white', 
                        insertbackground='white', relief='flat', 
                        font=('Segoe UI', 10)).pack(fill='x', ipady=4)
            elif typ == 'choice':
                ttk.Combobox(self.inputs_container, textvariable=var, 
                           values=i.get('choices', []), 
                           state='readonly').pack(fill='x')
            elif typ == 'choice_buttons':
                btn_frame = tk.Frame(self.inputs_container, bg=COLORS['sidebar'])
                btn_frame.pack(fill='x', pady=(0, 5))
                
                def make_cmd(value):
                    return lambda: var.set(value)
                
                for choice in i.get('choices', []):
                    btn = ModernButton(btn_frame, text=choice, 
                                     command=make_cmd(choice),
                                     bg_color=COLORS['primary'],
                                     hover_color=COLORS['primary_hover'])
                    btn.configure(width=80, height=32)
                    btn.pack(side='left', padx=5)
                
                if i.get('default') is not None:
                    var.set(i['default'])
            
            self.input_widgets[i['name']] = {'var': var, 'type': typ}

    def _clear_inputs(self):
        for w in self.inputs_container.winfo_children():
            w.destroy()
        self.input_widgets.clear()

    def _on_compute(self):
        if not self.current_method:
            messagebox.showwarning("No Method", "Please select a method first")
            return
        
        args = {}
        for name, info in self.input_widgets.items():
            val = info['var'].get().strip()
            typ = info['type']
            
            try:
                if val == '':
                    args[name] = None
                elif typ == 'string':
                    args[name] = val
                elif typ == 'expr':
                    args[name] = parse_function(val)
                elif typ == 'float':
                    args[name] = float(val)
                elif typ == 'int':
                    args[name] = int(val)
                elif typ in ('list', 'nested_list'):
                    args[name] = json.loads(val)
                elif typ in ('choice', 'choice_buttons'):
                    args[name] = val
                else:
                    args[name] = eval(val, {'np': np, '__builtins__': {}})
            except Exception as e:
                messagebox.showerror("Input Error", f"Invalid input for {name}: {e}")
                return
        
        try:
            result = self.current_method.compute(**args)
            self.output_renderer.render(result)
        except Exception as e:
            messagebox.showerror("Computation Error", str(e))


if __name__ == '__main__':
    try:
        App().mainloop()
    except KeyboardInterrupt:
        print("Application closed by user.")
    except Exception as e:
        print(f"Application Error: {e}")