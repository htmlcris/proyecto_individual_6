"""Aplicación de escritorio: utiliza el pipeline SVM entrenado, sin volver a ajustar."""
from pathlib import Path
import argparse
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import csv
import math
import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent
BG, PANEL, INK, MUTED, BLUE = '#eef3f9', '#ffffff', '#142b43', '#50677e', '#1761b4'


def simular_envio(modelo, peso, distancia):
    """Misma política de inferencia y tarifa que proyecto_envios.py."""
    if not (math.isfinite(peso) and math.isfinite(distancia) and 0.2 <= peso <= 30 and 5 <= distancia <= 1000):
        raise ValueError('Introduce un peso de 0,2 a 30 kg y una distancia de 5 a 1.000 km.')
    paquete = pd.DataFrame({'peso_kg': [peso], 'distancia_km': [distancia]})
    express = int(modelo.predict(paquete)[0]) == 1
    tarifa = (2 + 0.65*peso + 0.025*distancia) * (1.5 if express else 1)
    return ('Express (E)' if express else 'Normal (N)', round(tarifa, 2),
            'Priorizar despacho' if express else 'Programar despacho normal')


class Aplicacion:
    def __init__(self, root, modelo):
        self.root, self.modelo, self.historial = root, modelo, []
        root.title('Ruta | Clasificador de envíos SVM')
        root.geometry('980x740'); root.minsize(760, 700); root.configure(bg=BG)
        root.columnconfigure(0, weight=1); root.rowconfigure(1, weight=1)
        style = ttk.Style(root); style.theme_use('clam')
        style.configure('TButton', font=('Arial', 10, 'bold'), padding=(12, 9))
        style.configure('Primary.TButton', background=BLUE, foreground='white', borderwidth=0)
        style.map('Primary.TButton', background=[('active', '#104e96')])
        style.configure('TEntry', padding=8, fieldbackground='#f7f9fc')
        style.configure('Treeview', rowheight=30, font=('Arial', 10), background=PANEL, fieldbackground=PANEL, foreground=INK)
        style.configure('Treeview.Heading', font=('Arial', 10, 'bold'), background='#e9eff6', foreground=INK, padding=7)
        header = tk.Frame(root, bg='#142b43', padx=26, pady=17); header.grid(row=0, column=0, sticky='ew')
        tk.Label(header, text='RUTA  /  LOGÍSTICA INTELIGENTE', bg='#142b43', fg='#a9c9ef', font=('Arial', 10, 'bold')).pack(anchor='w')
        tk.Label(header, text='Clasificador de envíos', bg='#142b43', fg='white', font=('Arial', 25, 'bold')).pack(anchor='w', pady=(4, 0))
        tk.Label(header, text='SVM  ·  Prioridad y cotización simulada', bg='#142b43', fg='#dce8f6', font=('Arial', 11)).pack(anchor='w', pady=(4,0))
        body = tk.Frame(root, bg=BG, padx=22, pady=16); body.grid(row=1,column=0,sticky='nsew')
        body.columnconfigure(0, weight=1, uniform='cards'); body.columnconfigure(1, weight=1, uniform='cards'); body.rowconfigure(1, weight=1)
        form = tk.Frame(body,bg=PANEL,padx=20,pady=15); form.grid(row=0,column=0,sticky='nsew',padx=(0,8)); form.columnconfigure(0,weight=1)
        self.label(form,'01  Datos del paquete',16,True).grid(row=0,column=0,sticky='w',pady=(0,10))
        self.peso, self.distancia = tk.StringVar(), tk.StringVar()
        self.label(form,'Peso (kg)',11,True).grid(row=1,column=0,sticky='w')
        self.entrada = ttk.Entry(form,textvariable=self.peso,font=('Arial',12)); self.entrada.grid(row=2,column=0,sticky='ew',pady=(4,2))
        self.label(form,'Rango permitido: 0,2 – 30 kg',9,False,MUTED).grid(row=3,column=0,sticky='w',pady=(0,9))
        self.label(form,'Distancia (km)',11,True).grid(row=4,column=0,sticky='w')
        ttk.Entry(form,textvariable=self.distancia,font=('Arial',12)).grid(row=5,column=0,sticky='ew',pady=(4,2))
        self.label(form,'Rango permitido: 5 – 1.000 km',9,False,MUTED).grid(row=6,column=0,sticky='w',pady=(0,10))
        actions=tk.Frame(form,bg=PANEL); actions.grid(row=7,column=0,sticky='ew'); actions.columnconfigure(0,weight=1)
        ttk.Button(actions,text='Clasificar envío',style='Primary.TButton',command=self.predecir).grid(row=0,column=0,sticky='ew',padx=(0,8))
        ttk.Button(actions,text='Limpiar',command=self.limpiar).grid(row=0,column=1)
        self.error=self.label(form,'',9,False,'#a12736'); self.error.grid(row=8,column=0,sticky='w',pady=(7,0)); self.error.configure(wraplength=300,justify='left')
        result=tk.Frame(body,bg=PANEL,padx=20,pady=15); result.grid(row=0,column=1,sticky='nsew',padx=(8,0)); result.columnconfigure(0,weight=1)
        self.label(result,'02  Resultado del modelo',16,True).grid(row=0,column=0,sticky='w',pady=(0,14))
        self.tipo=tk.Label(result,text='Sin clasificar',bg='#e9eff6',fg=MUTED,font=('Arial',20,'bold'),padx=14,pady=11,anchor='w'); self.tipo.grid(row=1,column=0,sticky='ew')
        self.label(result,'Tarifa estimada (USD)',10,False,MUTED).grid(row=2,column=0,sticky='w',pady=(16,0))
        self.tarifa=self.label(result,'$ —',28,True); self.tarifa.grid(row=3,column=0,sticky='w')
        self.accion=self.label(result,'Ingresa los datos para obtener una predicción.',11,False,MUTED); self.accion.grid(row=4,column=0,sticky='w',pady=(8,8)); self.accion.configure(wraplength=290,justify='left')
        kernel=modelo.named_steps['svm'].kernel
        self.label(result,f'Modelo SVC  ·  kernel {kernel}',9,False,MUTED).grid(row=5,column=0,sticky='w')
        history=tk.Frame(body,bg=PANEL,padx=20,pady=12); history.grid(row=1,column=0,columnspan=2,sticky='nsew',pady=(14,0)); history.rowconfigure(1,weight=1); history.columnconfigure(0,weight=1)
        bar=tk.Frame(history,bg=PANEL); bar.grid(row=0,column=0,sticky='ew',pady=(0,8)); bar.columnconfigure(0,weight=1)
        self.label(bar,'03  Historial de consultas',14,True).grid(row=0,column=0,sticky='w')
        self.contador=self.label(bar,'0 envíos',10,False,MUTED); self.contador.grid(row=0,column=1,padx=10)
        ttk.Button(bar,text='Exportar CSV',command=self.exportar).grid(row=0,column=2)
        table=tk.Frame(history,bg=PANEL); table.grid(row=1,column=0,sticky='nsew'); table.rowconfigure(0,weight=1); table.columnconfigure(0,weight=1)
        self.tree=ttk.Treeview(table,columns=('peso','dist','tipo','tarifa'),show='headings',height=3)
        for c,t,w in [('peso','Peso (kg)',110),('dist','Distancia (km)',140),('tipo','Prioridad',180),('tarifa','Tarifa (USD)',130)]:
            self.tree.heading(c,text=t); self.tree.column(c,width=w,anchor='center',minwidth=80)
        self.tree.grid(row=0,column=0,sticky='nsew'); scroll=ttk.Scrollbar(table,orient='vertical',command=self.tree.yview); scroll.grid(row=0,column=1,sticky='ns'); self.tree.configure(yscrollcommand=scroll.set)
        self.tree.tag_configure('odd',background='#f4f7fb')
        footer=tk.Label(root,text='Proyecto 6  •  PUCE Ibarra  |  Datos y tarifas simulados; no constituye una cotización real.',bg=BG,fg=MUTED,font=('Arial',9),pady=5); footer.grid(row=2,column=0,sticky='ew')
        root.bind('<Return>',lambda e:self.predecir()); self.entrada.focus_set()

    @staticmethod
    def label(parent,text,size=11,bold=False,color=INK):
        return tk.Label(parent,text=text,bg=PANEL,fg=color,font=('Arial',size,'bold' if bold else 'normal'),anchor='w')

    def predecir(self):
        try:
            p=float(self.peso.get().strip().replace(',','.')); d=float(self.distancia.get().strip().replace(',','.'))
            tipo,tarifa,accion=simular_envio(self.modelo,p,d)
        except ValueError as exc:
            self.error.configure(text=str(exc) if 'Introduce' in str(exc) else 'Ingresa valores numéricos válidos.'); self.restablecer_resultado(); return
        self.error.configure(text=''); express=tipo.startswith('Express')
        self.tipo.configure(text=tipo,bg='#fff0d7' if express else '#e2f2ed',fg='#91520b' if express else '#16664e')
        self.tarifa.configure(text=f'$ {tarifa:,.2f}'); self.accion.configure(text=accion)
        self.historial.append((p,d,tipo,tarifa)); self.tree.insert('',0,values=(f'{p:g}',f'{d:g}',tipo,f'{tarifa:.2f}'),tags=('odd',) if len(self.historial)%2 else ())
        self.contador.configure(text=f'{len(self.historial)} envíos')

    def restablecer_resultado(self):
        self.tipo.configure(text='Sin clasificar',bg='#e9eff6',fg=MUTED); self.tarifa.configure(text='$ —'); self.accion.configure(text='Ingresa los datos para obtener una predicción.')

    def limpiar(self):
        self.peso.set(''); self.distancia.set(''); self.error.configure(text=''); self.restablecer_resultado(); self.entrada.focus_set()

    def exportar(self):
        if not self.historial:
            messagebox.showinfo('Historial','Todavía no hay consultas para exportar.'); return
        ruta=filedialog.asksaveasfilename(defaultextension='.csv',filetypes=[('CSV','*.csv')],initialfile='historial_envios.csv')
        if ruta:
            try:
                with open(ruta,'w',newline='',encoding='utf-8-sig') as f:
                    w=csv.writer(f); w.writerow(['peso_kg','distancia_km','prioridad','tarifa_simulada_usd']); w.writerows(self.historial)
            except OSError as e: messagebox.showerror('Error al exportar',str(e)); return
            messagebox.showinfo('Historial','Archivo guardado correctamente.')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--modelo',type=Path,default=BASE/'resultados'/'svm_envios.joblib'); args=parser.parse_args()
    root=tk.Tk()
    try: modelo=joblib.load(args.modelo)
    except Exception as e:
        root.withdraw(); messagebox.showerror('No se pudo cargar el modelo',f'{e}\nEjecuta proyecto_envios.py o copia el modelo entrenado desde Colab.'); root.destroy(); return
    Aplicacion(root,modelo); root.mainloop()

if __name__=='__main__': main()
