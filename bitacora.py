"""Bitácora de corridas y observaciones por filtro."""
from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
import numpy as np

ENCABEZADOS = ["ID corrida", "Modelo", "Pozos", "Curvas", "Transformador", "Escalador",
    "Log10 RD", "Parámetros", "Selección de grupos", "Grupos", "Ruido (%)",
    "Filtro visual", "Cruce NPHI-RHOB", "Cruce RHOB-GR", "Cruce GR-RD",
    "Filtro petrofísico", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz",
    "Interpretación estadística", "Selección final"]


def registrar(modelo, datos, curvas, transformador, escalador, log_rd, parametros,
              seleccion, etiquetas, metricas, ruta="bitacora_modelos.xlsx"):
    ruta = Path(ruta)
    if ruta.exists():
        wb = load_workbook(ruta)
        ws = wb["Corridas"]
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "Corridas"
        ws.append(ENCABEZADOS)
        ws.freeze_panes = "D2"
        ws.sheet_view.showGridLines = False
        for i,c in enumerate(ws[1],1):
            c.fill = PatternFill("solid", fgColor="245848")
            c.font = Font(name="Calibri", bold=True, color="FFFFFF")
            c.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[get_column_letter(i)].width = 23 if i not in (8,12,13,14,15,16,20) else 36
        ws.row_dimensions[1].height = 32
    etiquetas = np.asarray(etiquetas)
    ruido = float((etiquetas == -1).mean()*100) if modelo == "DBSCAN" else None
    grupos = len(set(etiquetas) - {-1}) if modelo == "DBSCAN" else len(set(etiquetas))
    ws.append([ws.max_row, modelo, ", ".join(sorted(datos.WELL.unique())), ", ".join(curvas),
        transformador, escalador, log_rd, str(parametros), seleccion, grupos, ruido,
        None, None, None, None, None,
        *[float(metricas[k]) if np.isfinite(metricas[k]) else None
          for k in ["Silhouette","Davies-Bouldin","Calinski-Harabasz"]], None, None])
    for cell in ws[ws.max_row]:
        cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.auto_filter.ref = ws.dimensions
    wb.save(ruta)
