"""Preparación compartida y algoritmos de electrofacies."""
from pathlib import Path
import numpy as np
import pandas as pd
import lasio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.preprocessing import (PowerTransformer, QuantileTransformer, StandardScaler,
                                   RobustScaler, MinMaxScaler)
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

CURVAS = ["GR", "NPHI", "RHOB", "RD"]
UNIDADES = {"GR":"API", "NPHI":"v/v", "RHOB":"g/cm³", "RD":"Ω·m",
            "VSHALE":"v/v", "PHIE":"v/v", "SW":"v/v", "PERM":"mD"}


def leer_registros(raiz=Path(".")):
    raiz = Path(raiz)
    archivos = sorted((raiz/"entradas"/"las").glob("*.las"))
    if not archivos:
        raise FileNotFoundError("No se encontraron registros LAS.")
    bloques = []
    for archivo in archivos:
        las = lasio.read(str(archivo))
        if las.curves[0].unit.upper().strip() not in {"FT","F","FEET","FOOT"}:
            raise ValueError(f"{archivo.name}: se requiere profundidad en pies.")
        d = las.df().reset_index()
        d = d.rename(columns={d.columns[0]:"DEPTH"})
        d["WELL"] = str(las.well.WELL.value).strip().upper()
        bloques.append(d)
    datos = pd.concat(bloques, ignore_index=True).sort_values(["WELL","DEPTH"]).reset_index(drop=True)
    if datos.duplicated(["WELL","DEPTH"]).any():
        raise ValueError("Hay profundidades duplicadas por pozo.")
    pasos = datos.groupby("WELL").DEPTH.diff().dropna()
    if not np.isclose(pasos, .5, atol=1e-5).all():
        raise ValueError("Prepare los LAS a un paso uniforme de 0,5 ft.")
    topes = pd.read_excel(raiz/"entradas"/"topes_pozos.xlsx")
    datos["FORMATION"] = pd.Series(pd.NA, index=datos.index, dtype="string")
    for _, t in topes.iterrows():
        if t.BASE_FT <= t.TOP_FT:
            raise ValueError("Intervalo de formación inválido.")
        m = (datos.WELL == str(t.WELL).strip().upper()) & (datos.DEPTH >= t.TOP_FT) & (datos.DEPTH < t.BASE_FT)
        if datos.loc[m, "FORMATION"].notna().any():
            raise ValueError("Hay intervalos de formación solapados.")
        datos.loc[m, "FORMATION"] = t.FORMATION
    return datos


def interpolar_cortos(datos, curvas, limite_ft=5.0):
    """Solo huecos internos completos, por curva y pozo. No extrapola."""
    salida = datos.copy()
    for _, ids in salida.groupby("WELL", sort=False).groups.items():
        bloque = salida.loc[ids].copy()
        z = bloque.DEPTH.to_numpy()
        for col in curvas:
            y = bloque[col].to_numpy(dtype=float, copy=True)
            missing = np.isnan(y)
            cambios = np.diff(np.r_[False, missing, False].astype(int))
            for a, b in zip(np.where(cambios == 1)[0], np.where(cambios == -1)[0]):
                if a == 0 or b == len(y):
                    continue
                # Espesor del tramo ausente a paso de 0,5 ft.
                if (b-a)*.5 <= limite_ft:
                    y[a:b] = np.interp(z[a:b], [z[a-1], z[b]], [y[a-1], y[b]])
            salida.loc[ids, col] = y
    return salida


def preparar(datos, curvas, transformador="yeo_johnson", escalador="standard", log_rd=True):
    """Ajusta solo la combinación seleccionada y conserva las curvas originales."""
    faltan = set(curvas)-set(datos.columns)
    if faltan:
        raise ValueError(f"Faltan curvas: {sorted(faltan)}")
    d = datos[curvas].replace([np.inf,-np.inf], np.nan).copy()
    if log_rd and "RD" in curvas:
        d.loc[d.RD <= 0, "RD"] = np.nan
        d["RD"] = np.log10(d.RD)
    d = d.dropna()
    if len(d) < 10:
        raise ValueError("No hay suficientes muestras completas.")
    x = d.to_numpy()
    if transformador == "yeo_johnson":
        x = PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(x)
    elif transformador == "quantile":
        x = QuantileTransformer(n_quantiles=min(1000,len(x)), output_distribution="normal",
                                random_state=123).fit_transform(x)
    elif transformador == "log10":
        if (x <= 0).any():
            raise ValueError("Log10 requiere valores positivos.")
        x = np.log10(x)
    elif transformador != "none":
        raise ValueError("Transformador desconocido.")
    escaladores = {"standard":StandardScaler, "robust":RobustScaler, "minmax":MinMaxScaler}
    if escalador in escaladores:
        x = escaladores[escalador]().fit_transform(x)
    elif escalador != "none":
        raise ValueError("Escalador desconocido.")
    return pd.DataFrame(x, index=d.index, columns=curvas)


def evaluar(x, etiquetas, ruido=False):
    etiquetas = np.asarray(etiquetas)
    mask = etiquetas != -1 if ruido else np.ones(len(etiquetas), dtype=bool)
    x, lab = np.asarray(x)[mask], etiquetas[mask]
    salida = {"Silhouette":np.nan, "Davies-Bouldin":np.nan, "Calinski-Harabasz":np.nan}
    if len(lab) < 3 or not 1 < len(np.unique(lab)) < len(lab):
        return salida
    try:
        salida["Silhouette"] = silhouette_score(x, lab, sample_size=min(2000,len(lab)), random_state=123)
    except ValueError:
        pass
    salida["Davies-Bouldin"] = davies_bouldin_score(x, lab)
    salida["Calinski-Harabasz"] = calinski_harabasz_score(x, lab)
    return salida


def codo(x, ks=range(1, 9)):
    return [KMeans(n_clusters=k, n_init=20, random_state=123).fit(x).inertia_ for k in ks]


def kmeans(x, k=5, semilla=123):
    return KMeans(n_clusters=k, n_init=20, init="k-means++", random_state=semilla).fit_predict(x)


def dbscan(x, eps=.45, min_samples=100):
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x)


def bic(x, ks=range(2, 9)):
    return [GaussianMixture(n_components=k, covariance_type="full", random_state=123).fit(x).bic(x) for k in ks]


def gmm(x, k=5, semilla=123):
    return GaussianMixture(n_components=k, covariance_type="full", init_params="k-means++",
                           random_state=semilla).fit_predict(x)


def som(x, size=12, iteraciones=15000, k=5, semilla=123):
    """SOM rectangular con vecindad gaussiana y K-Means sobre sus pesos."""
    x = np.asarray(x)
    rng = np.random.default_rng(semilla)
    grid = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), axis=-1).reshape(-1,2)
    pca = PCA(n_components=2).fit(x)
    w = pca.mean_ + ((2*grid/(size-1)-1)*np.sqrt(pca.explained_variance_)) @ pca.components_
    for t in range(iteraciones):
        sample = x[rng.integers(len(x))]
        winner = np.argmin(((w-sample)**2).sum(axis=1))
        rate = .5*np.exp(-3*t/iteraciones)
        sigma = max(.6, size/4*np.exp(-3*t/iteraciones))
        h = np.exp(-((grid-grid[winner])**2).sum(axis=1)/(2*sigma**2))
        w += rate*h[:,None]*(sample-w)
    winners, errors, topo = [], [], []
    for start in range(0,len(x),256):
        chunk = x[start:start+256]
        d = np.maximum((chunk**2).sum(1)[:,None]+(w**2).sum(1)[None,:]-2*chunk@w.T, 0)
        nearest = np.argsort(d,axis=1)[:,:2]
        winners.extend(nearest[:,0])
        errors.extend(np.sqrt(d[np.arange(len(chunk)), nearest[:,0]]))
        topo.extend((np.max(abs(grid[nearest[:,0]]-grid[nearest[:,1]]),axis=1)>1).astype(float))
    neuron_groups = kmeans(w, k, semilla)
    u = np.zeros((size,size))
    weights = w.reshape(size,size,-1)
    for i in range(size):
        for j in range(size):
            vecinos = [weights[a,b] for a,b in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]
                       if 0 <= a < size and 0 <= b < size]
            u[i,j] = np.linalg.norm(np.array(vecinos)-weights[i,j],axis=1).mean()
    return neuron_groups[np.array(winners)], u, float(np.mean(errors)), float(np.mean(topo))


PALETAS = {
    "K-Means":["#197A60","#3D78B5","#D28A35","#79569B","#C45765","#64834D","#2D9D9D","#A16B45"],
    "DBSCAN":["#A74360","#5A79AE","#C58D42","#587C69","#8368A5","#388F98","#AA6440","#74853D"],
    "GMM":["#326B9D","#C16B3B","#58874C","#9257A0","#BC506E","#258E8C","#A08A39","#684E91"],
    "SOM":["#7B60A9","#238C85","#C36E4A","#4E79A7","#8D913C","#B74F71","#64834D","#A16B45"]
}


def colores(modelo, etiquetas):
    pal = PALETAS[modelo]
    return {int(k):("#A4A8AB" if k == -1 else pal[int(k)%len(pal)]) for k in np.unique(etiquetas)}


def perfil(datos, etiquetas, modelo, pozo=None):
    d = datos.copy()
    d["GRUPO"] = etiquetas
    pozo = pozo or d.WELL.iloc[0]
    d = d[d.WELL == pozo].sort_values("DEPTH")
    pal = colores(modelo, etiquetas)
    fig, ax = plt.subplots(1,6,figsize=(13,7),sharey=True,gridspec_kw={"width_ratios":[1,1,1,1,1,1]})
    for i,(col,color) in enumerate(zip(["GR","NPHI","RHOB","RD"],["#31834e","#246caf","#c65348","#ad7834"])):
        ax[i].plot(d[col],d.DEPTH,color=color,lw=.8)
        ax[i].set_xlabel(f"{col} ({UNIDADES[col]})")
        ax[i].grid(alpha=.2)
    ax[3].set_xscale("log")
    for _, tramo in d.groupby("FORMATION",dropna=True):
        ax[4].axhspan(tramo.DEPTH.min(),tramo.DEPTH.max(),alpha=.15,color="#448675")
        ax[4].text(.5,tramo.DEPTH.mean(),str(tramo.FORMATION.iloc[0]),ha="center",fontsize=8)
    ax[4].set(xticks=[],xlabel="Formación",xlim=(0,1))
    grupos = sorted(pal)
    indices = {k:i for i,k in enumerate(grupos)}
    valores = d.GRUPO.map(indices).to_numpy()[:,None]
    bordes = np.r_[d.DEPTH.to_numpy()-.25, d.DEPTH.iloc[-1]+.25]
    ax[5].pcolormesh([0,1], bordes, valores, cmap=ListedColormap([pal[k] for k in grupos]),
                     vmin=-.5, vmax=len(grupos)-.5, shading="flat")
    ax[5].set(xticks=[],xlabel="Clúster",xlim=(0,1))
    ax[5].legend(handles=[Patch(color=pal[k],label=str(k)) for k in grupos],
                 title="Grupo",fontsize=8,loc="upper right")
    ax[0].set_ylabel("Profundidad (ft)"); ax[0].invert_yaxis()
    fig.suptitle(f"{modelo} · {pozo}"); fig.tight_layout(); plt.show()


CRUCES = [("NPHI","RHOB"),("RHOB","GR"),("GR","RD")]


def cruces(datos, etiquetas, modelo, pares=CRUCES):
    pal = colores(modelo, etiquetas)
    fig, axes = plt.subplots(1,len(pares),figsize=(5*len(pares),4), squeeze=False)
    for ax,(a,b) in zip(axes[0],pares):
        for k in np.unique(etiquetas):
            m = etiquetas == k
            ax.scatter(datos.loc[m,a],datos.loc[m,b],s=7,alpha=.55,color=pal[k],label=str(k))
        if b == "RD": ax.set_yscale("log")
        ax.set(xlabel=f"{a} ({UNIDADES.get(a,'')})",ylabel=f"{b} ({UNIDADES.get(b,'')})",title=f"{a} vs {b}")
        ax.grid(alpha=.2)
    axes[-1,-1].legend(title="Grupo",fontsize=8)
    fig.suptitle(modelo); fig.tight_layout(); plt.show()


def cajas(datos, etiquetas, modelo, propiedades):
    pal = colores(modelo, etiquetas)
    grupos = sorted(pal)
    fig, axes = plt.subplots(1,len(propiedades),figsize=(4*len(propiedades),4),squeeze=False)
    for ax, col in zip(axes[0],propiedades):
        arrays = [datos.loc[etiquetas == k,col].dropna().to_numpy() for k in grupos]
        cajas = ax.boxplot(arrays, patch_artist=True, showfliers=False, tick_labels=[str(k) for k in grupos])
        for caja,k in zip(cajas["boxes"],grupos): caja.set_facecolor(pal[k])
        ax.set(title=col,xlabel="Clúster",ylabel=UNIDADES.get(col,col)); ax.grid(axis="y",alpha=.2)
    fig.suptitle(f"{modelo} · propiedades por grupo"); fig.tight_layout(); plt.show()
