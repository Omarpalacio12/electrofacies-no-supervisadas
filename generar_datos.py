from pathlib import Path
import numpy as np
import pandas as pd

def generar(raiz=Path(__file__).resolve().parent, semilla=2026):
    rng = np.random.default_rng(semilla)
    carpeta = raiz/'entradas'/'las'
    carpeta.mkdir(parents=True, exist_ok=True)
    topes = []
    # Respuestas medias de facies arenosas, mixtas, arcillosas y compactas.
    centros = np.array([[31,.10,2.19,1.65], [55,.18,2.30,1.20],
                        [102,.34,2.48,.55], [76,.12,2.58,1.05],
                        [42,.24,2.25,1.35], [85,.25,2.39,.85]])
    for w in range(12):
        nombre = f'SINT-{w+1:02d}'
        n = 1200 + 50*(w%4)
        z = 2800 + 190*w + np.arange(n)*.5
        facies = []
        while len(facies) < n:
            anterior = facies[-1] if facies else -1
            k = int(rng.choice([i for i in range(6) if i != anterior]))
            facies.extend([k]*int(rng.integers(18, 135)))
        for pos in range(35, n-15, 67):
            espesor = int(rng.integers(2, 9))
            facies[pos:pos+espesor] = [int(rng.integers(0, 6))] * espesor
        tendencia = pd.DataFrame(centros[facies[:n]]).rolling(7, center=True, min_periods=1).mean().to_numpy(copy=True)
        e = rng.normal(size=(n,4))
        for j in range(1,n): e[j] = .72*e[j-1]+np.sqrt(1-.72**2)*e[j]
        tendencia[:,0] += 2*w + 6*e[:,0]
        tendencia[:,1] += .0015*w + .018*(.5*e[:,0]+.8*e[:,1])
        tendencia[:,2] += .005*w + .04*(.5*e[:,0]+.8*e[:,2])
        tendencia[:,3] += .08*e[:,0]+.16*e[:,3]
        # Tendencias de profundidad, variación local y lentes resistivas.
        fase = np.linspace(0, 3*np.pi, n)
        tendencia[:,0] += 4*np.sin(fase + w/3)
        tendencia[:,2] += .025*np.sin(fase/2 + w/4)
        for pos in rng.integers(50, n-55, 2):
            largo = int(rng.integers(12, 45))
            forma = np.sin(np.linspace(0, np.pi, largo))**2
            tendencia[pos:pos+largo,3] += .45*forma
            tendencia[pos:pos+largo,1] -= .025*forma
            tendencia[pos:pos+largo,2] -= .035*forma
        lavado = np.zeros(n)
        for pos in rng.integers(30, n-50, 4):
            largo = int(rng.integers(10, 32))
            lavado[pos:pos+largo] += np.sin(np.linspace(0, np.pi, largo)) * rng.uniform(1.4, 3.1)
        # El ensanchamiento altera sobre todo densidad y neutrón.
        tendencia[:,1] += .035*lavado
        tendencia[:,2] -= .045*lavado
        gr, nphi, rhob, logrd = tendencia.T
        rd = 10**logrd
        vsh = np.clip((gr-30)/80,0,1)
        phit = np.sqrt((((2.65-rhob)/1.65)**2+nphi**2)/2)
        phie = np.clip(phit-.25*vsh,0,.5)
        sw = np.clip(np.sqrt(.08/(np.maximum(phie,.01)**2*rd)),0,1)
        perm = np.maximum(.003, 1000*phie**3/np.maximum(sw,.05)**2)
        bit = np.full(n,8.5)
        cal = bit + np.maximum(0,rng.normal(.3,.22,n))
        cal += lavado
        d = pd.DataFrame(dict(DEPT=z,GR=gr,NPHI=nphi,RHOB=rhob,RD=rd,BITSIZE=bit,CALIPER=cal,
                              VSHALE=vsh,PHIE=phie,SW=sw,PERM=perm))
        # Los huecos son internos y cortos para demostrar la interpolación.
        # Cada curva se controla por separado y conserva muestras de apoyo a ambos lados.
        for col in ['GR','NPHI','RHOB','RD']:
            ocupados = np.zeros(n, dtype=bool)
            for longitud in (2,4,6):
                candidatos = [i for i in range(15,n-longitud-15)
                               if not ocupados[i-2:i+longitud+2].any()]
                pos = int(rng.choice(candidatos))
                d.loc[pos:pos+longitud-1,col] = -999.25
                ocupados[pos-2:pos+longitud+2] = True
            if col in ('NPHI','RHOB'):
                candidatos = rng.permutation(np.arange(15,n-15))
                extremos = []
                for i in candidatos:
                    if not ocupados[i-2:i+3].any():
                        extremos.append(int(i))
                        ocupados[i-2:i+3] = True
                        if len(extremos) == 12: break
                d.loc[extremos,col] = (rng.uniform(.68,.85,len(extremos)) if col == 'NPHI'
                                       else rng.uniform(1.2,1.6,len(extremos)))
        unidades = ['FT','API','V/V','G/CC','OHM.M','IN','IN','V/V','V/V','V/V','MD']
        cab = ['~Version','VERS. 2.0','WRAP. NO','~Well',f'WELL. {nombre}','NULL. -999.25','~Curve']
        cab += [f'{c}.{u} : {c}' for c,u in zip(d.columns,unidades)]
        with (carpeta/f'{nombre}.las').open('w',encoding='utf8') as f:
            f.write('\n'.join(cab)+'\n~ASCII\n'); np.savetxt(f,d.to_numpy(),fmt='%.5f')
        for j in range(4): topes.append([nombre,f'Unidad {j+1}',z[0]+j*n*.125,z[0]+(j+1)*n*.125])
    pd.DataFrame(topes,columns=['WELL','FORMATION','TOP_FT','BASE_FT']).to_excel(raiz/'entradas'/'topes_pozos.xlsx',index=False)

if __name__ == '__main__': generar()
