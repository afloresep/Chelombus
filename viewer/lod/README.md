# A · Zoom continuo con teselas espaciales

Este piloto histórico usa muestras. El [visor actual](../atlas/README.md) carga los clústeres completos del índice publicado.

Un lienzo WebGL 2 contiene la vista general y el detalle. Se puede acercar con la rueda, desplazar arrastrando, pulsar un punto naranja o escribir un clúster (0 a 1199) y pulsar **Explore**. Un clic en un miembro verde pide su ID y SMILES. **Reset** vuelve al mapa global.

## Alcance del piloto

Se han reutilizado los mapas TMAP2 ya exportados en `/mnt/10tb_hdd/enamine_1b/site`. El árbol de representantes contiene 49.862 puntos y 49.861 aristas. Los 1.200 HTML locales disponibles contienen 2.399.416 puntos y 2.398.216 aristas en total. Al contar los IDs de las etiquetas aparecen 2.399.284 distintos en las muestras. De ellos, 179 también figuran en los representantes. La unión de los dos niveles contiene 2.448.967 IDs distintos. Los recuentos de la interfaz se refieren a filas. En la vista de ejemplo el clúster 332 aporta 2.000 de 14.249 filas y el 371 aporta 2.000 de 18.675. Los dos clústeres completos suman 32.909 IDs distintos según los Parquet. El nombre del directorio se refiere a la colección de origen. El piloto **no ha procesado mil millones de moléculas**.

El conversor conserva los pares de extremos y la geometría interna de cada mapa. Invierte Y para coordenadas de pantalla y centra cada mapa local en su representante. El lado del cuadrado es el mínimo entre 0,016 unidades globales y el 66 % de la distancia al vecino con detalle más próximo. Así se separan los cuadrados locales. La escala y posición relativas entre mapas son convenciones visuales. Las distancias entre miembros de mapas distintos no proceden de un TMAP conjunto. Cada mapa verde tapa los puntos y las aristas globales dentro de su recuadro. La selección respeta el mismo límite. La pestaña indica el tamaño de la muestra y, si se aporta el índice, el número de filas del clúster. El pie cuenta los puntos de la muestra cuyo centro queda en pantalla. Los representantes grises solo tienen ficha. En móvil se puede ampliar con dos dedos.

## Reproducción

Desde la raíz del checkout, en Linux con Chromium instalado. La conversión usa Python 3.12.13, NumPy 2.4.3 y SciPy 1.17.1. El código de TMAP2 ya se ejecutó al generar los HTML. El conversor lee sus bloques gzip/base64 sin ejecutar JavaScript.

```bash
cd viewer/lod
PY="$HOME/miniforge3/envs/tmap2/bin/python"
"$PY" build.py --index "$HOME/.cache/chelombus/enamine/index.json"
"$PY" serve.py
```

Abrir <http://127.0.0.1:8865/> o [comparar dos clústeres](http://127.0.0.1:8865/#compare/332/371). El índice es opcional y se genera con `viewer.prepare` sobre el mismo conjunto de datos. Los datos derivados quedan en `/tmp/chel-lod-data`. Para cambiar las rutas se admiten `build.py --site DIR --out DEST` y `serve.py --data DEST`. Usar un destino vacío si cambia el conjunto.

La prueba inicia y cierra su propio servidor en 127.0.0.1:8863. Para ejecutarla desde el mismo directorio con Playwright instalado en un entorno aislado:

```bash
uv venv --python "$HOME/miniforge3/envs/tmap2/bin/python" /tmp/chel-lod-pw
uv pip install --python /tmp/chel-lod-pw/bin/python 'playwright==1.65.2'
/tmp/chel-lod-pw/bin/python bench.py --chromium /usr/bin/chromium
```

Produce `/tmp/chel-lod.png` y `/tmp/chel-lod-results.json`. Este último incluye tiempos individuales, bytes, memoria y errores. El test también abre el clúster 0 por la interfaz, pulsa el primer miembro y comprueba su ID exacto contra el fichero de etiquetas. Para la medición se usó un entorno preexistente con esas versiones.

## Medición en Chromium headless

Prueba del 27 de diciembre de 2026, Chromium 132.0.6834.83 a 1.400 × 900, DPR 1, ANGLE sobre NVIDIA RTX 4090 y OpenGL 4.5. Máquina compartida, carga media de un minuto de 43,5 al arrancar. Una ejecución, un cliente. Se desactivó la caché HTTP. Se mantuvieron el navegador y la caché de disco del sistema. La red simulada usa CDP con 50 ms de latencia y 20 Mb/s de subida y bajada sobre el mismo servidor local.

| Operación | n | p50 ms | p95 ms | Peticiones | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Navegación local | 15 | 178,0 | 510,9 | 5 | 1.491.974 |
| Navegación con red simulada | 15 | 961,8 | 1.042,0 | 5 | 1.491.974 |
| Saltos locales a clústeres 1 a 30 | 30 | 79,0 | 94,7 | 96 | 1.896.248 |
| Mismos saltos en memoria | 30 | 30,2 | 32,6 | 0 | 0 |
| Saltos con red simulada a clústeres 100 a 129 | 30 | 147,65 | 164,9 | 94 | 2.024.424 |
| Mismos saltos en memoria | 30 | 31,15 | 34,3 | 0 | 0 |
| Barrido local de clústeres 200 a 499 | 300 | 67,25 | 85,3 | 845 | 19.592.676 |

En navegación se indican cuerpos de respuesta **por carga** de HTML, JS, dos índices y una tesela. Resource Timing estimó 1.493.474 B con cabeceras. En las demás filas se acumulan las teselas binarias de toda la serie, sin cabeceras. Los saltos usan la cámara directamente, sin la animación de 820 ms de Explore. La primera pasada puede reutilizar teselas globales de vistas anteriores. Los grupos local y simulado visitan regiones diferentes y no aíslan por sí solos el efecto de la red.

El tiempo de navegación empieza en el origen temporal del documento. Un salto se cronometra desde que se mueve la cámara. Ambos terminan en el siguiente callback de `requestAnimationFrame` tras dibujar la vista cargada. En los saltos también se espera que terminen todas las descargas en curso. Es una aproximación al tiempo de presentación, con un suelo de unos dos fotogramas para un salto en memoria. El p50 es la mediana y el p95 usa el rango superior más próximo. Con 15 cargas el p95 es el máximo, que en local fue la primera carga.

### Movimiento continuo

Se usó la misma trayectoria de 240 pasos de ida y vuelta entre la vista global y el clúster 0, con desplazamiento lateral y zoom de 1× a 81,4×. Los percentiles son de intervalos entre callbacks de animación. Los FPS se calculan con el intervalo medio. Un fotograma se cuenta como incompleto si al dibujar todavía falta alguna tesela solicitada para esa vista.

| Recorrido | FPS | p50 ms | p95 ms | Incompletos | Bytes de geometría |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local, primera vuelta | 60,00 | 16,7 | 16,7 | 19/240 | 1.349.312 |
| Local, repetición | 59,51 | 16,7 | 16,7 | 0/240 | 0 |
| Red simulada, primera vuelta | 59,76 | 16,7 | 16,8 | 54/240 | 1.349.312 |
| Red simulada, repetición | 60,00 | 16,7 | 16,7 | 0/240 | 0 |

La cámara mantuvo unos 60 FPS incluso cuando el detalle iba por detrás. Con red simulada faltó alguna tesela en el 22,5 % de los pasos de la primera vuelta. Los callbacks no garantizan que la GPU haya presentado cada imagen. El límite observado de unos 60 Hz tampoco permite inferir el rendimiento máximo de la GPU.

### Memoria

Se muestreó RSS en Linux aproximadamente cada 150 ms. El servidor pasó de 19,4 MiB en reposo a 21,0 MiB de pico. La suma de procesos de Chromium pasó de 743,0 MiB con página vacía a 935,8 MiB de pico. Esta suma cuenta memoria compartida varias veces e incluye el coste del navegador. No se midió VRAM. El mayor heap V8 usado en las lecturas al final de cada serie fue de 11,0 MiB. La caché de geometría en CPU terminó el barrido en 15,97 MiB tras descargar 19,6 MB adicionales, lo que verifica que hubo expulsiones. No hubo errores de página ni descargas fallidas.

## Cómo se sirve y qué cuesta

- Al arrancar se solicitan el manifiesto de ocupación, el índice de mapas locales y una tesela con el árbol global. A 4×, 16× y 64× cambian las particiones espaciales. Las cuatro rejillas contienen 1, 16, 197 y 1.674 teselas ocupadas. El árbol global mantiene todos sus puntos en cada nivel. El aumento de detalle real ocurre cuando el lado de un mapa local alcanza 84 píxeles CSS y se carga su tesela completa.
- Cada arista se almacena una vez por nivel, en la celda del primer extremo. La consulta se amplía según el segmento más largo y se filtra por las cajas reales, que incluyen ambos extremos. Se verificaron los totales globales y las cajas en cada nivel. Se conserva el conjunto global anterior mientras se completa el nuevo. No se cancelan peticiones ya enviadas. Un salto lejano puede quedar momentáneamente sin cobertura.
- El cliente admite seis descargas simultáneas. La caché LRU tiene un objetivo de 16 MiB para los datos binarios y las claves de selección en CPU. Protege las teselas visibles y pendientes de mostrar, de modo que puede excederlo si la vista lo exige. Al expulsar una tesela libera su búfer WebGL. El servidor HTTP/1.1 solo lee ficheros estáticos. No hay proceso de cálculo por consulta.
- Cada tesela en little endian empieza por dos uint32 (puntos y aristas). Cada punto usa dos float32 y una clave uint32. Cada línea usa cuatro float32. Se duplica la posición de sus extremos para no depender de otra tesela. El ID de Enamine permanece como texto en JSON gzip separado, agrupado por mapa o por bloques de 256 representantes. Abrir un miembro del clúster 0 transfiere otros 48.645 bytes comprimidos. La ficha se vuelve a pedir en cada selección.
- Se generan 4.486 ficheros, 147.104.236 bytes lógicos. El desglose es 5.599.584 B de árbol global, 67.174.048 B de geometría local, 74.250.097 B de etiquetas y 80.507 B de índices. La segunda conversión con datos en caché del sistema tardó 12,79 s y alcanzó 98.760 KiB RSS (`/usr/bin/time -v`). Queda fuera el coste de construir los mapas originales.

## Extrapolación de almacenamiento

Cada hoja con unos 2.000 puntos ocupa unos 56 kB de geometría. Para un árbol con aproximadamente una arista por punto se necesitan unos 28 B por punto. Los ficheros locales de ID y SMILES comprimidos añaden 72.605.813 / 2.399.416 ≈ 30,26 B por fila. Si se mantuvieran tamaños y compresibilidad similares, las hojas por sí solas ocuparían lo siguiente en GB decimales.

| Filas | Hojas de 2.000 | Geometría | Etiquetas | Suma aproximada |
| ---: | ---: | ---: | ---: | ---: |
| 100 M | 50.000 | 2,8 GB | 3,0 GB | 5,8 GB |
| 1.000 M | 500.000 | 28 GB | 30 GB | 58 GB |
| 10.000 M | 5.000.000 | 280 GB | 303 GB | 583 GB |

No se incluyen mapas superiores, índices, réplicas, sobrecoste de ficheros, cálculo de coordenadas ni datos de origen. Tampoco se han medido FPS o latencias a esas escalas. Un millón de hojas implicaría recorrer un millón de entradas en cada fotograma con el índice plano actual. Con cinco millones, el índice inicial ocuparía 80 MB y un representante por hoja añadiría unos 140 MB de geometría inicial. La clave actual admite 20 bits de clúster y hasta 4.095 miembros por hoja. A 10.000 M de filas ni siquiera cabrían los identificadores de todas las hojas.

Para crecer, el siguiente experimento sería paginar el índice espacial y los representantes con un presupuesto de puntos por vista, usar claves locales a cada página y guardar geometría y etiquetas en paquetes con acceso por rangos. Conviene medir con regiones densas y latencia de red antes de fijar su tamaño. A gran profundidad también harían falta coordenadas relativas a cada tesela para mantener precisión. La prueba actual depende del formato HTML de esta exportación y de WebGL 2. Ante un fallo de descarga hay que recargar la página.
