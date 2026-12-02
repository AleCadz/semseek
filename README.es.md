# semseek

**grep por significado.** Hazle una pregunta a tu código en lenguaje normal y te dice el archivo y la línea que la
responde, aunque tus palabras no se parezcan en nada a los nombres del código. Corre **100 % en local, en tu GPU**.

```console
$ semseek dónde se crea un usuario nuevo
src/admin/users.resolver.ts:343  (lines 343-389, 0.681)
    343  @Mutation(() => User)
    344  async CreateUser(
    345    @Arg('input') input: UserInput,
    346    @Ctx() { orm }: Context,
```

`grep CreateUser` solo sirve si ya sabes cómo se llama. semseek relaciona *"dónde se crea un usuario nuevo"* →
`CreateUser`, *"juntar dos cuentas de mesas"* → `MergeModal.tsx` o *"ajustar existencias tras un conteo físico"* →
`StockModal.tsx`. Puedes preguntar en español sobre código escrito en inglés.

También lee **documentos**: PDF, Word (`.docx`), PowerPoint (`.pptx`) y Excel (`.xlsx`). Los resultados indican la
página, diapositiva, párrafo o fila de la hoja, y la vista previa muestra las líneas más cercanas a tu pregunta:

```console
$ semseek qué pasa cuando el banco emisor rechaza un pago
docs/integracion-pagos.pdf  (pp. 57-58, 0.694)
  p. 57  D Transacción declinada por el emisor de la tarjeta (modo producción)
         R Transacción o comando rechazado por la plataforma
```

[English version](README.md)

## Por qué semseek

- **Privado.** Ni tu código ni tus preguntas salen de tu máquina. Los modelos se descargan una vez de Hugging Face y
  después funciona sin conexión.
- **Aprovecha la GPU que no usas.** En una RTX 4050 Laptop procesa unos 26 fragmentos por segundo, unas 50 veces más
  rápido que en CPU. Basta con 6 GB de VRAM.
- **Índice incremental.** Después de la primera vez solo recalcula los archivos que cambiaron.
- **Entiende la estructura.** Los fragmentos siguen funciones, métodos y clases, así que cada resultado apunta a la
  función correcta y no a un bloque arbitrario de 60 líneas.
- **Código y documentos.** Especificaciones, manuales, presentaciones y hojas de cálculo que viven junto al código se
  buscan con la misma pregunta.
- **Útil para agentes.** Con `--json`, los agentes de programación (Claude Code, Cursor, scripts) pueden localizar
  código por significado antes de recurrir a grep.

## Instalación

Necesitas [uv](https://docs.astral.sh/uv/). Con una GPU NVIDIA con CUDA va rápido; sin ella funciona en CPU, pero
mucho más lento.

```bash
uv tool install git+https://github.com/AleCadz/semseek
```

La primera búsqueda descarga `Qwen/Qwen3-Embedding-0.6B` (~1,2 GB).

## Uso

```bash
semseek dónde se valida el PIN                  # busca en el repo actual (lo indexa la primera vez)
semseek -f src/auth.ts cambiar la contraseña    # solo en ese archivo (varios resultados del mismo)
semseek -f src/admin alta de usuarios           # solo en esa carpeta
semseek -f docs/manual.pdf política de reembolsos  # dentro de un PDF, Word, PowerPoint o Excel
semseek -C ~/src/otro-repo reintentos de conexión
semseek -n 10 --paths-only manejo de errores de pago
semseek --json dónde se numeran las facturas    # salida para scripts
semseek --rerank ...                            # segunda pasada con un reranker (ver abajo)
semseek --index                                 # solo indexar o actualizar
```

| Flag | Qué hace | Por defecto |
|---|---|---|
| `-f PATH` | Busca solo en un archivo o carpeta | todo el repo |
| `-C DIR` | Busca en otro directorio (sube hasta su raíz git) | directorio actual |
| `-n N` | Número de resultados: uno por archivo, salvo con `-f archivo` | 5 |
| `--paths-only` | Sin vista previa | apagado |
| `--json` | Salida JSON: `score`, `path`, `location` y, en archivos de texto, `lines` | apagado |
| `--rerank` | Reordena los 40 mejores con `Qwen3-Reranker-0.6B` | apagado |
| `--index` | Solo indexa o actualiza | apagado |

Variables de entorno:

| Variable | Qué ajusta | Por defecto |
|---|---|---|
| `SEMSEEK_CACHE` | Dónde se guardan los índices | `~/.cache/semseek` |
| `SEMSEEK_MAX_VRAM_GIB` | Tope de VRAM | 5.5 |

**Consejo:** describe lo que *hace* el código, no qué tipo de archivo es. *"Dónde se crea un usuario nuevo"* funciona
mejor que *"el resolver de registro"*.

## Cómo funciona

1. **Lista los archivos** con `git ls-files`, así que respeta `.gitignore`. Fuera de git recorre el directorio y salta
   `node_modules`, `dist`, `.venv` y similares. Ignora binarios, minificados, lockfiles y archivos de texto de más de
   300 KB.
2. **Extrae el texto de los documentos.** PDF página a página, Word con sus párrafos y tablas en orden, PowerPoint con
   las tablas y notas de cada diapositiva, y Excel fila a fila con el nombre de cada columna (`precio: 12 | producto:
   …`), poniendo primero las celdas de texto libre. Documentos de hasta 50 MB; hojas de hasta 5 000 filas y 50
   columnas.
3. **Trocea por estructura.** Cada función, método o clase es un fragmento, con sus decoradores y comentarios. Los
   pequeños se juntan hasta unas 40 líneas y las funciones de más de 70 se parten en ventanas. Los fragmentos que solo
   tienen imports, comentarios o `export {};` se descartan. Los documentos se trocean en bloques de unos 1 200
   caracteres, sin mezclar nunca dos hojas de Excel.
4. **Convierte cada fragmento en un vector** de 1024 números con `Qwen3-Embedding-0.6B`. Antes le antepone la ruta del
   archivo, porque nombres como `users/registration.ts` también aportan significado.
5. **Busca.** La pregunta se convierte en vector con una instrucción de búsqueda y se compara con todos los
   fragmentos por similitud coseno. Se muestra el mejor fragmento de cada archivo. En los documentos, la vista previa
   enseña las líneas más cercanas a la pregunta.

El índice vive en `~/.cache/semseek/<hash de la ruta del repo>/`: `vec.npy` (float16, 2 KB por fragmento) y
`meta.json`. El código en sí no se copia. Un repo de 1 400 archivos son unos 8 300 fragmentos y un índice de 17 MB, que
se crea en unos 5 minutos en una RTX 4050 Laptop.

### ¿Qué hace `--rerank`?

Añade un segundo modelo, un *reranker*, que lee la pregunta junto con cada uno de los 40 mejores fragmentos y los
vuelve a puntuar. En una prueba de 15 preguntas sobre un proyecto real:

| | Archivo correcto en 1.ª posición | Archivo correcto en el top 5 | Tiempo | Pico de VRAM |
|---|---|---|---|---|
| Por defecto | 7/15 | 15/15 | ~4 s | ~1,5 GB |
| `--rerank` | 9/15 | 13/15 | ~8 s | ~5,2 GB |

Mejora el primer puesto pero no siempre el top 5, por eso es opcional.

### Cómo leer la puntuación

semseek siempre devuelve algo, aunque no exista nada relacionado. Como referencia, un resultado real suele quedar
entre 0,05 y 0,1 por encima del resto. Si todos caen en una franja estrecha (por ejemplo, 0,55–0,60), probablemente lo
que buscas no está.

## Consejos

**Limita su RAM en Linux.** Si vas justo de memoria, ejecútalo dentro de un scope de systemd para que un pico solo
mate a semseek:

```bash
systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 semseek ...
```

**Totalmente sin conexión.** Con los modelos ya descargados, `export HF_HUB_OFFLINE=1` evita que consulte si hay
versiones nuevas en cada ejecución.

## Límites

- Cada búsqueda carga el modelo (~3 s; más si el sistema lo sacó de la caché de disco). Todavía no hay modo servidor.
- Localiza código por tema; no te dice si la lógica es correcta.
- Los PDF escaneados (imágenes sin capa de texto) no tienen texto que buscar: no hay OCR. Tampoco lee formatos
  antiguos (`.doc`, `.xls`, `.ppt`) ni OpenDocument.
- Las hojas de cálculo grandes dan un solo resultado por archivo, como todo lo demás; usa `-f hoja.xlsx` para ver
  varias filas que coinciden.
- El troceo por estructura usa heurísticas pensadas para TypeScript/JavaScript, Python, Go y Rust. En otros lenguajes
  cae a ventanas de líneas.

## Licencia

[MIT](LICENSE)
