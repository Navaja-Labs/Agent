# NVB Trainer — Data Pipeline

## Objetivo

Preparar corpus propios para entrenar modelos Navaja Labs desde inicialización aleatoria. La adquisición por Internet es opcional; una vez descargados y verificados, los datos se conservan localmente y el entrenamiento no necesita conexión.

## Política de adquisición

La primera capa implementada es `src/data/source_policy.zig`. Valida:
- aprobación explícita del operador;
- identificador de fuente seguro;
- HTTPS obligatorio;
- host dentro de una lista permitida;
- ausencia de credenciales incrustadas en la URL;
- licencia dentro de una lista permitida;
- SHA-256 esperado en hexadecimal minúsculo.

Hosts iniciales permitidos: `huggingface.co`, `www.gutenberg.org` y `data.commoncrawl.org`. Esta lista no significa que cualquier dataset alojado allí esté autorizado: cada recurso debe revisarse individualmente, registrar su licencia y aprobarse manualmente.

El validador no ejecuta contenido, scripts, notebooks ni archivos descargados. No sigue redirecciones ni realiza descargas por sí mismo. La capa de transporte HTTP con límites de tamaño, timeout, control de redirecciones y verificación SHA-256 por streaming es una etapa posterior y debe invocar esta política antes de abrir una conexión.

## Flujo previsto

1. El operador registra fuente, URL, licencia, SHA-256 esperado y aprobación.
2. El futuro cliente HTTP descarga únicamente esa URL HTTPS, con tamaño máximo y sin ejecutar el contenido.
3. Se calcula SHA-256 por bloques y se compara con el valor aprobado.
4. El archivo se almacena en el directorio local de datasets.
5. El importador valida el formato y crea un manifiesto local de procedencia.
6. El entrenamiento consume exclusivamente archivos locales y exige la autorización firmada de Navaja Labs.

## Formato inicial de corpus

El formato objetivo para texto es JSONL UTF-8: un objeto JSON por línea, con el campo obligatorio `text` y metadatos opcionales como `source_id`, `license` y `language`. Los registros vacíos, excesivamente largos o sin procedencia deben rechazarse. No se aceptan archivos ejecutables como datasets.

## Offline-first

- Compilación y pruebas no descargan paquetes.
- La ejecución y el entrenamiento usan archivos locales.
- La descarga es una operación separada, explícita y cancelable.
- Los datasets verificados pueden trasladarse por USB.
- No se envía texto del usuario ni checkpoints a servicios externos.

## Estado

Implementado: política de aprobación de fuentes y pruebas unitarias de validación.

Pendiente: cliente HTTP seguro, límites de descarga, SHA-256 incremental de archivos grandes, importador JSONL streaming, deduplicación, filtros de calidad, manifiestos de procedencia y conexión con el entrenador Transformer. No se debe presentar esta etapa como un descargador funcional todavía.
