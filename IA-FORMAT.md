# Formato de paquete `.ia` de Navaja Labs

**Estado: propuesta técnica V1; todavía no es un formato implementado ni compatible con NVB Launcher.**

## Objetivo

Un archivo `.ia` representa exactamente **un agente completo**. NVB Launcher abre un único archivo, valida su estructura, autenticidad e integridad y, más adelante, entrega sus componentes al runtime compatible.

Un paquete puede contener los pesos del modelo, tokenizer, configuración de arquitectura, plantillas de conversación, metadatos y recursos auxiliares. No puede contener otro agente anidado ni instrucciones ejecutables arbitrarias.

## Contenido lógico

Cada paquete contiene:

- Identidad única del agente y versión del paquete.
- Identificador y versión del formato `.ia`.
- Familia/arquitectura del modelo y versión del runtime requerida.
- Pesos del modelo en el formato nativo que definamos.
- Tokenizer y sus vocabularios/reglas.
- Configuración: dimensiones, cuantización, contexto y parámetros compatibles.
- Metadatos: nombre, fabricante, descripción, capacidades declaradas y licencia.
- Manifiesto con tamaño y SHA-256 de cada componente.
- Firma Ed25519 del manifiesto y de los metadatos críticos.

Los componentes son datos, no programas. La carga de código nativo o plugins ejecutables queda fuera de V1.

## Contenedor binario

V1 será un contenedor binario propio, no un ZIP, TAR ni un GGUF renombrado. El diseño exacto de bytes queda pendiente de congelarse tras implementar y probar el lector.

Orden lógico previsto:

1. Cabecera con magic bytes, versión, flags y límites.
2. Manifiesto canónico.
3. Firma Ed25519 del contenido autenticado.
4. Tabla de componentes.
5. Datos de cada componente.

V1 no tendrá compresión. Esto evita complejidad y riesgos de descompresión en el primer lector. Los tamaños se validarán antes de reservar memoria o leer componentes.

## Reglas de seguridad

- NVB Launcher obtiene la clave pública de una raíz de confianza incorporada en una versión oficial del Launcher; nunca confía en una clave proporcionada únicamente por el propio `.ia`.
- Verificar la firma antes de aceptar el paquete y comprobar SHA-256 y tamaños de todos los componentes antes de cargarlos.
- Rechazar versiones desconocidas, campos duplicados, rutas inseguras, componentes repetidos, tamaños fuera de límites, truncamiento, datos sobrantes no definidos y firmas inválidas.
- No extraer rutas del paquete directamente al sistema de archivos. El lector trabaja con identificadores de componentes y buffers controlados.
- Un paquete no puede cambiar la política de seguridad del Launcher ni concederse permisos del sistema.
- Ningún agente obtiene acceso directo e irrestricto al sistema operativo. Toda acción que modifique archivos, aplicaciones, configuración o el sistema pasa por el controlador de permisos de Navaja Labs y requiere aprobación explícita del usuario.
- Mantener límites configurables de tamaño total, número de componentes y memoria. No reservar memoria basándose únicamente en valores declarados por el paquete.

## Compatibilidad y extensibilidad

- Cada archivo contiene un solo agente.
- Un agente puede declarar qué runtime y capacidades necesita.
- El Launcher debe rechazar incompatibilidades; no debe intentar ejecutar un agente con un runtime incorrecto.
- Los campos críticos tienen orden y codificación canónicos para evitar firmas ambiguas.
- Las extensiones futuras deben usar campos identificados y versionados; un lector antiguo rechazará extensiones críticas que no comprenda.

## Relación con el manifiesto actual

`src/security/manifest.zig` ya contiene un primer parser de manifiesto canónico V1 y validación SHA-256. Ese manifiesto es una pieza de la futura especificación del contenedor, no equivale por sí solo a un archivo `.ia`.

## Etapas

1. Congelar la especificación binaria y sus límites.
2. Implementar lector/escritor `.ia` en Zig con pruebas de archivos válidos y malformados.
3. Implementar herramienta de empaquetado y firma; la clave privada nunca se almacena en el repositorio ni en el Launcher.
4. Integrar la verificación en NVB Launcher.
5. Crear el primer paquete real cuando exista un modelo y un runtime compatibles.

Hasta completar estas etapas, ningún archivo con extensión `.ia` debe considerarse ejecutable o confiable.
