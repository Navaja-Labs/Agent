# Navaja Labs — formato de confianza NVB

## Identidad decimal de 50 dígitos

Cada clave pública Ed25519 tendrá una huella decimal fija de **50 dígitos**. La huella se calcula a partir de SHA-256 de la clave pública y sirve para identificarla y compararla visualmente.

La huella NO es una contraseña, NO es una clave privada y NO autentica archivos por sí sola. Un atacante puede copiar una huella pública; la seguridad real depende de verificar la firma criptográfica.

## Firma real

NVB usará **Ed25519** para firmar manifiestos. Una firma Ed25519 ocupa 64 bytes (128 caracteres hexadecimales). El Launcher debe verificarla con una clave pública de confianza integrada en la distribución oficial.

Flujo previsto:
1. El publicador genera una clave Ed25519 fuera del repositorio.
2. La clave privada permanece fuera del código, Git y los equipos de usuarios.
3. El publicador firma el manifiesto que contiene hashes SHA-256 de todos los archivos del paquete.
4. El Launcher verifica la firma Ed25519 y después comprueba los hashes.
5. Si falta la firma, no coincide o algún hash cambia, el paquete se rechaza.
6. La huella decimal de 50 dígitos se muestra como identificador de la clave pública.

## Reglas obligatorias

- Nunca subir claves privadas, semillas ni archivos de firma secreta al repositorio.
- No confiar en una huella de 50 dígitos como prueba de autenticidad.
- No aceptar manifiestos sin firma válida.
- No permitir que un manifiesto reemplace la clave pública raíz de confianza.
- La rotación de claves debe estar firmada por una clave raíz ya confiable.

## Estado de implementación

- [x] Formato y validador de huella decimal de 50 dígitos.
- [x] Derivación determinista desde SHA-256 de la clave pública.
- [ ] Generación segura de claves Ed25519.
- [ ] Firma de manifiestos.
- [ ] Verificación Ed25519 en el Launcher.
- [ ] Verificación de hashes de paquetes.
- [ ] Integración con el Launcher universal.

El motor de inferencia NVB Nano se desarrollará después; este commit se concentra únicamente en identidad y seguridad.
