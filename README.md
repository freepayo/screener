# Screener S&P 500 con web que se actualiza sola

Cada tarde de lunes a viernes, GitHub ejecuta el screener y publica la página con los resultados del día.
Enlace para compartir: `https://TU-USUARIO.github.io/NOMBRE-DEL-REPO/`

## Puesta en marcha (una sola vez)
1. Crea un repositorio **público** en github.com (+ arriba a la derecha → New repository).
2. Entra en la carpeta `web` que sale del zip, selecciona todo (Ctrl+A) y arrástralo a **uploading an existing file**.
   Si no sube la carpeta oculta `.github`, créala a mano: Add file → Create new file → nombre
   `.github/workflows/actualizar.yml` y pega el contenido del archivo.
3. **Settings → Pages → Source: GitHub Actions**.
4. (Opcional) **Settings → Secrets and variables → Actions**: `SEC_EMAIL` (tu correo, activa la comparación Yahoo/EDGAR) y `STOOQ_APIKEY`.
5. **Actions → Actualizar datos y web → Run workflow**. Tarda 15–40 minutos la primera vez.

## Cómo se usa la página
- **Candidatas**: pulsa **+** a la derecha de una acción para guardarla con el precio de ese día.
- **Mi lista y comparación**: sin cargar nada, muestra cuánto ha subido o bajado cada una desde que la guardaste, y compara con SPY y RSP.
  Puedes crear varias carteras, añadir compras antiguas a mano y guardar/recuperar una copia (CSV) arrastrándola al recuadro.
- La lista se guarda en el navegador de cada persona; no se sube a ningún sitio.
  Si se borran los datos del navegador se pierde: guarda una copia de vez en cuando.

## Qué hay en el repositorio
- `screener.py`, `config_sp500.yaml`: el programa y tus criterios.
- `comparar_fuentes.py`: compara Yahoo con SEC EDGAR (solo se ejecuta si has puesto `SEC_EMAIL`).
- `exportar_web.py`: deja en `docs/datos` los resultados, los precios de hoy y SPY/RSP.
- `docs/index.html`: la página. `.github/workflows/actualizar.yml`: el robot.

## Ojo
- El repositorio y la página son públicos (la página lleva "noindex" para que Google no la liste). Tu cartera no está en ninguno de los dos.
- Yahoo a veces bloquea las IP de GitHub: si una ejecución falla, la página sigue mostrando los últimos datos buenos.
- Los datos de Yahoo son para uso personal.
- Si ejecutas el screener a mano en Codespaces, haz antes `git pull`.
- Tras ~60 días sin actividad GitHub puede pausar las ejecuciones programadas; reactívalas en Actions.
