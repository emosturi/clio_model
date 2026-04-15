# Clio: qué modelo vamos a entrenar (paso a paso)

Este documento fija el **problema**, las **entradas/salidas** y el **papel del aprendizaje automático**. Aún no hay código en el repositorio; solo tus PDF en `data/forms/`.

---

## Paso 1 — Objetivo de negocio

Tienes **datos de un afiliado** (nombre, edad, modalidad, etc.) y **formularios en PDF** que las aseguradoras exigen para rentas vitalicias.

**Meta:** producir, para cada formulario, los **valores correctos en cada campo** del PDF (o un borrador revisable).

Eso es distinto de “un solo modelo que clasifica sí/no”: aquí el sistema debe **decidir qué valor va en qué hueco** de muchos formularios distintos.

---

## Paso 2 — Qué significa “inferir los campos” desde el PDF

Los PDF pueden ser:

1. **Rellenables (AcroForm):** tienen nombres internos de campos (`edad`, `Text1`, etc.). Ahí “inferir” es **leer la lista de campos** del archivo (reglas del formato PDF, no machine learning).
2. **Solo imagen o PDF plano:** no hay campos; hay que **detectar cajas y texto** (OCR, detección de layout). Eso sí suele llevar modelos de visión o document AI, y es un salto de complejidad.

**Decisión previa al entrenamiento:** saber si tus formularios son mayormente tipo (1) o (2). Eso define la mitad del pipeline.

---

## Paso 3 — Dónde entra el “modelo” en el sentido ML

Aunque ya sepamos los **nombres de campos** del PDF, falta la pieza difícil:

> Para el campo llamado `X` en el PDF, ¿qué dato del cliente uso (qué columna, qué regla, qué texto generado)?

Eso es un problema de **alineación o mapeo**:

- **Entrada del modelo (ejemplo):** representación del *nombre/etiqueta del campo* + quizá contexto (página, vecinos, tipo de campo).
- **Salida deseada:** un identificador de “dato de cliente” (columna en una tabla, clave en JSON, o texto libre si el campo es narrativo).

Ese mapeo puede resolverse con:

- **Baseline:** similitud de cadenas (fuzzy) entre nombre del campo y nombres de columnas.
- **Modelo supervisado:** entrenas con ejemplos en los que un humano (o proceso) marcó “este campo del PDF = este atributo del cliente”.
- **Modelos generativos (LLM):** útiles cuando el campo es descriptivo o el PDF mezcla instrucciones y datos; requieren control de calidad y datos sensibles.

**“El modelo que entrenamos”** en la primera versión razonable suele ser, pues, **el mapeo campo-PDF → fuente de dato del cliente**, no la lectura del PDF en sí (si el PDF ya expone campos).

---

## Paso 4 — Qué datos necesitas para entrenar

Necesitas al menos dos capas de datos (pueden estar anonimizados):

1. **Perfil del cliente** en formato tabular o JSON (una fila por persona, columnas estables).
2. **Supervisión del mapeo:** para cada PDF (o cada familia de formularios), ejemplos del tipo: “campo `…` del PDF → columna `…` del cliente” (o el valor literal si prefieres aprender a copiar el valor final).

Sin (2), un modelo solo puede adivinar por nombre de campo o sinónimos; con (2), aprende patrones de nomenclatura propios de cada aseguradora.

---

## Paso 5 — Cómo medir si va bien

Ejemplos de métricas alineadas con el negocio:

- **Mapeo:** porcentaje de campos donde el modelo eligió la misma columna (o el mismo valor) que un revisor.
- **Valor final:** porcentaje de campos cuyo valor coincide con una **revisión humana** del PDF ya rellenado (gold).
- **Coste de corrección:** cuántos campos el operador tuvo que tocar (útil en producción).

---

## Paso 6 — Qué construiremos después en código (orden sugerido)

1. **Inventariar campos por PDF (AcroForm).** En el repo: `pip install -r requirements.txt` y `python scripts/inventory_pdf_fields.py`. Salidas en `data/derived/form_fields_inventory.csv` (cada campo) y `data/derived/pdfs_resumen.csv` (por PDF: cuántos campos y si parece “plano” sin AcroForm).
2. Definir el esquema de **datos de cliente** (columnas canónicas), usando el inventario del punto 1 como guía de qué datos hay que poder expresar.
3. Crear el formato del **dataset de supervisión** del mapeo.
4. Entrenar un baseline supervisado + línea base fuzzy.
5. Rellenar PDF y exportar para revisión humana.

Los PDF sin filas en el inventario suelen ser **no rellenables** a nivel AcroForm (imagen / PDF plano); para esos haría falta otro pipeline (OCR o layout), distinto del inventario actual.
