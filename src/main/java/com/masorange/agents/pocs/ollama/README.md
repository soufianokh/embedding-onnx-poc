# 🦙 Ollama POC - Sistema de Búsqueda Semántica

Sistema completo de indexación y búsqueda de dispositivos utilizando **Ollama** con el modelo `mxbai-embed-large` para generar embeddings de alta calidad.

## 📁 Contenido

- **`OllamaIndexer.java`** - Indexador paralelo que genera embeddings duales
- **`OllamaSearcher.java`** - Motor de búsqueda semántica con re-ranking inteligente

---

## 🚀 Características Principales

### OllamaIndexer
- ✅ **Embeddings duales**: Genera `embedding_core` (conceptos clave) y `embedding_full` (contexto completo)
- ✅ **Procesamiento paralelo**: Pool de 4 threads con sistema de reintentos automático
- ✅ **Ponderación inteligente**: Campos críticos (brand, name, category) con mayor peso
- ✅ **Batch inserts**: Inserciones optimizadas en bloques de 50 registros
- ✅ **Normalización L2**: Vectores normalizados para mejor precisión en búsquedas
- ✅ **Barra de progreso**: Feedback en tiempo real del proceso

### OllamaSearcher
- 🔍 **Búsqueda dual**: Combina similitud core (60%) + full (40%)
- 🎯 **Re-ranking multi-factor**: Similitud vectorial + fuzzy matching + overlap de tokens
- 🏷️ **Corrección de marcas**: Detección dinámica y corrección fuzzy de marcas
- 🔢 **Detección de números**: Bonificación por coincidencia de modelos numéricos
- ⚡ **Optimizado para precisión**: 200 candidatos iniciales refinados a top-10

---

## ⚙️ Configuración

### Variables de Entorno

#### Conexión Ollama
```bash
OLLAMA_HOST=http://localhost:11434    # Host de Ollama
EMBEDDING_MODEL=mxbai-embed-large     # Modelo de embeddings (1024 dims)
```

#### Base de Datos PostgreSQL + pgvector
```bash
DB_URL=jdbc:postgresql://localhost:5432/postgres
DB_USER=postgres
DB_PASSWORD=pass
```

#### Parámetros de Búsqueda (Opcionales)
```bash
SEARCH_TOP_K=10                       # Resultados finales a mostrar
SEARCH_CANDIDATE_LIMIT=200            # Candidatos iniciales para re-ranking
SEARCH_W_CORE_SIM=0.6                 # Peso similitud core
SEARCH_W_FULL_SIM=0.4                 # Peso similitud full
SEARCH_W_SIM=0.55                     # Peso similitud en scoring final
SEARCH_W_FUZZY_PREC=0.20              # Peso fuzzy matching
SEARCH_W_TOK_OVERLAP=0.08             # Peso overlap de tokens
SEARCH_W_BRAND_MATCH=0.03             # Bonus por coincidencia de marca
SEARCH_W_NUM_UNIT=0.05                # Bonus por número coincidente
SEARCH_W_NUM_MAX=0.10                 # Bonus máximo por números
```

---

## 📊 Requisitos

### 1. Ollama
```bash
# Instalar Ollama
brew install ollama  # macOS

# Iniciar servidor
ollama serve

# Descargar modelo (1024 dimensiones)
ollama pull mxbai-embed-large
```

### 2. PostgreSQL con pgvector
```sql
-- Habilitar extensión pgvector
CREATE EXTENSION IF NOT EXISTS vector;

-- La tabla se crea automáticamente al ejecutar el indexador
-- Estructura: devicesOllama (id, device, name, description, embedding, embedding_core, embedding_full)
```

### 3. Archivo de Datos
- Ubicación: `src/main/resources/devices.json`
- Formato: Array JSON con dispositivos
- Campos clave: `id`, `name`, `brand`, `model`, `category`, `description`

---

## 🎯 Uso

### 1. Indexar Dispositivos
```bash
# Compilar y ejecutar indexador
mvn clean compile
mvn exec:java -Dexec.mainClass="com.masorange.agents.pocs.ollama.OllamaIndexer"
```

**Salida esperada:**
```
🚀 Iniciando indexación con Ollama...
🔧 Configuración: Host=http://localhost:11434, Modelo=mxbai-embed-large, Threads=4
📊 1234 dispositivos cargados desde JSON
✅ Conectado a PostgreSQL
✅ Ollama está ejecutándose correctamente
[██████████████████████████████████████████████████] 100% 1234/1234
💾 Insertados: 1234/1234 ✅
✅ Procesamiento en 45.23s | Exitosos=1234 Errores=0
```

### 2. Realizar Búsquedas
```bash
# Búsqueda con consultas predeterminadas
mvn exec:java -Dexec.mainClass="com.masorange.agents.pocs.ollama.OllamaSearcher"

# Búsqueda con consultas personalizadas
mvn exec:java -Dexec.mainClass="com.masorange.agents.pocs.ollama.OllamaSearcher" \
  -Dexec.args="'samsung galaxy s21' 'iphone 15 pro' 'portatil gaming'"
```

**Ejemplo de salida:**
```
🔍 Buscador de Dispositivos
Modelo=mxbai-embed-large TopK=10 Cand=200
──────────────────────────────────────────────────────────────────────
Q: samsung galaxy s21  (234.5 ms)
1) Samsung Galaxy S21 5G 128GB  [brand=samsung model=s21]  sim=0.892 fuzzy=0.95 tok=1.00 score=0.894
2) Samsung Galaxy S21 Plus 256GB  [brand=samsung model=s21+]  sim=0.875 fuzzy=0.89 tok=0.75 score=0.856
3) Samsung Galaxy S21 Ultra  [brand=samsung model=s21 ultra]  sim=0.868 fuzzy=0.87 tok=0.75 score=0.845
```

---

## 🧠 Arquitectura de Búsqueda

### Fase 1: Preprocesamiento de Consulta
1. **Normalización**: Eliminación de acentos, minúsculas, limpieza
2. **Corrección de marca**: Fuzzy matching contra catálogo dinámico de marcas
3. **Extracción de números**: Detección de modelos numéricos (ej: "s21", "15", "13")
4. **Embeddings duales**:
   - `core`: Marca + primeros 6 tokens únicos
   - `full`: Consulta completa + contexto + números

### Fase 2: Recuperación de Candidatos
- Consulta dual usando distancia coseno (`<=>`) sobre ambas columnas
- Recupera 200 candidatos ordenados por suma de distancias
- Calcula similitud combinada: `0.6 × sim_core + 0.4 × sim_full`

### Fase 3: Re-ranking Inteligente
Calcula `finalScore` combinando múltiples factores:

| Factor | Peso | Descripción |
|--------|------|-------------|
| **Similitud vectorial** | 55% | Similitud coseno combinada core+full |
| **Fuzzy matching** | 20% | Levenshtein sobre name/brand/model |
| **Token overlap** | 8% | Proporción de tokens coincidentes |
| **Afinidad de longitud** | 5% | Similitud en número de tokens |
| **Marca exacta** | 3% | Bonus por coincidencia de marca |
| **Números** | ±10% | Bonus/penalty por modelos numéricos |

### Fase 4: Ordenamiento Final
1. Ordenar por `finalScore` (descendente)
2. Desempate por `similarity`
3. Devolver top-K resultados (default: 10)

---

## 🔧 Optimizaciones Implementadas

### Indexador
- ⚡ Procesamiento paralelo con 4 threads
- 🔄 Sistema de reintentos automático (3 intentos)
- 📦 Batch inserts de 50 registros
- 📏 Normalización L2 de vectores
- 🎚️ Ponderación diferencial por campo (brand ×2, name ×3, etc.)

### Buscador
- 🎯 Sin umbrales de similitud (ranking puro)
- 🚫 Cache de embeddings desactivado (prioridad a precisión)
- 🔄 Carga dinámica de marcas desde BD
- 🧮 Detección inteligente de números en consultas
- 📊 Múltiples señales de relevancia combinadas

---

## 📈 Rendimiento

| Métrica | Valor Típico |
|---------|--------------|
| **Indexación** | ~1200 devices/min (4 threads) |
| **Búsqueda** | 150-300 ms por consulta |
| **Precisión top-1** | ~85% en consultas exactas |
| **Precisión top-3** | ~95% en consultas con variaciones |

---

## 🐛 Troubleshooting

### Error: "No se puede conectar con Ollama"
```bash
# Verificar que Ollama está corriendo
ollama serve

# Verificar modelo descargado
ollama list | grep mxbai-embed-large
```

### Error: "Dimensión inesperada"
```sql
-- Ajustar columnas de la tabla (si es necesario)
ALTER TABLE devicesOllama ALTER COLUMN embedding TYPE vector(1024);
ALTER TABLE devicesOllama ALTER COLUMN embedding_core TYPE vector(1024);
ALTER TABLE devicesOllama ALTER COLUMN embedding_full TYPE vector(1024);
```

### Búsquedas imprecisas
1. Aumentar `SEARCH_CANDIDATE_LIMIT` a 300-500
2. Ajustar pesos de re-ranking según tus datos
3. Verificar calidad de datos indexados (campos `brand`, `model` consistentes)

---

## 📝 Notas Técnicas

- **Modelo**: `mxbai-embed-large` genera embeddings de **1024 dimensiones**
- **Normalización**: Todos los vectores se normalizan con L2 para coherencia
- **Índices recomendados**: Crear índices HNSW en PostgreSQL para mejor rendimiento
  ```sql
  CREATE INDEX ON devicesOllama USING hnsw (embedding_core vector_cosine_ops);
  CREATE INDEX ON devicesOllama USING hnsw (embedding_full vector_cosine_ops);
  ```

---

## 🔗 Dependencias

```xml
<!-- Jackson para JSON -->
<dependency>
    <groupId>com.fasterxml.jackson.core</groupId>
    <artifactId>jackson-databind</artifactId>
</dependency>
```
```xml
<!-- PostgreSQL JDBC -->
<dependency>
    <groupId>org.postgresql</groupId>
    <artifactId>postgresql</artifactId>
</dependency>
```

---

## 📄 Licencia

Código interno - MasOrange Agents POC

