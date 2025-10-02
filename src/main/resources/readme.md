** Preparar base de datos
docker-compose -f src/test/resources/db/docker-compose.yml up -d --build
# Esperar a que la base de datos esté lista
### crear la extension vector
CREATE EXTENSION IF NOT EXISTS vector;
#### crear la tabla

```sql

CREATE TABLE devices (
	id varchar NOT NULL,
	device jsonb NULL,
	embedding public.vector NULL,
	created_at timestamptz NULL DEFAULT now(),
	"name" varchar NULL,
	description varchar NULL,
	CONSTRAINT devices_pkey PRIMARY KEY (id)
);
CREATE INDEX devices_embedding_idx ON public.devices USING ivfflat (embedding vector_cosine_ops) WITH (lists='100');

```

# Descargar modelo
pip install "optimum[onnxruntime]"         

Luego ejecutar este script de python para descargar el modelo

```python
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoTokenizer

# Modelo HuggingFace (multilingüe)
model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Exporta a ONNX
onnx_model = ORTModelForFeatureExtraction.from_pretrained(model_id, export=True)
onnx_model.save_pretrained("./onnx_model")

# Guarda también el tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.save_pretrained("./onnx_model")
```

# Iniciar la aplicación
Copia el modelo descargado a la carpeta de recursos . (copia la carpeta onnx_model entera)

Ejecuta la clase MainIndexer para indexar haciendo embedding algunos dispositivos de ejemplo.
Luego ejecuta la clase MainSearch para hacer búsquedas.
