-- Script para actualizar el esquema de la tabla devices
-- El modelo BGE-m3 genera embeddings de 1024 dimensiones

-- Eliminar la tabla existente si existe
DROP TABLE IF EXISTS devices;

-- Crear la tabla con las dimensiones correctas para BGE-m3
CREATE TABLE devices (
    id VARCHAR(255) PRIMARY KEY,
    device JSONB,
    name VARCHAR(500),
    description TEXT,
    embedding VECTOR(1024)  -- Cambiado de 384 a 1024 dimensiones para BGE-m3
);

-- Crear índice para búsquedas de similitud vectorial
CREATE INDEX idx_devices_embedding ON devices USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

------------------------------------------------------------------------------------
-- Actualización de la tabla devicesOllama para embeddings de 768 dimensiones
CREATE TABLE devicesOllama (
  id TEXT PRIMARY KEY,
  device JSONB NOT NULL,
  name TEXT,
  description TEXT,
  embedding vector(768),
  embedding_core vector(768),
  embedding_full vector(768)
);

-- Borra los índices antiguos si apuntaban a 768 (cámbiales el nombre real si difiere)
DROP INDEX IF EXISTS idx_devices_embedding_core;
DROP INDEX IF EXISTS idx_devices_embedding_full;

-- Crea nuevos índices IVF para búsquedas aproximadas
CREATE INDEX idx_devices_embedding_core
  ON devicesOllama USING ivfflat (embedding_core vector_cosine_ops) WITH (lists=100);

CREATE INDEX idx_devices_embedding_full
  ON devicesOllama USING ivfflat (embedding_full vector_cosine_ops) WITH (lists=100);

ANALYZE devicesOllama;

