-- Script para habilitar extensiones necesarias para búsqueda difusa
-- Ejecutar como superusuario (postgres) antes de usar la aplicación

-- Habilitar extensión pg_trgm para similitud de strings y búsqueda difusa
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Habilitar extensión pgvector si no está habilitada
CREATE EXTENSION IF NOT EXISTS vector;

-- Verificar que las extensiones están instaladas
SELECT extname, extversion FROM pg_extension WHERE extname IN ('pg_trgm', 'vector');

-- Mostrar funciones disponibles de pg_trgm
\df *similarity*
\df *<%*

-- Crear índices adicionales para mejorar rendimiento de búsqueda difusa
-- (ejecutar después de cargar datos)
-- CREATE INDEX CONCURRENTLY idx_devices_brand_trgm ON devices USING gin (lower(device->>'brand') gin_trgm_ops);
-- CREATE INDEX CONCURRENTLY idx_devices_name_trgm ON devices USING gin (lower(name) gin_trgm_ops);
-- CREATE INDEX CONCURRENTLY idx_devices_model_trgm ON devices USING gin (lower(device->>'model') gin_trgm_ops);
