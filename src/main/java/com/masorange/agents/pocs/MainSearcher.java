package com.masorange.agents.pocs;

import ai.djl.MalformedModelException;
import ai.djl.inference.Predictor;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ModelNotFoundException;
import ai.djl.repository.zoo.ModelZoo;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.TranslateException;
import ai.djl.translate.Translator;
import java.nio.file.Paths;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.SQLOutput;
import java.text.Normalizer;
import java.util.HashMap;
import java.util.Map;
import java.util.regex.Pattern;

public class MainSearcher {

  // CONFIGURACIÓN DE DETALLE DE TESTS
  private static final boolean SHOW_DETAILED_TEST_INFO = false; // Cambiar a true para ver detalles completos

  // Configuración optimizable del algoritmo híbrido
  // Configuración "Multi-word Priority" - Prioriza coincidencias de múltiples palabras
  private static final double VECTOR_WEIGHT = 0.50;  // Más reducido para dar prioridad a exact matching
  private static final double FUZZY_WEIGHT = 0.25;   // Más reducido para dar prioridad a exact matching
  private static final double EXACT_WEIGHT = 0.25;   // Aumentado significativamente para priorizar coincidencias exactas

  // THRESHOLDS DE FILTRADO - Configuración centralizada
  private static final double VECTOR_SIMILARITY_THRESHOLD = 0.10; // Más restrictivo
  private static final double FUZZY_THRESHOLD = 0.03; // Más restrictivo para ser más preciso
  private static final double MINIMUM_SCORE_THRESHOLD = 0.4; // Umbral mínimo del score final para mostrar productos

  // BONIFICACIONES Y PENALIZACIONES
  private static final double EXACT_MATCH_BONUS = 1.0; // Incrementado dramáticamente para múltiples palabras
  private static final double MULTI_WORD_BONUS = 0.80;  // Incrementado significativamente para múltiples palabras
  private static final double CATEGORY_BONUS = 0.15;    // Mantener categorización
  private static final double CATEGORY_PENALTY = -0.15; // Penalización por categorías incorrectas

  // WEIGHTS PARA FUZZY MATCHING POR CAMPO
  private static final double DESCRIPTION_WEIGHT = 0.5; // Peso reducido para descripciones en fuzzy matching

  // Cache para embeddings de consultas frecuentes
  private static final Map<String, float[]> embeddingCache = new HashMap<>();

  // Normalizador de texto para mejor matching
  private static final Pattern DIACRITICS_PATTERN = Pattern.compile("\\p{InCombiningDiacriticalMarks}+");

  public static void main(String[] args) throws Exception {
    // Conjunto de pruebas ordenado: casos normales → errores leves → corner cases
    String[] testQueries = {
          // ===== CASOS NORMALES (Consultas bien escritas) =====
          "movil samsung",        // Consulta común correcta
          "movil snsun",
          "samsung galaxy s20",     // Consulta específica correcta
          "iphone 13",              // Producto Apple específico
          "tablet ipad",            // Tablet correcta
          "xiaomi redmi note",      // Otra marca popular
          "auriculares bluetooth",  // Categoría de accesorios
          "smartwatch samsung",     // Smartwatch
          "huawei p30",             // Huawei específico

          // ===== ERRORES LEVES (Sin tildes, minúsculas) =====
          "movil samsung",          // Sin tilde pero correcto
          "portatil hp",          // Sin tilde en portátil
          "telefono xiaomi",        // Sin tilde en teléfono
          "celular huawei",         // Latinoamericanismo

          // ===== ERRORES TIPOGRÁFICOS COMUNES =====
          "movil samung",           // Error en Samsung
          "smartphone samsng",      // Error en Samsung (letra faltante)
          "iphone aplle",           // Error en Apple
          "movil huaway",           // Error en Huawei
          "móvil sansun",           // Error en Samsung (con tilde)
          "celular sansun",         // Error en Samsung + celular

          // ===== CORNER CASES (Productos no existentes, errores múltiples) =====
          "ifone 22",              // Error en iPhone + modelo inexistente
          "móvil sansun1",          // Error + número inválido
          "cafetera",               // Producto completamente fuera de catálogo
          "secador de pelo",        // Producto no listado
          "plancha pelo",           // Producto no listado
          "plancha de pelo",        // Producto no listado (variante)
          "rumba",                  // Producto no existente (¿robot aspirador?)
          "television sony",        // Posible producto no listado
          "camara fotografica",     // Producto potencialmente no listado
          "reloj inteligente",      // Variante de smartwatch
          "movil nokya",            // Marca con error extremo
          "tablet samsumg pro"      // Error + modelo
    };

    long startTime = System.currentTimeMillis();

    String url = "jdbc:postgresql://localhost:5432/postgres";
    String user = "postgres";
    String password = "pass";
    Connection conn = DriverManager.getConnection(url, user, password);
    Translator translator = TranslatorHelper.getTranslator();

    // Cargar modelo BGE
    Criteria<String, float[]> criteria = Criteria.builder()
          .setTypes(String.class, float[].class)
          .optModelPath(Paths.get("src/main/resources/bge-m3/onnx/model.onnx"))
          .optTranslator(translator)
          .optEngine("OnnxRuntime")
          .build();

    try (ZooModel<String, float[]> model = ModelZoo.loadModel(criteria);
         Predictor<String, float[]> predictor = model.newPredictor()) {

      System.out.println("🚀 EVALUACIÓN MEJORADA DEL BUSCADOR HÍBRIDO");
      System.out.println("⚙️  Configuración: Vector(" + (VECTOR_WEIGHT*100) + "%) + Fuzzy(" + (FUZZY_WEIGHT*100) + "%) + Exact(" + (EXACT_WEIGHT*100) + "%)");
      System.out.println("🎯 Umbral fuzzy: " + FUZZY_THRESHOLD + " | Bonificación exacta: " + EXACT_MATCH_BONUS + " | Score mínimo: " + MINIMUM_SCORE_THRESHOLD);
      System.out.println("=".repeat(100));

      int totalQueries = testQueries.length;
      long totalSearchTime = 0;

      // Probar cada query para evaluar robustez del modelo
      for (int i = 0; i < testQueries.length; i++) {
        String query = testQueries[i];
        System.out.println("\n" + "=".repeat(100));
        System.out.printf("🧪 PRUEBA %d/%d: \"%s\"\n", i+1, totalQueries, query);
        System.out.println("=".repeat(100));

        long queryStart = System.currentTimeMillis();
        searchSimilarDevices(conn, predictor, model, query.toLowerCase(), 10);
        long queryTime = System.currentTimeMillis() - queryStart;
        totalSearchTime += queryTime;

        System.out.printf("⏱️  Tiempo de búsqueda: %d ms\n", queryTime);

        // Pausa para mejor legibilidad
        Thread.sleep(500); // Reducido de 1000ms
      }

      // Estadísticas finales
      long totalTime = System.currentTimeMillis() - startTime;
      System.out.println("\n" + "=".repeat(100));
      System.out.println("📊 ESTADÍSTICAS FINALES");
      System.out.println("=".repeat(100));
      System.out.printf("🔍 Total consultas: %d\n", totalQueries);
      System.out.printf("⏱️  Tiempo total: %d ms (%.2f s)\n", totalTime, totalTime/1000.0);
      System.out.printf("⚡ Tiempo promedio por búsqueda: %.1f ms\n", (double)totalSearchTime/totalQueries);
      System.out.printf("💾 Consultas en cache: %d\n", embeddingCache.size());
      System.out.println("✅ Evaluación completada");

    }

    conn.close();
  }

  public static void searchSimilarDevices(Connection conn, Predictor<String, float[]> predictor,
                                          ZooModel<String, float[]> model, String query, int topK) throws Exception {

    if (SHOW_DETAILED_TEST_INFO) {
      System.out.println("🔄 Búsqueda híbrida mejorada: Vector + Fuzzy + Exact matching");
    }

    // Normalizar query para mejor matching
    String normalizedQuery = normalizeText(query);
    float[] queryEmbedding = getCachedEmbedding(predictor, model, normalizedQuery);

    // Dividir query normalizada en palabras individuales para exact matching
    String[] queryWords = normalizedQuery.trim().split("\\s+");
    if (SHOW_DETAILED_TEST_INFO) {
      System.out.printf("🔍 Palabras para exact matching (normalizadas): %s\n", String.join(", ", queryWords));
    }

    // ==================================================================================
    // CONSULTA SQL HÍBRIDA SIMPLIFICADA - Corregida para evitar errores de parámetros
    // ==================================================================================

    String sql = """
          SELECT 
              d.id,
              d.name,
              d.description,
              d.device->>'brand' AS brand,
              d.device->>'model' AS device_model,
              d.device->>'category' AS category,
              (1 - (d.embedding <=> ?::vector)) AS vector_similarity,
              
              -- FUZZY SIMILARITY 
              COALESCE(
                  GREATEST(
                      CASE WHEN d.device->>'brand' IS NOT NULL 
                           THEN similarity(LOWER(d.device->>'brand'), ?) 
                           ELSE 0 END,
                      CASE WHEN d.name IS NOT NULL 
                           THEN similarity(LOWER(d.name), ?) 
                           ELSE 0 END,
                      CASE WHEN d.device->>'model' IS NOT NULL 
                           THEN similarity(LOWER(d.device->>'model'), ?) 
                           ELSE 0 END
                  ), 0
              ) AS fuzzy_similarity,
              
              -- EXACT MATCHING BONUS (por palabras normalizadas sin tildes)
              (
                  SELECT COUNT(*)::float / ?::float * ?
                  FROM unnest(string_to_array(?, ' ')) AS word
                  WHERE word != '' 
                    AND (
                        regexp_replace(LOWER(UNACCENT(COALESCE(d.device->>'brand', ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                        OR regexp_replace(LOWER(UNACCENT(COALESCE(d.name, ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                        OR regexp_replace(LOWER(UNACCENT(COALESCE(d.device->>'model', ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                        OR regexp_replace(LOWER(UNACCENT(COALESCE(d.device->>'category', ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                    )
              ) AS exact_bonus,
              
              -- MULTI-WORD BONUS 
              CASE
                  WHEN (SELECT COUNT(*) FROM unnest(string_to_array(?, ' ')) AS word WHERE word != '' 
                        AND (
                            regexp_replace(LOWER(UNACCENT(COALESCE(d.device->>'brand', ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                            OR regexp_replace(LOWER(UNACCENT(COALESCE(d.name, ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                            OR regexp_replace(LOWER(UNACCENT(COALESCE(d.device->>'model', ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                            OR regexp_replace(LOWER(UNACCENT(COALESCE(d.device->>'category', ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                        )) > 1
                  THEN ?
                  ELSE 0
              END AS multi_word_bonus,
              
              -- CATEGORY BONUS
              CASE
                  WHEN (? LIKE '%movil%' OR ? LIKE '%telefono%' OR ? LIKE '%smartphone%')
                      AND UPPER(d.device->>'category') = 'SMARTPHONE'
                  THEN ?
                  WHEN ? LIKE '%tablet%' AND UPPER(d.device->>'category') = 'TABLET'
                  THEN ?
                  WHEN (? LIKE '%movil%' OR ? LIKE '%telefono%' OR ? LIKE '%smartphone%')
                      AND UPPER(d.device->>'category') IN ('SMARTWATCH', 'TABLET', 'OTROS')
                  THEN ?
                  ELSE 0
              END AS category_bonus
              
          FROM devices d
          WHERE d.embedding IS NOT NULL
              AND (1 - (d.embedding <=> ?::vector)) > ?
              AND COALESCE(
                  GREATEST(
                      CASE WHEN d.device->>'brand' IS NOT NULL 
                           THEN similarity(LOWER(d.device->>'brand'), ?) 
                           ELSE 0 END,
                      CASE WHEN d.name IS NOT NULL 
                           THEN similarity(LOWER(d.name), ?) 
                           ELSE 0 END,
                      CASE WHEN d.device->>'model' IS NOT NULL 
                           THEN similarity(LOWER(d.device->>'model'), ?) 
                           ELSE 0 END
                  ), 0
              ) > ?
          ORDER BY 
              -- COMBINED SCORE calculado dinámicamente
              (? * (1 - (d.embedding <=> ?::vector)) + 
               ? * COALESCE(
                  GREATEST(
                      CASE WHEN d.device->>'brand' IS NOT NULL 
                           THEN similarity(LOWER(d.device->>'brand'), ?) 
                           ELSE 0 END,
                      CASE WHEN d.name IS NOT NULL 
                           THEN similarity(LOWER(d.name), ?) 
                           ELSE 0 END,
                      CASE WHEN d.device->>'model' IS NOT NULL 
                           THEN similarity(LOWER(d.device->>'model'), ?) 
                           ELSE 0 END
                  ), 0
               ) + 
               ? * (
                  SELECT COUNT(*)::float / ?::float * ?
                  FROM unnest(string_to_array(?, ' ')) AS word
                  WHERE word != '' 
                    AND (
                        regexp_replace(LOWER(UNACCENT(COALESCE(d.device->>'brand', ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                        OR regexp_replace(LOWER(UNACCENT(COALESCE(d.name, ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                        OR regexp_replace(LOWER(UNACCENT(COALESCE(d.device->>'model', ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                        OR regexp_replace(LOWER(UNACCENT(COALESCE(d.device->>'category', ''))), '[^a-z0-9\\s]', ' ', 'g') LIKE '%' || word || '%'
                    )
               ) +
               CASE
                   WHEN (? LIKE '%movil%' OR ? LIKE '%telefono%' OR ? LIKE '%smartphone%')
                       AND UPPER(d.device->>'category') = 'SMARTPHONE'
                   THEN ?
                   WHEN ? LIKE '%tablet%' AND UPPER(d.device->>'category') = 'TABLET'
                   THEN ?
                   WHEN (? LIKE '%movil%' OR ? LIKE '%telefono%' OR ? LIKE '%smartphone%')
                       AND UPPER(d.device->>'category') IN ('SMARTWATCH', 'TABLET', 'OTROS')
                   THEN ?
                   ELSE 0
               END) DESC,
              -- Vector similarity como desempate final
              (1 - (d.embedding <=> ?::vector)) DESC
          LIMIT ?;
          """;

    try (PreparedStatement ps = conn.prepareStatement(sql)) {

      // ==================================================================================
      // CONFIGURACIÓN DE PARÁMETROS SIMPLIFICADA Y CORREGIDA
      // ==================================================================================

      int paramIndex = 1;

      // SECCIÓN SELECT (1-19)
      ps.setObject(paramIndex++, queryEmbedding);           // P1: Vector similarity en SELECT
      ps.setString(paramIndex++, query.toLowerCase());      // P2: brand fuzzy
      ps.setString(paramIndex++, query.toLowerCase());      // P3: name fuzzy
      ps.setString(paramIndex++, query.toLowerCase());      // P4: model fuzzy
      ps.setInt(paramIndex++, queryWords.length);           // P5: word count exact
      ps.setDouble(paramIndex++, EXACT_MATCH_BONUS);        // P6: exact bonus
      ps.setString(paramIndex++, normalizedQuery);          // P7: normalized query exact
      ps.setString(paramIndex++, normalizedQuery);          // P8: multi-word bonus query
      ps.setDouble(paramIndex++, MULTI_WORD_BONUS);         // P9: multi-word bonus value
      ps.setString(paramIndex++, normalizedQuery);          // P10: category checks
      ps.setString(paramIndex++, normalizedQuery);          // P11: category checks
      ps.setString(paramIndex++, normalizedQuery);          // P12: category checks
      ps.setDouble(paramIndex++, CATEGORY_BONUS);           // P13: smartphone bonus
      ps.setString(paramIndex++, normalizedQuery);          // P14: tablet category check
      ps.setDouble(paramIndex++, CATEGORY_BONUS);           // P15: tablet bonus
      ps.setString(paramIndex++, normalizedQuery);          // P16: penalty checks
      ps.setString(paramIndex++, normalizedQuery);          // P17: penalty checks
      ps.setString(paramIndex++, normalizedQuery);          // P18: penalty checks
      ps.setDouble(paramIndex++, CATEGORY_PENALTY);         // P19: penalty value

      // SECCIÓN WHERE (20-25)
      ps.setObject(paramIndex++, queryEmbedding);           // P20: Vector similarity WHERE
      ps.setDouble(paramIndex++, VECTOR_SIMILARITY_THRESHOLD); // P21: vector threshold
      ps.setString(paramIndex++, query.toLowerCase());      // P22: brand fuzzy WHERE
      ps.setString(paramIndex++, query.toLowerCase());      // P23: name fuzzy WHERE
      ps.setString(paramIndex++, query.toLowerCase());      // P24: model fuzzy WHERE
      ps.setDouble(paramIndex++, FUZZY_THRESHOLD);          // P25: fuzzy threshold

      // SECCIÓN ORDER BY (26-47)
      ps.setDouble(paramIndex++, VECTOR_WEIGHT);            // P26: vector weight
      ps.setObject(paramIndex++, queryEmbedding);           // P27: vector embedding ORDER BY
      ps.setDouble(paramIndex++, FUZZY_WEIGHT);             // P28: fuzzy weight
      ps.setString(paramIndex++, query.toLowerCase());      // P29: brand fuzzy ORDER BY
      ps.setString(paramIndex++, query.toLowerCase());      // P30: name fuzzy ORDER BY
      ps.setString(paramIndex++, query.toLowerCase());      // P31: model fuzzy ORDER BY
      ps.setDouble(paramIndex++, EXACT_WEIGHT);             // P32: exact weight
      ps.setInt(paramIndex++, queryWords.length);           // P33: word count exact ORDER BY
      ps.setDouble(paramIndex++, EXACT_MATCH_BONUS);        // P34: exact bonus ORDER BY
      ps.setString(paramIndex++, normalizedQuery);          // P35: normalized query ORDER BY
      ps.setString(paramIndex++, normalizedQuery);          // P36: category checks ORDER BY
      ps.setString(paramIndex++, normalizedQuery);          // P37: category checks ORDER BY
      ps.setString(paramIndex++, normalizedQuery);          // P38: category checks ORDER BY
      ps.setDouble(paramIndex++, CATEGORY_BONUS);           // P39: smartphone bonus ORDER BY
      ps.setString(paramIndex++, normalizedQuery);          // P40: tablet category ORDER BY
      ps.setDouble(paramIndex++, CATEGORY_BONUS);           // P41: tablet bonus ORDER BY
      ps.setString(paramIndex++, normalizedQuery);          // P42: penalty checks ORDER BY
      ps.setString(paramIndex++, normalizedQuery);          // P43: penalty checks ORDER BY
      ps.setString(paramIndex++, normalizedQuery);          // P44: penalty checks ORDER BY
      ps.setDouble(paramIndex++, CATEGORY_PENALTY);         // P45: penalty value ORDER BY
      ps.setObject(paramIndex++, queryEmbedding);           // P46: vector final ORDER BY
      ps.setInt(paramIndex++, topK);                        // P47: LIMIT

      // ==================================================================================
      // EJECUCIÓN Y PROCESAMIENTO DE RESULTADOS
      // ==================================================================================

      try (var rs = ps.executeQuery()) {
        System.out.println("🔍 Búsqueda: \"" + query + "\" | Top " + topK + " resultados | Score mínimo: " + MINIMUM_SCORE_THRESHOLD);
        System.out.println("=".repeat(80));

        int rank = 1;
        boolean hasResults = false;

        while (rs.next()) {
          hasResults = true;
          String id = rs.getString("id");
          String name = rs.getString("name");
          String description = rs.getString("description");
          String brand = rs.getString("brand");
          String deviceModel = rs.getString("device_model");
          String category = rs.getString("category");
          float vectorSim = rs.getFloat("vector_similarity");
          float fuzzySim = rs.getFloat("fuzzy_similarity");
          float exactBonus = rs.getFloat("exact_bonus");
          float multiWordBonus = rs.getFloat("multi_word_bonus");
          float categoryBonus = rs.getFloat("category_bonus");

          // Calcular combined score manualmente para mostrar
          float combinedScore = (float)(VECTOR_WEIGHT * vectorSim +
                FUZZY_WEIGHT * fuzzySim +
                EXACT_WEIGHT * exactBonus +
                multiWordBonus +
                categoryBonus);

          if (SHOW_DETAILED_TEST_INFO) {
            // Determinar relevance level
            String relevanceLevel = fuzzySim > FUZZY_THRESHOLD ? "HIGH" :
                  fuzzySim > 0.15 ? "MEDIUM" : "LOW";

            // Emoji basado en nivel de relevancia
            String relevanceEmoji = switch (relevanceLevel) {
              case "HIGH" -> "🎯";
              case "MEDIUM" -> "🔸";
              default -> "🔹";
            };

            System.out.printf("\n%s #%d - %s (Score: %.3f)\n",
                  relevanceEmoji, rank++, name != null ? name : "Sin nombre", combinedScore);
            System.out.printf("   📱 Marca: %s | Modelo: %s | Categoría: %s\n",
                  brand != null ? brand : "N/A",
                  deviceModel != null ? deviceModel : "N/A",
                  category != null ? category.toUpperCase() : "N/A");

            if (description != null && !description.trim().isEmpty()) {
              System.out.printf("   📝 %s\n", description.length() > 100 ? description.substring(0, 100) + "..." : description);
            }

            System.out.printf("   📊 Vector: %.3f | Fuzzy: %.3f | Exact: %.3f | Multi-word: %.3f | Categoría: %.3f | Final: %.3f\n",
                  vectorSim, fuzzySim, exactBonus, multiWordBonus, categoryBonus, combinedScore);

            // Mostrar análisis de matching mejorado por palabras normalizadas
            if (exactBonus > 0) {
              float matchedWordsRatio = exactBonus / (float)EXACT_MATCH_BONUS;
              int estimatedMatchedWords = Math.round(matchedWordsRatio * queryWords.length);

              System.out.printf("   ✅ Coincidencias exactas de palabras (normalizadas): %d/%d (%.1f%%) | Bonus: +%.3f\n",
                    estimatedMatchedWords, queryWords.length, matchedWordsRatio * 100, exactBonus);
              System.out.printf("   🎯 Contribución al score: %.4f\n", (float)EXACT_WEIGHT * exactBonus);

              // Mostrar qué palabras normalizadas coincidieron
              if (estimatedMatchedWords > 0) {
                System.out.printf("   🔍 Palabras normalizadas buscadas: %s\n", String.join(", ", queryWords));
                System.out.printf("   📝 Query original: \"%s\" → normalizada: \"%s\"\n", query, normalizedQuery);
              }
            } else {
              System.out.printf("   ❌ Sin coincidencias exactas de palabras (buscando normalizadas: %s)\n",
                    String.join(", ", queryWords));
            }

            if (fuzzySim > FUZZY_THRESHOLD) {
              System.out.printf("   🎯 Coincidencia tipográfica detectada (%.3f)\n", fuzzySim);
            }

            System.out.printf("   📈 Nivel de relevancia: %s\n", relevanceLevel);
            System.out.println("-".repeat(80));
          } else {
            // MODO SIMPLE: Solo mostrar consulta y resultados básicos con atributos
            System.out.printf("#%d - %s (Score: %.3f)\n",
                  rank++, name != null ? name : "Sin nombre", combinedScore);
            System.out.printf("   Marca: %s | Modelo: %s | Categoría: %s\n",
                  brand != null ? brand : "N/A",
                  deviceModel != null ? deviceModel : "N/A",
                  category != null ? category.toUpperCase() : "N/A");
            System.out.println("   ID: " + id);
            System.out.printf("   Score detallado - Vector: %.3f | Fuzzy: %.3f | Exact: %.3f | Multi-word: %.3f | Categoría: %.3f\n",
                  vectorSim, fuzzySim, exactBonus, multiWordBonus, categoryBonus);
            if (description != null && !description.trim().isEmpty()) {
              System.out.printf("   Descripción: %s\n",
//                  description.length() > 80 ?
//                        description.substring(0, 80) + "..." :
                    description);
            }
          }
        }

        if (!hasResults) {
          System.out.println("❌ No se encontraron resultados para la consulta.");
          System.out.println("💡 Intenta ajustar el umbral mínimo de score (" + MINIMUM_SCORE_THRESHOLD + ") para obtener más resultados.");
        }

        // Mostrar información final solo en modo detallado
        if (SHOW_DETAILED_TEST_INFO) {
          System.out.printf("\n💡 Algoritmo híbrido: %.0f%% vectorial + %.0f%% fuzzy + %.0f%% exacto (por palabras normalizadas)\n",
                VECTOR_WEIGHT*100, FUZZY_WEIGHT*100, EXACT_WEIGHT*100);
          System.out.printf("🔧 EXACT_MATCH_BONUS: %.2f | EXACT_WEIGHT: %.2f | Contribución máxima: %.4f\n",
                EXACT_MATCH_BONUS, EXACT_WEIGHT, EXACT_WEIGHT * EXACT_MATCH_BONUS);
          System.out.printf("🎯 MINIMUM_SCORE_THRESHOLD: %.2f | Solo productos con score >= %.2f se muestran\n",
                MINIMUM_SCORE_THRESHOLD, MINIMUM_SCORE_THRESHOLD);
          System.out.printf("🔍 Búsqueda por %d palabras normalizadas: %s\n", queryWords.length, String.join(", ", queryWords));
          System.out.printf("📝 Normalización: \"%s\" → \"%s\"\n", query, normalizedQuery);
          System.out.println("🔧 Normalización completa: minúsculas + sin tildes + sin caracteres especiales");
        }
      }
    }
  }

  // Caché de embeddings para consultas frecuentes
  public static float[] getCachedEmbedding(Predictor<String, float[]> predictor,
                                           ZooModel<String, float[]> model, String query) throws TranslateException {
    return embeddingCache.computeIfAbsent(query, k -> {
      try {
        return predictor.predict(k);
      } catch (TranslateException e) {
        throw new RuntimeException("Error generando embedding para: " + k, e);
      }
    });
  }

  // Normalización de texto mejorada
  public static String normalizeText(String text) {
    if (text == null) return "";

    // Convertir a minúsculas y normalizar acentos
    String normalized = text.toLowerCase();
    normalized = Normalizer.normalize(normalized, Normalizer.Form.NFD);
    normalized = DIACRITICS_PATTERN.matcher(normalized).replaceAll("");

    // Limpiar caracteres especiales pero mantener espacios
    normalized = normalized.replaceAll("[^a-z0-9\\s]", " ");

    // Normalizar espacios
    normalized = normalized.replaceAll("\\s+", " ").trim();

    return normalized;
  }
}
