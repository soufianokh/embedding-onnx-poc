package com.masorange.agents.pocs;

import ai.djl.MalformedModelException;
import ai.djl.inference.Predictor;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ModelNotFoundException;
import ai.djl.repository.zoo.ModelZoo;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.TranslateException;
import ai.djl.translate.Translator;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Paths;
import java.sql.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class MainIndexer {

  // Configuración de pesos para campos importantes
  private static final int BRAND_WEIGHT = 2;      // Marca es muy importante
  private static final int CATEGORY_WEIGHT = 2;   // Categoría es muy importante
  private static final int NAME_WEIGHT = 3;       // Nombre es importante
  private static final int MODEL_WEIGHT = 1;      // Modelo es importante
  private static final int DESCRIPTION_WEIGHT = 0; // Descripción peso normal
  private static final int OTHER_WEIGHT = 0;      // Otros campos peso normal

  // Configuración para barra de progreso optimizada
  private static final int PROGRESS_UPDATE_INTERVAL = 10; // Actualizar cada 10 elementos
  private static final int PROGRESS_BAR_WIDTH = 50;

  // Variables para controlar la frecuencia de actualización
  private static long lastUpdateTime = 0;
  private static final long MIN_UPDATE_INTERVAL_MS = 500; // Mínimo 50ms entre actualizaciones

  public static void main(String[] args) throws SQLException, ModelNotFoundException, MalformedModelException, IOException, TranslateException {
    System.out.println("🚀 Iniciando indexación con embeddings ponderados...");
    InputStream inputStream = MainIndexer.class.getClassLoader().getResourceAsStream("devices.json");
    ObjectMapper mapper = new ObjectMapper();
    List<Map<String, Object>> devices = mapper.readValue(
        inputStream,
        new TypeReference<List<Map<String, Object>>>() {
        }
    );

    // 2. Configurar conexión a Postgres
    String url = "jdbc:postgresql://localhost:5432/postgres";
    String user = "postgres";
    String password = "pass";
    Connection conn = DriverManager.getConnection(url, user, password);
    Translator translator = TranslatorHelper.getTranslator();
    // 3. Cargar modelo de embeddings HuggingFace con DJL (ONNX)
    Criteria<String, float[]> criteria = Criteria.builder()
        .setTypes(String.class, float[].class)
        .optModelPath(Paths.get("src/main/resources/bge-m3/onnx/model.onnx"))
        .optTranslator(translator)
        .optEngine("OnnxRuntime")
        .build();

    try (ZooModel<String, float[]> model = ModelZoo.loadModel(criteria);
        Predictor<String, float[]> predictor = model.newPredictor()) {

      // 4. Preparar SQL de inserción
      String insertSql = "INSERT INTO devices (id, device, name, description, embedding) \n"
          + "VALUES (?, ?::jsonb, ?, ?, ?)\n"
          + "ON CONFLICT (id) DO UPDATE SET\n"
          + "device = EXCLUDED.device,\n"
          + "name = EXCLUDED.name,\n"
          + "description = EXCLUDED.description,\n"
          + "embedding = EXCLUDED.embedding";

      try (PreparedStatement ps = conn.prepareStatement(insertSql)) {
        int deviceCount = 0;
        int totalDevices = devices.size();
        long startTime = System.currentTimeMillis();

        System.out.printf("📊 Procesando %d dispositivos...\n", totalDevices);

        for (Map<String, Object> device : devices) {
          deviceCount++;

          // Construcción de texto ponderado para embedding
          List<String> weightedTokens = buildWeightedTokens(device);
          String textForEmbedding = String.join(" ", weightedTokens);

          String deviceJson = mapper.writeValueAsString(device);

          // 5. Generar embedding con texto ponderado
          float[] rawEmbedding = predictor.predict(textForEmbedding);

          // 6. Insertar en Postgres
          ps.setString(1, (String) device.get("id"));
          ps.setString(2, deviceJson); // JSONB
          ps.setString(3, (String) device.get("name"));
          ps.setString(4, (String) device.get("description"));
          ps.setObject(5, rawEmbedding); // vector
          ps.addBatch();

          // Actualizar barra de progreso solo cuando es necesario
          updateProgressBarOptimized(deviceCount, totalDevices, (String) device.get("name"));

          // Ejecutar batch cada 100 dispositivos para mejor rendimiento
          if (deviceCount % 100 == 0) {
            ps.executeBatch();
          }
        }

        // Ejecutar último batch
        ps.executeBatch();

        // Mostrar estadísticas finales
        long endTime = System.currentTimeMillis();
        long totalTime = endTime - startTime;
        double avgTimePerDevice = (double) totalTime / deviceCount;

        // Línea final para completar la barra de progreso
        System.out.printf("\r[%s] 100%% ✅ Completado                                    \n",
            "█".repeat(PROGRESS_BAR_WIDTH));
        System.out.printf("⚡ %d dispositivos procesados en %.2fs (%.1fms/dispositivo)\n",
            deviceCount, totalTime / 1000.0, avgTimePerDevice);
      }
    }

    conn.close();
    System.out.println("✅ Dispositivos insertados con embeddings PONDERADOS en Postgres+pgvector");
    System.out.printf("🎯 Pesos aplicados: Marca x%d, Categoría x%d, Nombre x%d, Modelo x%d, Descripción x%d\n",
        BRAND_WEIGHT, CATEGORY_WEIGHT, NAME_WEIGHT, MODEL_WEIGHT, DESCRIPTION_WEIGHT);
    System.out.printf("🧠 Modelo %s (ONNX) usado para embeddings\n", criteria.getModelName());
  }

  /**
   * Barra de progreso optimizada que se actualiza con menor frecuencia
   */
  private static void updateProgressBarOptimized(int current, int total, String currentDevice) {
    long currentTime = System.currentTimeMillis();

    // Solo actualizar si ha pasado suficiente tiempo O si es un múltiplo del intervalo O si es el último
    boolean shouldUpdate = (current % PROGRESS_UPDATE_INTERVAL == 0) ||
                          (current == total) ||
                          (currentTime - lastUpdateTime >= MIN_UPDATE_INTERVAL_MS);

    if (!shouldUpdate) {
      return;
    }

    lastUpdateTime = currentTime;

    int progress = (int) ((double) current / total * PROGRESS_BAR_WIDTH);
    int percentage = (int) ((double) current / total * 100);

    // Usar StringBuilder es más eficiente para concatenaciones
    StringBuilder display = new StringBuilder(100); // Pre-allocate capacity
    display.append("\r[");

    // Construir barra más eficientemente
    if (progress > 0) {
      display.append("█".repeat(progress));
    }
    if (progress < PROGRESS_BAR_WIDTH) {
      display.append("░".repeat(PROGRESS_BAR_WIDTH - progress));
    }

    display.append("] ");
    display.append(String.format("%3d%%", percentage));
    display.append(" - ");
    display.append(current);
    display.append("/");
    display.append(total);

    // Solo mostrar nombre si hay espacio disponible
    if (currentDevice != null && !currentDevice.isEmpty()) {
      String deviceName = currentDevice.length() > 25 ?
          currentDevice.substring(0, 22) + "..." : currentDevice;
      display.append(" - ");
      display.append(deviceName);
    }

    // Agregar espacios para limpiar caracteres residuales de actualizaciones anteriores
    display.append("    ");

    System.out.print(display.toString());
    System.out.flush();
  }

  /**
   * Construye tokens ponderados dando más importancia a campos clave
   */
  private static List<String> buildWeightedTokens(Map<String, Object> device) {
    List<String> tokens = new ArrayList<>();

    // CAMPOS MUY IMPORTANTES (peso x3)
    addWeightedField(tokens, device, "brand", BRAND_WEIGHT);
    addWeightedField(tokens, device, "category", CATEGORY_WEIGHT);

    // CAMPOS IMPORTANTES (peso x2)
    addWeightedField(tokens, device, "name", NAME_WEIGHT);
    addWeightedField(tokens, device, "model", MODEL_WEIGHT);
    addWeightedField(tokens, device, "model_web", MODEL_WEIGHT);

    // CAMPOS NORMALES (peso x1)
    addWeightedField(tokens, device, "description", DESCRIPTION_WEIGHT);
    addWeightedField(tokens, device, "category_web", OTHER_WEIGHT);
    addWeightedField(tokens, device, "colour", OTHER_WEIGHT);
    addWeightedField(tokens, device, "comments", OTHER_WEIGHT);

    return tokens;
  }

  /**
   * Añade un campo al texto de embedding con el peso especificado
   */
  private static void addWeightedField(List<String> tokens, Map<String, Object> device,
      String fieldName, int weight) {
    Object value = device.get(fieldName);
    if (value != null) {
      String cleanValue = cleanText(value.toString());
      if (!cleanValue.trim().isEmpty()) {
        // Repetir el campo según su peso
        for (int i = 0; i < weight; i++) {
          if (i == 0) {
            tokens.add("[" + fieldName + "]:"); // Añadir etiqueta de campo una vez
          }
          tokens.add(cleanValue);
        }
      }
    }
  }

  /**
   * Limpia y normaliza el texto para mejor calidad de embedding
   */
  private static String cleanText(String text) {
    return text.toLowerCase()
        .replaceAll("\\s+", " ")                  // Normalizar espacios múltiples
        .trim();
  }
}
