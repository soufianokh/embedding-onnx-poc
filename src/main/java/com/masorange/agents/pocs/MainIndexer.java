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
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class MainIndexer {

  public static void main(String[] args) throws SQLException, ModelNotFoundException, MalformedModelException, IOException, TranslateException {
    System.out.println("Hello, World!");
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
        .optModelPath(Paths.get("src/main/resources/onnx_model/model.onnx"))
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
        for (Map<String, Object> device : devices) {
          List<String> words = new ArrayList<>();
          if (device.get("name") != null) {
            words.add(((String) device.get("name")).toLowerCase());
          }
          if (device.get("description") != null) {
            words.add(((String) device.get("description")).toLowerCase());
          }
          if (device.get("brand") != null) {
            words.add(((String) device.get("brand")).toLowerCase());
          }
          if (device.get("category") != null) {
            words.add(((String) device.get("category")).toLowerCase());
          }
          if (device.get("colour") != null) {
            words.add(((String) device.get("colour")).toLowerCase());
          }
          if (device.get("category_web") != null) {
            words.add(((String) device.get("category_web")).toLowerCase());
          }
          if (device.get("model_web") != null) {
            words.add(((String) device.get("category_web")).toLowerCase());
          }
          if (device.get("model") != null) {
            words.add(((String) device.get("model")).toLowerCase());
          }
          if (device.get("comments") != null) {
            words.add(((String) device.get("comments")).toLowerCase());
          }


        String deviceJson = mapper.writeValueAsString(device);
        // 5. Generar embedding
        float[] rawEmbedding = predictor.predict(String.join(" ", words));
        // NDArray arr = model.getNDManager().create(rawEmbedding);
        // NDArray normalized = arr.div(arr.norm());  // normaliza a longitud 1
        // float[] embedding = normalized.toFloatArray();
        // 6. Insertar en Postgres
        ps.setString(1, (String) device.get("id"));
        ps.setString(2, deviceJson); // JSONB
        ps.setString(3, (String) device.get("name"));
        ps.setString(4, (String) device.get("description"));
        ps.setObject(5, rawEmbedding); // vector
        ps.addBatch();
      }
      ps.executeBatch();
    }
  }

    conn.close();
    System.out.println("✅ Dispositivos insertados con embeddings en Postgres+pgvector");
}




}
