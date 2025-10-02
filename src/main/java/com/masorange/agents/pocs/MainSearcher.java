package com.masorange.agents.pocs;

import ai.djl.inference.Predictor;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ModelZoo;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.TranslateException;
import ai.djl.translate.Translator;
import java.nio.file.Paths;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;

public class MainSearcher {


  public static void main(String[] args) throws Exception {
    String query = "celulares samsung";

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

      searchSimilarDevices(conn, predictor, model, query.toLowerCase(), 5);
    }

    conn.close();

  }


  public static void searchSimilarDevices(Connection conn, Predictor<String, float[]> predictor, ZooModel<String, float[]> model, String query,
      int topK) throws Exception {
    float[] queryEmbedding = getEmbedding(predictor, model, query);

    String sql = "SELECT id,\n"
        + "       name,\n"
        + "       description,\n"
        + "       device,\n"
        + "       (1 - (embedding <=> ?::vector))  AS final_score \n"
        + "FROM devices\n"
        + "ORDER BY final_score DESC\n"
        + "LIMIT 10;";

  /*  String sql ="SELECT id, name, description, device,\n"
        + "       0.5 * (1 - (embedding <#> ?::vector)) +\n"
        + "       0.5 * ts_rank(search_tsv, plainto_tsquery('spanish', ?)) AS similarity\n"
        + "FROM devices\n"
        + "ORDER BY similarity DESC\n"
        + "LIMIT 10;";*/
    /*String sql = "SELECT id, name, description, device, \n"
        + "0.7 * (1 - (embedding <#> ?::vector)) + 0.3 * similarity(description::text, ?::text) AS final_score\n"
        + "FROM devices\n"
        + "ORDER BY final_score ASC\n"
        + "LIMIT 10;";*/

    try (PreparedStatement ps = conn.prepareStatement(sql)) {
      ps.setObject(1, queryEmbedding); // pgvector acepta float[] directamente
      //ps.setObject(2, query);
      //ps.setObject(3, queryEmbedding);

      try (var rs = ps.executeQuery()) {
        System.out.println("Resultados más similares para: \"" + query + "\"");
        while (rs.next()) {
          String id = rs.getString("id");
          String name = rs.getString("name");
          String description = rs.getString("description");
          String deviceJson = rs.getString("device");
          float distance = rs.getFloat("final_score");

          System.out.printf("ID: %s | Name: %s , %s | Distance: %.4f\n", id, name,description, distance);
        }
      }
    }
  }

  private static float[] getEmbedding(Predictor<String, float[]> predictor, ZooModel<String, float[]> model, String query) throws TranslateException {
    return predictor.predict(query);

  }
}
