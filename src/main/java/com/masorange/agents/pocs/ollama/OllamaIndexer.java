package com.masorange.agents.pocs.ollama;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.sql.*;
import java.time.Duration;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Indexer optimizado que utiliza Ollama con modelo Gemma para generar embeddings.
 * Características:
 * - Comunicación directa HTTP con Ollama
 * - Procesamiento paralelo con pool de threads
 * - Batch inserts optimizados
 * - Sistema de reintentos automático
 * - Barra de progreso en tiempo real
 * - Ponderación inteligente de campos
 */
public class OllamaIndexer {

  // Configuración de Ollama
  private static final String OLLAMA_HOST = "http://localhost:11434";
  private static final String EMBEDDING_MODEL = "mxbai-embed-large";
  private static final int EMBEDDING_DIMENSION = 1024; // fijo, sin adaptación dinámica

  // Pesos campos
  private static final int BRAND_WEIGHT = 2;
  private static final int CATEGORY_WEIGHT = 2;
  private static final int NAME_WEIGHT = 3;
  private static final int MODEL_WEIGHT = 1;
  private static final int DESCRIPTION_WEIGHT = 0;
  private static final int OTHER_WEIGHT = 0;

  private static final int THREAD_POOL_SIZE = 4;
  private static final int BATCH_SIZE = 50;
  private static final int MAX_RETRIES = 3;
  private static final int PROGRESS_BAR_WIDTH = 50;
  private static final long MIN_UPDATE_INTERVAL_MS = 300;

  private static long lastUpdateTime = 0;
  private static final Object progressLock = new Object();
  private static final HttpClient httpClient = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(30)).build();
  private static final boolean ENABLE_DUAL_EMBEDDINGS = true; // se mantiene dual pero sin adaptación

  public static void main(String[] args) {
    System.out.println("🚀 Iniciando indexación con Ollama...");
    System.out.printf("🔧 Configuración: Host=%s, Modelo=%s, Threads=%d%n", OLLAMA_HOST, EMBEDDING_MODEL, THREAD_POOL_SIZE);

    try (InputStream inputStream = OllamaIndexer.class.getClassLoader().getResourceAsStream("devices.json")) {
      if (inputStream == null) throw new IOException("❌ No se encontró el archivo devices.json");
      ObjectMapper mapper = new ObjectMapper();
      List<Map<String, Object>> devices = mapper.readValue(inputStream, new TypeReference<List<Map<String, Object>>>() {});
      System.out.printf("📊 %d dispositivos cargados desde JSON%n", devices.size());

      String dbUrl = "jdbc:postgresql://localhost:5432/postgres";
      String dbUser = "postgres";
      String dbPassword = "pass";

      try (Connection conn = DriverManager.getConnection(dbUrl, dbUser, dbPassword)) {
        System.out.println("✅ Conectado a PostgreSQL");
        verifyOllamaConnection();
        processDevicesParallel(devices, conn, mapper);
        System.out.println("\n✅ Indexación completada exitosamente");
        System.out.printf("🎯 Pesos: brand x%d, category x%d, name x%d, model x%d%n", BRAND_WEIGHT, CATEGORY_WEIGHT, NAME_WEIGHT, MODEL_WEIGHT);
        System.out.printf("🧠 Modelo embeddings: %s (dim=%d)%n", EMBEDDING_MODEL, EMBEDDING_DIMENSION);
        System.out.println("💡 Si la tabla tiene otra dimensión, ejecuta: ALTER TABLE devicesOllama ALTER COLUMN embedding TYPE vector(1024); etc.");
      } catch (SQLException e) {
        System.err.println("❌ Error de conexión a base de datos: " + e.getMessage());
        e.printStackTrace();
      }
    } catch (IOException e) {
      System.err.println("❌ Error al leer archivo de dispositivos: " + e.getMessage());
    }
  }

  /**
   * Verifica que Ollama esté disponible
   */
  private static void verifyOllamaConnection() {
    try {
      System.out.println("🔍 Verificando conexión con Ollama...");
      HttpRequest request = HttpRequest.newBuilder().uri(URI.create(OLLAMA_HOST + "/api/tags"))
          .timeout(Duration.ofSeconds(10)).GET().build();
      HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
      if (response.statusCode() == 200) {
        System.out.println("✅ Ollama está ejecutándose correctamente");
        System.out.printf("💡 Usando modelo: %s%n", EMBEDDING_MODEL);
      } else {
        throw new IOException("Respuesta inesperada de Ollama: " + response.statusCode());
      }
    } catch (Exception e) {
      System.err.println("❌ Error al conectar con Ollama: " + e.getMessage());
      System.out.println("💡 Asegúrate de que Ollama esté ejecutándose: ollama serve");
      System.exit(1);
    }
  }

  /**
   * Procesa dispositivos en paralelo con pool de threads optimizado
   */
  private static void processDevicesParallel(List<Map<String, Object>> devices, Connection conn, ObjectMapper mapper) throws SQLException {
    ensureEmbeddingColumns(conn);
    long start = System.currentTimeMillis();
    int total = devices.size();

    ExecutorService executor = Executors.newFixedThreadPool(THREAD_POOL_SIZE);
    AtomicInteger processed = new AtomicInteger();
    AtomicInteger errors = new AtomicInteger();
    ConcurrentLinkedQueue<DeviceEmbedding> results = new ConcurrentLinkedQueue<>();

    List<Future<?>> futures = new ArrayList<>();
    for (Map<String, Object> device : devices) {
      futures.add(executor.submit(() -> {
        try {
          String coreText = buildCoreText(device);
          String fullText = buildWeightedText(device);
          String id = (String) device.get("id");
          String name = (String) device.get("name");
          String desc = (String) device.get("description");
          String json = new ObjectMapper().writeValueAsString(device);
          float[] coreEmb = normalizeL2(generateEmbeddingWithRetry(coreText, new ObjectMapper()));
          float[] fullEmb = normalizeL2(generateEmbeddingWithRetry(fullText, new ObjectMapper()));
          if (coreEmb.length != EMBEDDING_DIMENSION || fullEmb.length != EMBEDDING_DIMENSION) {
            System.err.printf("⚠️ Dimensión inesperada (core=%d full=%d) esperada=%d. Migra la tabla o ajusta constante.%n", coreEmb.length, fullEmb.length, EMBEDDING_DIMENSION);
            // Intentar truncar si mayor
            coreEmb = adjustDimension(coreEmb);
            fullEmb = adjustDimension(fullEmb);
          }
          results.add(new DeviceEmbedding(id, json, name, desc, coreEmb, fullEmb));
          updateProgressBar(processed.incrementAndGet(), total, name);
        } catch (Exception ex) {
          errors.incrementAndGet();
          System.err.printf("\n❌ Error procesando: %s%n", ex.getMessage());
        }
      }));
    }
    for (Future<?> f : futures) {
      try { f.get(); } catch (Exception ignore) {}
    }
    executor.shutdown();

    // Insertar resultados en batch
    System.out.println("\n💾 Insertando embeddings en la base de datos...");
    insertEmbeddingsBatch(conn, results);

    // Estadísticas finales
    long ms = System.currentTimeMillis() - start;
    System.out.printf("\n✅ Procesamiento en %.2fs | Exitosos=%d Errores=%d%n", ms/1000.0, processed.get(), errors.get());
  }

  /**
   * Verifica y asegura que las columnas de embedding existen en la tabla
   */
  private static void ensureEmbeddingColumns(Connection conn) {
    // Supone que la tabla ya puede existir; si no, la crea con 1024
    String create = "CREATE TABLE IF NOT EXISTS devicesOllama (id text PRIMARY KEY, device jsonb NOT NULL, name text, description text, embedding vector("+EMBEDDING_DIMENSION+"))";
    try (Statement st = conn.createStatement()) { st.execute(create); } catch (SQLException e) { System.err.println("⚠️ No se pudo crear tabla base: "+e.getMessage()); }
    String addCore = "ALTER§§ TABLE devicesOllama ADD COLUMN IF NOT EXISTS embedding_core vector("+EMBEDDING_DIMENSION+")";
    String addFull = "ALTER TABLE devicesOllama ADD COLUMN IF NOT EXISTS embedding_full vector("+EMBEDDING_DIMENSION+")";
    try (Statement st = conn.createStatement()) { st.execute(addCore); st.execute(addFull); } catch (SQLException e) { System.err.println("⚠️ No se pudieron añadir columnas core/full: "+e.getMessage()); }
  }

  /**
   * Genera embedding usando la API HTTP de Ollama con sistema de reintentos
   */
  private static float[] generateEmbeddingWithRetry(String text, ObjectMapper mapper) throws Exception {
    Exception last = null;
    for (int attempt=1; attempt<=MAX_RETRIES; attempt++) {
      try {
        Map<String,Object> body = Map.of("model", EMBEDDING_MODEL, "prompt", text);
        String json = mapper.writeValueAsString(body);
        HttpRequest req = HttpRequest.newBuilder().uri(URI.create(OLLAMA_HOST + "/api/embeddings"))
            .timeout(Duration.ofSeconds(60)).header("Content-Type","application/json")
            .POST(HttpRequest.BodyPublishers.ofString(json)).build();
        HttpResponse<String> resp = httpClient.send(req, HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() != 200) throw new IOException("HTTP "+resp.statusCode()+": "+resp.body());
        Map<String,Object> respMap = mapper.readValue(resp.body(), new TypeReference<Map<String,Object>>(){});
        @SuppressWarnings("unchecked") List<Double> list = (List<Double>) respMap.get("embedding");
        if (list == null || list.isEmpty()) throw new IOException("Embedding vacío");
        float[] emb = new float[list.size()];
        for (int i=0;i<list.size();i++) emb[i] = list.get(i).floatValue();
        return emb;
      } catch (Exception ex) {
        last = ex;
        if (attempt < MAX_RETRIES) Thread.sleep(1000L * attempt);
      }
    }
    throw new Exception("Falló tras "+MAX_RETRIES+" intentos", last);
  }

  /**
   * Inserta embeddings en batch para mejor rendimiento
   */
  private static void insertEmbeddingsBatch(Connection conn, ConcurrentLinkedQueue<DeviceEmbedding> results) throws SQLException {
    String sql = """
        INSERT INTO devicesOllama (id, device, name, description, embedding, embedding_core, embedding_full)
        VALUES (?, ?::jsonb, ?, ?, ?, ?, ?)
        ON CONFLICT (id) DO UPDATE SET
          device = EXCLUDED.device,
          name = EXCLUDED.name,
          description = EXCLUDED.description,
          embedding = EXCLUDED.embedding,
          embedding_core = EXCLUDED.embedding_core,
          embedding_full = EXCLUDED.embedding_full
        """;
    try (PreparedStatement ps = conn.prepareStatement(sql)) {
      int batch=0, inserted=0, total=results.size();
      for (DeviceEmbedding de : results) {
        ps.setString(1, de.id);
        ps.setString(2, de.deviceJson);
        ps.setString(3, de.name);
        ps.setString(4, de.description);
        ps.setObject(5, de.embeddingCore);
        ps.setObject(6, de.embeddingCore);
        ps.setObject(7, de.embeddingFull);
        ps.addBatch();
        if (++batch >= BATCH_SIZE) { ps.executeBatch(); inserted += batch; System.out.printf("\r💾 Insertados: %d/%d", inserted, total); batch=0; }
      }
      if (batch>0) { ps.executeBatch(); inserted += batch; }
      System.out.printf("\r💾 Insertados: %d/%d ✅%n", inserted, total);
    }
  }

  // Utilidades de texto / progreso
  private static String buildWeightedText(Map<String,Object> device) { List<String> t=new ArrayList<>(); addWeightedField(t,device,"brand",BRAND_WEIGHT); addWeightedField(t,device,"category",CATEGORY_WEIGHT); addWeightedField(t,device,"name",NAME_WEIGHT); addWeightedField(t,device,"model",MODEL_WEIGHT); addWeightedField(t,device,"model_web",MODEL_WEIGHT); addWeightedField(t,device,"description",DESCRIPTION_WEIGHT); addWeightedField(t,device,"category_web",OTHER_WEIGHT); addWeightedField(t,device,"colour",OTHER_WEIGHT); addWeightedField(t,device,"comments",OTHER_WEIGHT); return String.join(" ", t); }
  private static String buildCoreText(Map<String,Object> device){ StringBuilder sb=new StringBuilder(); appendIfPresent(sb,device,"brand"); appendIfPresent(sb,device,"name"); appendIfPresent(sb,device,"model"); appendIfPresent(sb,device,"category"); String nm = safe(device.get("name"))+" "+safe(device.get("model")); Matcher m=Pattern.compile("(?i)(?:^|\\n|\\b)([a-z]?\\d{1,4})\\b").matcher(nm); Set<String> nums=new LinkedHashSet<>(); while(m.find()) nums.add(m.group(1).toLowerCase()); if(!nums.isEmpty()) sb.append(' ').append(String.join(" ", nums)); return cleanText(sb.toString()); }
  private static void addWeightedField(List<String> toks, Map<String,Object> d, String f, int w){ Object v=d.get(f); if(v!=null){ String val=cleanText(v.toString()); if(!val.isBlank()){ for(int i=0;i<w;i++){ if(i==0) toks.add("["+f+"]:"); toks.add(val);} } } }
  private static void appendIfPresent(StringBuilder sb, Map<String, Object> d, String k){ Object v=d.get(k); if(v!=null) sb.append(' ').append(v); }
  private static String cleanText(String s){ return s==null?"": s.toLowerCase().replaceAll("\\s+"," ").replaceAll("[^a-z0-9\s_áéíóúñü]","" ).trim(); }
  private static String safe(Object o){ return o==null?"":o.toString(); }
  private static void updateProgressBar(int current, int total, String name){ long now=System.currentTimeMillis(); synchronized (progressLock){ if(current!=total && now-lastUpdateTime<MIN_UPDATE_INTERVAL_MS) return; lastUpdateTime=now;} int prog=(int)((double)current/total*PROGRESS_BAR_WIDTH); int pct=(int)((double)current/total*100); StringBuilder bar=new StringBuilder(); bar.append("\r[").append("█".repeat(Math.max(0,prog))).append("░".repeat(Math.max(0,PROGRESS_BAR_WIDTH-prog))).append("] ").append(String.format("%3d%% %d/%d",pct,current,total)); if(name!=null){ String shortN = name.length()>30? name.substring(0,27)+"...":name; bar.append(" - ").append(shortN);} System.out.print(bar); }

  private static float[] normalizeL2(float[] v){ double sum=0; for(float x:v) sum+=x*x; double n=Math.sqrt(sum); if(n==0) return v; for(int i=0;i<v.length;i++) v[i]=(float)(v[i]/n); return v; }
  private static float[] adjustDimension(float[] v){ if(v.length==EMBEDDING_DIMENSION) return v; float[] out=new float[EMBEDDING_DIMENSION]; System.arraycopy(v,0,out,0,Math.min(v.length,EMBEDDING_DIMENSION)); return out; }

  private static class DeviceEmbedding { String id; String deviceJson; String name; String description; float[] embeddingCore; float[] embeddingFull; DeviceEmbedding(String id,String deviceJson,String name,String description,float[] c,float[] f){this.id=id;this.deviceJson=deviceJson;this.name=name;this.description=description;this.embeddingCore=c;this.embeddingFull=f;} }
}
