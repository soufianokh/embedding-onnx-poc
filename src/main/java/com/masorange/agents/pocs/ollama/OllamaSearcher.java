package com.masorange.agents.pocs.ollama;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.sql.*;
import java.time.Duration;
import java.text.Normalizer;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;

public class OllamaSearcher {

  // Configuración de Ollama (debe coincidir con OllamaIndexer)
  // Permitir override por variables de entorno
  private static final String OLLAMA_HOST = System.getenv().getOrDefault("OLLAMA_HOST", "http://localhost:11434");
  private static final String EMBEDDING_MODEL = System.getenv().getOrDefault("EMBEDDING_MODEL", "mxbai-embed-large");

  // Configuración de base de datos
  private static final String DB_URL = System.getenv().getOrDefault("DB_URL", "jdbc:postgresql://localhost:5432/postgres");
  private static final String DB_USER = System.getenv().getOrDefault("DB_USER", "postgres");
  private static final String DB_PASSWORD = System.getenv().getOrDefault("DB_PASSWORD", "pass");

  // Configuración de búsqueda
  private static final int TOP_K_RESULTS = intEnv("SEARCH_TOP_K", 10); // Número final de resultados a mostrar
  // Cambiar a un límite de candidatos mayor para precisión
  private static final int CANDIDATE_LIMIT = intEnv("SEARCH_CANDIDATE_LIMIT", 200); // más amplio
  // Eliminar umbrales / fallback
  private static final double MIN_SIMILARITY_THRESHOLD = 0.0; // sin filtro
  private static final int MAX_THRESHOLD_ATTEMPTS = 1; // ya no se usa iteración
  private static final int LEXICAL_FALLBACK_LIMIT = 0; // desactivado

  // Desactivar cache de embeddings (precisión > micro-opt)
  private static final boolean DISABLE_EMBED_CACHE = true;
  // Cache LRU para embeddings
  private static final int QUERY_CACHE_MAX = intEnv("SEARCH_EMBED_CACHE_MAX", 500);
  private static final Map<String, float[]> queryCache = Collections.synchronizedMap(new LruCache<>(QUERY_CACHE_MAX));

  // Conjunto dinámico de marcas (cargado 1ª vez desde BD)
  private static final Set<String> dynamicBrands = ConcurrentHashMap.newKeySet();
  private static final AtomicBoolean brandsLoaded = new AtomicBoolean(false);

  // Cliente HTTP reutilizable
  private static final HttpClient httpClient = HttpClient.newBuilder()
      .connectTimeout(Duration.ofSeconds(30))
      .build();

  // ===== Utilidad lectura env =====
  private static int intEnv(String k, int def) { try { return Integer.parseInt(System.getenv(k)); } catch(Exception e){ return def; } }
  private static double doubleEnv(String k, double def) { try { return Double.parseDouble(System.getenv(k)); } catch(Exception e){ return def; } }

  // Pesos para combinación de similitudes core/full
  private static final double CORE_SIM_WEIGHT = doubleEnv("SEARCH_W_CORE_SIM", 0.6);
  private static final double FULL_SIM_WEIGHT = doubleEnv("SEARCH_W_FULL_SIM", 0.4);

  // Pesos internos del re-ranking de precisión (expuestos vía env opcional)
  private static final double W_SIM = doubleEnv("SEARCH_W_SIM", 0.55);
  private static final double W_FUZZY = doubleEnv("SEARCH_W_FUZZY_PREC", 0.20);
  private static final double W_TOKENS = doubleEnv("SEARCH_W_TOK_OVERLAP", 0.08);
  private static final double W_LEN = doubleEnv("SEARCH_W_LEN_AFF", 0.05);
  private static final double BONUS_BRAND = doubleEnv("SEARCH_W_BRAND_MATCH", 0.03);
  private static final double NUM_UNIT_BONUS = doubleEnv("SEARCH_W_NUM_UNIT", 0.05); // por número coincidente
  private static final double NUM_MAX_BONUS = doubleEnv("SEARCH_W_NUM_MAX", 0.10);
  private static final double NUM_ABSENCE_PENALTY = doubleEnv("SEARCH_W_NUM_ABS_PEN", 0.05);

  public static void main(String[] args) {
    System.out.println("🔍 Buscador de Dispositivos (opt) sin diccionarios hardcodeados");
    System.out.printf(Locale.ROOT, "Modelo=%s TopK=%d Cand=%d Threshold=%.2f%n", EMBEDDING_MODEL, TOP_K_RESULTS, CANDIDATE_LIMIT, MIN_SIMILARITY_THRESHOLD);

    String[] queries;
    if (args != null && args.length > 0) {
      queries = args;
    } else {
      queries = new String[]{ "samsung s21", "iphone 15", "portatil hp", "reloj inteligente", "xiaomi redmi note" };
    }

    try (Connection conn = DriverManager.getConnection(DB_URL, DB_USER, DB_PASSWORD)) {
      verifyOllamaConnection();
      loadBrandsOnce(conn);
      ObjectMapper mapper = new ObjectMapper();
      for (String q : queries) {
        long t0 = System.nanoTime();
        List<SearchResult> r = Collections.emptyList();
        try {
          r = search(q, conn, mapper);
        } catch (Exception ex) {
          System.err.println("Error buscando '"+q+"': "+ex.getMessage());
        }
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000;
        System.out.println("─".repeat(70));
        System.out.printf("Q: %s  (%.1f ms)%n", q, (double)elapsedMs);
        if (r.isEmpty()) {
          System.out.println("  (sin resultados)");
          continue;
        }
        int rank=1;
        for (SearchResult sr : r.stream().limit(TOP_K_RESULTS).toList()) {
          System.out.printf(Locale.ROOT, "%d) %s  [brand=%s model=%s]  sim=%.3f fuzzy=%.2f tok=%.2f score=%.3f%s%n",
              rank++, safe(sr.name), safe(sr.brand), safe(sr.model), sr.similarity, sr.fuzzyScore, sr.tokenOverlap, sr.finalScore, sr.lexicalOnly?" LEX":"");
        }
      }
      System.out.printf("Cache embeddings: %d%n", queryCache.size());
    } catch (SQLException e) {
      System.err.println("Error BD: "+e.getMessage());
      e.printStackTrace();
    }
  }

  private static String safe(String v){ return v==null?"":v; }

  /**
   * Búsqueda semántica + heurísticas de corrección y re-ranking.
   */
  public static List<SearchResult> search(String rawQuery, Connection conn, ObjectMapper mapper) throws Exception {
    PreprocessedQuery pq = preprocessQuery(rawQuery);
    // Generar embeddings duales (core y full)
    float[] coreEmbedding = getQueryEmbedding(pq.coreEmbeddingText, mapper);
    float[] fullEmbedding = getQueryEmbedding(pq.fullEmbeddingText, mapper);

    List<SearchResult> vectorResults;
    try {
      vectorResults = fetchDualVectorCandidates(conn, coreEmbedding, fullEmbedding);
    } catch (SQLException ex) {
      // Fallback a una sola columna legacy (embedding)
      vectorResults = fetchSingleVectorCandidates(conn, coreEmbedding); // usar core
    }

    for (SearchResult r : vectorResults) {
      // Combinar similitudes (si simCore==0 && simFull==0 se usó fallback y similarity ya viene)
      if (r.simCore > 0 || r.simFull > 0) {
        r.similarity = CORE_SIM_WEIGHT * r.simCore + FULL_SIM_WEIGHT * r.simFull;
      }
      enrichPrecisionScores(r, pq);
    }

    vectorResults.sort((a,b) -> {
      int cmp = Double.compare(b.finalScore, a.finalScore);
      if (cmp != 0) return cmp;
      cmp = Double.compare(b.similarity, a.similarity);
      if (cmp != 0) return cmp;
      return safe(a.brand).compareTo(safe(b.brand));
    });
    return vectorResults;
  }

  // Nueva consulta dual core/full
  private static List<SearchResult> fetchDualVectorCandidates(Connection conn, float[] coreEmb, float[] fullEmb) throws SQLException {
    String sql = """
        SELECT id,
               name,
               description,
               device->>'brand'   AS brand,
               device->>'category' AS category,
               device->>'model'   AS model,
               1 - (embedding_core <=> ?::vector) as sim_core,
               1 - (embedding_full <=> ?::vector) as sim_full,
               device
        FROM devicesOllama
        ORDER BY (embedding_core <=> ?::vector) + (embedding_full <=> ?::vector)
        LIMIT ?
        """;
    List<SearchResult> list = new ArrayList<>();
    try (PreparedStatement ps = conn.prepareStatement(sql)) {
      ps.setObject(1, coreEmb);
      ps.setObject(2, fullEmb);
      ps.setObject(3, coreEmb); // para ORDER BY (primera parte)
      ps.setObject(4, fullEmb); // para ORDER BY (segunda parte)
      ps.setInt(5, CANDIDATE_LIMIT);
      ResultSet rs = ps.executeQuery();
      while (rs.next()) {
        SearchResult r = new SearchResult();
        r.id = rs.getString("id");
        r.name = rs.getString("name");
        r.description = rs.getString("description");
        r.brand = rs.getString("brand");
        r.category = rs.getString("category");
        r.model = rs.getString("model");
        r.simCore = rs.getDouble("sim_core");
        r.simFull = rs.getDouble("sim_full");
        r.deviceJson = rs.getString("device");
        list.add(r);
      }
    }
    return list;
  }

  // Fallback single vector (usa embedding o embedding_core mapeado en indexer)
  private static List<SearchResult> fetchSingleVectorCandidates(Connection conn, float[] embedding) throws SQLException {
    String sql = """
        SELECT id,
               name,
               description,
               device->>'brand'   AS brand,
               device->>'category' as category,
               device->>'model'   AS model,
               1 - (embedding <=> ?::vector) as similarity,
               device
        FROM devicesOllama
        ORDER BY embedding <=> ?::vector
        LIMIT ?
        """;
    List<SearchResult> list = new ArrayList<>();
    try (PreparedStatement ps = conn.prepareStatement(sql)) {
      ps.setObject(1, embedding);
      ps.setObject(2, embedding);
      ps.setInt(3, CANDIDATE_LIMIT);
      ResultSet rs = ps.executeQuery();
      while (rs.next()) {
        SearchResult r = new SearchResult();
        r.id = rs.getString("id");
        r.name = rs.getString("name");
        r.description = rs.getString("description");
        r.brand = rs.getString("brand");
        r.category = rs.getString("category");
        r.model = rs.getString("model");
        r.similarity = rs.getDouble("similarity");
        r.deviceJson = rs.getString("device");
        list.add(r);
      }
    }
    return list;
  }

  /**
   * Genera embedding usando la API HTTP de Ollama
   */
  private static float[] generateEmbedding(String text, ObjectMapper mapper) throws Exception {
    Map<String, Object> requestBody = Map.of(
        "model", EMBEDDING_MODEL,
        "prompt", text
    );
    String jsonBody = mapper.writeValueAsString(requestBody);
    HttpRequest request = HttpRequest.newBuilder()
        .uri(URI.create(OLLAMA_HOST + "/api/embeddings"))
        .timeout(Duration.ofSeconds(30))
        .header("Content-Type", "application/json")
        .POST(HttpRequest.BodyPublishers.ofString(jsonBody))
        .build();
    HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
    if (response.statusCode() != 200) {
      throw new IOException("Error en Ollama: HTTP " + response.statusCode() + " - " + response.body());
    }
    Map<String, Object> responseMap = new ObjectMapper().readValue(
        response.body(),
        new TypeReference<>() {}
    );
    @SuppressWarnings("unchecked")
    List<Double> embeddingList = (List<Double>) responseMap.get("embedding");
    if (embeddingList == null || embeddingList.isEmpty()) {
      throw new IOException("Embedding vacío en la respuesta");
    }
    float[] embedding = new float[embeddingList.size()];
    for (int i = 0; i < embeddingList.size(); i++) embedding[i] = embeddingList.get(i).floatValue();
    return embedding;
  }

  /**
   * Verifica que Ollama esté disponible
   */
  private static void verifyOllamaConnection() {
    try {
      HttpRequest request = HttpRequest.newBuilder()
          .uri(URI.create(OLLAMA_HOST + "/api/tags"))
          .timeout(Duration.ofSeconds(10))
          .GET()
          .build();
      HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
      if (response.statusCode() == 200) {
        System.out.println("✅ Ollama está ejecutándose correctamente");
        System.out.printf("💡 Usando modelo: %s%n%n", EMBEDDING_MODEL);
      } else {
        throw new IOException("Respuesta inesperada de Ollama: " + response.statusCode());
      }
    } catch (Exception e) {
      System.err.println("❌ Error al conectar con Ollama: " + e.getMessage());
      System.out.println("💡 Asegúrate de que Ollama esté ejecutándose: ollama serve");
      System.exit(1);
    }
  }

  // ===== Preprocesamiento reducido (sin diccionarios) =====
  private static PreprocessedQuery preprocessQuery(String rawQuery) {
    String q = normalizeBasic(rawQuery);
    // Normalizaciones regex de grupos
    q = q.replaceAll("\\b(movil|celular|telefono|telefon|smartphone)\\b", "smartphone");
    q = q.replaceAll("\\b(portatil|laptop|notebook)\\b", "laptop");
    q = q.replaceAll("\\b(reloj|smartwatch|watch)\\b", "smartwatch");
    q = q.replaceAll("\\b(auriculares|audifonos|cascos|headphones)\\b", "auriculares");
    q = q.replaceAll("\\b(tablet|tab)\\b", "tablet");

    String[] tokens = q.split(" ");
    List<String> list = new ArrayList<>();
    Set<String> numbers = new HashSet<>();
    for (String t : tokens) {
      if (t.isBlank()) continue;
      if (t.matches("[0-9]{1,4}")) numbers.add(t);
      else if (t.matches("[a-z]{1,3}[0-9]{1,3}")) numbers.add(t.replaceAll("[a-z]+", ""));
      list.add(t);
    }
    String brand = maybeCorrectBrandDynamic(list);
    if (brand != null && (list.isEmpty() || !list.get(0).equals(brand))) list.add(0, brand);

    PreprocessedQuery pq = new PreprocessedQuery();
    pq.canonicalTokens = list;
    pq.correctedBrand = brand;
    pq.coreBrandOrFirstToken = brand != null ? brand : (list.isEmpty()? null : list.get(0));
    pq.embeddingQuery = String.join(" ", list) + " | " + q; // legacy
    pq.numbers = numbers;
    pq.rawCore = pq.coreBrandOrFirstToken;
    // coreEmbeddingText: tokens esenciales (brand + primeros 6 tokens únicos)
    LinkedHashSet<String> coreSet = new LinkedHashSet<>();
    if (brand != null) coreSet.add(brand);
    for (String t : list) {
      if (coreSet.size() >= 7) break;
      if (t.length() < 2) continue;
      coreSet.add(t);
    }
    pq.coreEmbeddingText = String.join(" ", coreSet);
    // fullEmbeddingText: versión completa + números explícitos
    String numberTail = numbers.isEmpty()? "" : (" | nums: "+ String.join(" ", numbers));
    pq.fullEmbeddingText = pq.embeddingQuery + numberTail;
    return pq;
  }

  private static void loadBrandsOnce(Connection conn) {
    if (brandsLoaded.get()) return;
    synchronized (dynamicBrands) {
      if (brandsLoaded.get()) return;
      String sql = "SELECT DISTINCT lower(device->>'brand') AS b FROM devicesOllama WHERE device->>'brand' IS NOT NULL LIMIT 2000";
      try (Statement st = conn.createStatement(); ResultSet rs = st.executeQuery(sql)) {
        while (rs.next()) {
          String b = rs.getString("b");
            if (b!=null && !b.isBlank()) dynamicBrands.add(normalizeBasic(b));
        }
        brandsLoaded.set(true);
        System.out.printf("Marcas dinámicas cargadas: %d%n", dynamicBrands.size());
      } catch (SQLException e) {
        System.err.println("No se pudieron cargar marcas dinámicas: "+e.getMessage());
      }
    }
  }

  private static String maybeCorrectBrandDynamic(List<String> tokens) {
    if (dynamicBrands.isEmpty()) return null;
    String best=null; double bestSim=0.0;
    for (String t: tokens) {
      if (t.length()<3) continue;
      for (String b: dynamicBrands) {
        int dist = levenshtein(t, b);
        int max = Math.max(t.length(), b.length());
        double sim = 1.0 - (double)dist / max;
        if (sim > 0.78 && sim > bestSim) { bestSim = sim; best = b; }
      }
    }
    return best;
  }

  // ===== Cache LRU =====
  private static class LruCache<K,V> extends LinkedHashMap<K,V> {
    private final int max;
    LruCache(int max){ super(16,0.75f,true); this.max=max; }
    @Override protected boolean removeEldestEntry(Map.Entry<K,V> e){ return size()>max; }
  }

  // ===== Utilidades Fuzzy =====
  private static int levenshtein(String a, String b) {
    int n = a.length();
    int m = b.length();
    int[][] dp = new int[n + 1][m + 1];
    for (int i = 0; i <= n; i++) dp[i][0] = i;
    for (int j = 0; j <= m; j++) dp[0][j] = j;
    for (int i = 1; i <= n; i++) {
      for (int j = 1; j <= m; j++) {
        int cost = a.charAt(i - 1) == b.charAt(j - 1) ? 0 : 1;
        dp[i][j] = Math.min(
            Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1),
            dp[i - 1][j - 1] + cost
        );
      }
    }
    return dp[n][m];
  }

  private static String removeAccents(String input) {
    return Normalizer.normalize(input, Normalizer.Form.NFD)
        .replaceAll("\\p{M}+", "");
  }

  private static String normalizeBasic(String text) {
    if (text == null) return "";
    return removeAccents(text.toLowerCase(Locale.ROOT))
        .replaceAll("[^a-z0-9 ]", " ")
        .replaceAll("\\s+", " ").trim();
  }

  // ===== Clases auxiliares =====
  private static class PreprocessedQuery {
    String embeddingQuery; // legado
    String correctedBrand;
    List<String> canonicalTokens;
    String coreBrandOrFirstToken;
    Set<String> numbers;
    String rawCore;
    String coreEmbeddingText;
    String fullEmbeddingText;
  }

  /** Resultado de búsqueda */
  public static class SearchResult {
    public String id;
    public String name;
    public String description;
    public String brand;
    public String category;
    public String model;
    public double similarity; // combined or single
    public double simCore;
    public double simFull;
    public double fuzzyScore;
    public double tokenOverlap;
    public boolean brandMatch;
    public double finalScore;
    public String deviceJson;
    public boolean lexicalOnly; // legacy
    public double numberBonus;
    public double numberPenalty;
    public double fuzzyName;
    public double fuzzyModel;
    public double fuzzyBrand;
    public double lengthAffinity;
  }

  // ====== Lógica de búsqueda y scoring ======
  // (search ya redefinido más arriba)

  private static void enrichPrecisionScores(SearchResult r, PreprocessedQuery pq) {
    // Fuzzy individual por campos usando el rawCore (o brand si no hay)
    String pivot = pq.rawCore != null ? pq.rawCore : pq.coreBrandOrFirstToken;
    r.fuzzyName = fuzzy(pivot, r.name);
    r.fuzzyModel = fuzzy(pivot, r.model);
    r.fuzzyBrand = fuzzy(pq.correctedBrand, r.brand);

    double maxF = Math.max(r.fuzzyName, Math.max(r.fuzzyModel, r.fuzzyBrand));
    double meanF = (r.fuzzyName + r.fuzzyModel + r.fuzzyBrand) / 3.0;
    r.fuzzyScore = 0.65 * maxF + 0.35 * meanF;

    r.tokenOverlap = computeTokenOverlap(pq.canonicalTokens, r);
    r.brandMatch = pq.correctedBrand != null && r.brand != null && normalizeBasic(r.brand).equals(pq.correctedBrand);

    if (!pq.numbers.isEmpty()) {
      String corpus = normalizeBasic(String.join(" ", safe(r.name), safe(r.brand), safe(r.model)));
      int found = 0; for (String n : pq.numbers) if (corpus.contains(n)) found++;
      if (found > 0) r.numberBonus = Math.min(NUM_MAX_BONUS, found * NUM_UNIT_BONUS); else r.numberPenalty = NUM_ABSENCE_PENALTY;
    }

    int qTokens = pq.canonicalTokens.size();
    int cTokens = countTokens(r);
    r.lengthAffinity = (qTokens == 0 || cTokens == 0) ? 0 : (double)Math.min(qTokens, cTokens)/Math.max(qTokens, cTokens);

    double score = 0;
    score += W_SIM * r.similarity;
    score += W_FUZZY * r.fuzzyScore;
    score += W_TOKENS * r.tokenOverlap;
    score += W_LEN * r.lengthAffinity;
    if (r.brandMatch) score += BONUS_BRAND;
    score += r.numberBonus;
    score -= r.numberPenalty;
    if (score < 0) score = 0; else if (score > 1) score = 1;
    r.finalScore = score;
  }

  private static int countTokens(SearchResult r) {
    return tokenCount(r.name) + tokenCount(r.model) + tokenCount(r.brand);
  }
  private static int tokenCount(String s){ if (s==null||s.isBlank()) return 0; return normalizeBasic(s).isEmpty()?0: normalizeBasic(s).split(" ").length; }

  private static double computeTokenOverlap(List<String> queryTokens, SearchResult r) {
    if (queryTokens.isEmpty()) return 0;
    String joined = String.join(" ", safe(r.name), safe(r.brand), safe(r.model));
    String norm = normalizeBasic(joined);
    int hits = 0;
    for (String t : queryTokens) {
      if (t.length()<2) continue;
      if (norm.contains(t)) hits++;
    }
    return (double) hits / queryTokens.size();
  }

  private static double fuzzy(String aRaw, String bRaw) {
    if (aRaw == null || bRaw == null) return 0;
    String a = normalizeBasic(aRaw);
    String b = normalizeBasic(bRaw);
    if (a.isEmpty() || b.isEmpty()) return 0;
    int dist = levenshtein(a,b);
    int max = Math.max(a.length(), b.length());
    double sim = 1.0 - (double) dist / max;
    return sim < 0.15 ? 0 : sim;
  }

  // === Normalización de embeddings de consulta (coherente con indexador) ===
  private static float[] normalizeL2(float[] v) {
    double sum=0; for (float x: v) sum += x*x; double norm = Math.sqrt(sum); if (norm==0) return v; for (int i=0;i<v.length;i++) v[i] = (float)(v[i]/norm); return v;
  }

  // Ajustar getQueryEmbedding para normalizar
  private static float[] getQueryEmbedding(String processedQuery, ObjectMapper mapper) throws Exception {
    String key = processedQuery.toLowerCase().trim();
    if (DISABLE_EMBED_CACHE) return normalizeL2(generateEmbedding(key, mapper));
    if (queryCache.containsKey(key)) return queryCache.get(key);
    float[] emb = normalizeL2(generateEmbedding(key, mapper));
    queryCache.put(key, emb);
    return emb;
  }
}
